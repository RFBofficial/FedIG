import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils
import tqdm
from utils import kd_loss, DiffAugment
import copy
from torch.utils.data import Dataset
from copy import deepcopy
from torchvision.utils import save_image
import time
import random
from reparam_module import ReparamModule
from layerwise_cosine import fedre_reconstruction_loss, update_diagnostics
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


# Controls how many synthetic images are generated for each class in the
# bilevel reconstruction optimization. Total images = num_classes * this value.
SYNTHETIC_IMAGES_PER_CLASS = 1

mean_dataset={
    "cifar10":  [0.4914, 0.4822, 0.4465],
    "mnist":  [0.1307],
    "fmnist":  [0.1307],
}
std_dataset  = {
    "cifar10" : [0.2023, 0.1994, 0.2010],
    "mnist" : [0.3081],
    "fmnist" : [0.3081],
}

class TensorDataset(Dataset):
    def __init__(self, images, labels): # images: n x c x h x w tensor
        self.images = images
        self.labels = labels

    def __getitem__(self, index):
        return self.images[index], self.labels[index]

    def __len__(self):
        return self.images.shape[0]

def reduce_params(sources, weights):
    targets = []
    for i in range(len(sources[0])):
        target = torch.sum(weights * torch.stack([source[i].cuda() for source in sources], dim = -1), dim=-1)
        targets.append(target)
    return targets

class Synthesizer:
    def __init__(self, network, args):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.dataset =args.dataset
        self.batch_syn = args.batch_syn
        self.iteration = args.Iteration
        self.Max_Iter = args.Max_Iter
        self.channel = args.channel
        self.images_per_class = SYNTHETIC_IMAGES_PER_CLASS
        hard_label = [np.ones(self.images_per_class, dtype=np.long)*i for i in range(args.num_classes)]
        label_syn = torch.nn.functional.one_hot(torch.tensor(hard_label).reshape(-1), num_classes=args.num_classes).float()
        label_syn = label_syn * args.label_init
        label_syn = label_syn.detach().to(self.device).requires_grad_(True)
        image_syn = torch.randn(size=(args.num_classes * self.images_per_class, args.channel, args.imsize[0], args.imsize[1]), dtype=torch.float)
        syn_lr = torch.tensor(args.lr_teacher).to(self.device)
        image_syn = image_syn.detach().to(self.device).requires_grad_(True)
        syn_lr = syn_lr.detach().to(self.device).requires_grad_(True)
        if args.img_optim == "sgd":
            optimizer_img = torch.optim.SGD([image_syn], lr=args.lr_img, momentum=0.5)
            optimizer_label = torch.optim.SGD([label_syn], lr=args.lr_label, momentum=0.5)
        else:
            optimizer_img = torch.optim.Adam([image_syn], lr=args.lr_img)
            optimizer_label = torch.optim.Adam([label_syn], lr=args.lr_label)
        if args.lr_optim == "sgd":
            optimizer_lr = torch.optim.SGD([syn_lr], lr=args.lr_lr, momentum=0.5)
        else:
            optimizer_lr = torch.optim.Adam([syn_lr], lr=args.lr_lr)
        self.ori_image, self.ori_label, self.ori_syn_lr = copy.deepcopy(image_syn), copy.deepcopy(label_syn), copy.deepcopy(syn_lr)
        
        self.label_syn, self.image_syn, self.syn_lr = label_syn, image_syn, syn_lr
        self.optimizer_img, self.optimizer_label, self.optimizer_lr = optimizer_img, optimizer_label, optimizer_lr
        self.network = network.cuda()
        self.syn_steps = int(getattr(args, "syn_steps", 5))
        self.bilevel_stop_threshold = float(getattr(args, "bilevel_stop_threshold", 0.6))
        self.reconstruction_loss_mode = getattr(
            args,
            "reconstruction_loss_mode",
            "cosine_l2",
        )
        self.cosine_loss_weight = float(
            getattr(args, "cosine_loss_weight", 0.5)
        )
        self.l2_loss_weight = float(
            getattr(args, "l2_loss_weight", 0.5)
        )
        self.last_reconstruction_diagnostics = None


    def reinitilize_date(self, args):
        self.label_syn, self.image_syn, self.syn_lr =copy.deepcopy(self.ori_label),  copy.deepcopy(self.ori_image), copy.deepcopy(self.ori_syn_lr)
        if args.img_optim == "sgd":
            self.optimizer_img = torch.optim.SGD([self.image_syn], lr=args.lr_img, momentum=0.5)
            self.optimizer_label = torch.optim.SGD([self.label_syn], lr=args.lr_label, momentum=0.5)
        else:
            self.optimizer_img = torch.optim.Adam([self.image_syn], lr=args.lr_img)
            self.optimizer_label = torch.optim.Adam([self.label_syn], lr=args.lr_label)
        if args.lr_optim == "sgd":
            self.optimizer_lr = torch.optim.SGD([self.syn_lr], lr=args.lr_lr, momentum=0.5)
        else:
            self.optimizer_lr = torch.optim.Adam([self.syn_lr], lr=args.lr_lr)

    def _reset_synthetic_optimizers(self, args):
        """
        重新创建 synthetic image / label / syn_lr 的优化器。

        作用：
        iDLG 预处理会直接修改 self.image_syn 和 self.label_syn，
        因此在 iDLG 完成后，应该重建 optimizer，
        避免旧的 optimizer 状态干扰后续 TESLA 双层优化。
        """
        if args.img_optim == "sgd":
            self.optimizer_img = torch.optim.SGD(
                [self.image_syn], lr=args.lr_img, momentum=0.5
            )
            self.optimizer_label = torch.optim.SGD(
                [self.label_syn], lr=args.lr_label, momentum=0.5
            )
        else:
            self.optimizer_img = torch.optim.Adam(
                [self.image_syn], lr=args.lr_img
            )
            self.optimizer_label = torch.optim.Adam(
                [self.label_syn], lr=args.lr_label
            )

        if args.lr_optim == "sgd":
            self.optimizer_lr = torch.optim.SGD(
                [self.syn_lr], lr=args.lr_lr, momentum=0.5
            )
        else:
            self.optimizer_lr = torch.optim.Adam(
                [self.syn_lr], lr=args.lr_lr
            )

    def _build_idlg_original_dy_dx(self, start_trajectory, end_trajectory, args):
        """
        构造 iDLG 所需的 original_dy_dx。

        原始 iDLG.py 中：
            original_dy_dx = autograd.grad(real_loss, net.parameters())

        但在 FedIG 中，服务器拿到的是客户端训练前后模型参数：
            start_trajectory: 全局模型参数
            end_trajectory:   客户端本地训练后的模型参数

        这里用模型更新近似梯度：
            grad_proxy ≈ -(end - start) / local_lr

        说明：
        这不是严格的单步真实梯度，而是客户端 update 对应的梯度代理。
        在本方法中，它仅用于 iDLG 预生成虚拟图像。
        """
        local_lr = getattr(args, "local_lr", 1.0)
        if local_lr is None or local_lr <= 0:
            local_lr = 1.0

        original_dy_dx = []

        for start_p, end_p in zip(start_trajectory, end_trajectory):
            start_p = start_p.detach().to(self.device)
            end_p = end_p.detach().to(self.device)

            grad_proxy = -(end_p - start_p) / float(local_lr)
            original_dy_dx.append(grad_proxy.detach().clone())

        return original_dy_dx

    def _load_start_trajectory_to_network(self, start_trajectory):
        """
        构造一个普通 PyTorch 网络，并把 start_trajectory 写入进去。

        为什么要这样做：
        你上传的 iDLG.py 是基于普通 net(dummy_data) + autograd.grad(...)
        的形式实现的，不是基于 ReparamModule。
        为了尽量贴近原始 iDLG.py，这里直接复制 self.network，
        再把当前客户端对应的 global model 参数加载进去。
        """
        net = copy.deepcopy(self.network).to(self.device)
        net.train()

        state_dict = net.state_dict()
        new_state_dict = {}

        for (name, _), param_value in zip(state_dict.items(), start_trajectory):
            new_state_dict[name] = param_value.detach().to(self.device).clone()

        net.load_state_dict(new_state_dict, strict=True)
        return net

    def _build_idlg_dummy_labels(self, args):
        """
        构造 iDLG 预处理阶段使用的 10 个 dummy label。

        这里不再像之前那样预测一个 label 再塞某个 slot，
        而是直接生成完整的 10 张虚拟图像。

        默认采用：
            每类 1 张，共 10 类

        例如 num_classes=10, images_per_class=1 时：
            [0,1,2,3,4,5,6,7,8,9]

        如果未来 images_per_class > 1，则会自动扩展：
            [0,0,1,1,2,2,...]
        """
        labels = []
        for c in range(args.num_classes):
            for _ in range(self.images_per_class):
                labels.append(c)

        labels = torch.tensor(labels, dtype=torch.long, device=self.device)
        return labels

    def _set_idlg_result_to_synthetic_data(self, dummy_data, dummy_labels, args):
        """
        将 iDLG 生成的完整 dummy_data / dummy_labels
        整体写入 FedIG 的 synthetic data。

        这是这次改动的核心：
        不再只注入 1 张图到某个类别 slot，
        而是把 iDLG 最终生成的 10 张图，整体作为当前客户端的虚拟图像集。

        对应关系：
            dummy_data  -> self.image_syn
            dummy_label -> self.label_syn (one-hot)

        要求：
            dummy_data.shape[0] == self.image_syn.shape[0]
        """
        assert dummy_data.shape[0] == self.image_syn.shape[0], \
            f"dummy_data num {dummy_data.shape[0]} != image_syn num {self.image_syn.shape[0]}"

        with torch.no_grad():
            self.image_syn.data.copy_(dummy_data.detach())

            one_hot = F.one_hot(dummy_labels, num_classes=args.num_classes).float()
            self.label_syn.data.copy_(one_hot.to(self.device))

    def _run_idlg_preprocess(self, start_trajectory, end_trajectory, args, client_id=None, c_round=None):
        """
        使用 iDLG 预处理，直接生成完整的 synthetic dataset（10 张图）。

        新逻辑：
            1. 根据客户端模型更新构造 gradient proxy(original_dy_dx)
            2. 使用固定的 10 个 dummy labels（每类 1 张）
            3. 初始化 10 张 dummy_data
            4. 用 iDLG.py 的 LBFGS 逻辑优化这 10 张图
            5. 将优化得到的 10 张图整体写入 self.image_syn / self.label_syn
            6. 然后再交给后续 TESLA/FedIG 双层优化继续 refinement

        注意：
        这里生成的是完整 10 张图，而不是只生成 1 张图。
        """
        info = {
            "applied": False,
            "loss_start": None,
            "loss_end": None,
            "time_sec": 0.0,
        }

        if not getattr(args, "use_idlg_preprocess", False):
            return info

        tic = time.time()

        # 1. 构造客户端 update 对应的梯度代理
        original_dy_dx = self._build_idlg_original_dy_dx(
            start_trajectory=start_trajectory,
            end_trajectory=end_trajectory,
            args=args
        )

        # 2. 加载当前 global model 参数到普通网络
        net = self._load_start_trajectory_to_network(start_trajectory)
        net.train()

        # 3. 构造 10 个 dummy label
        dummy_labels = self._build_idlg_dummy_labels(args)

        # 4. 初始化 10 张 dummy_data
        num_dummy = int(getattr(args, "idlg_num_dummy", self.image_syn.shape[0]))
        expected_num = self.image_syn.shape[0]

        # 为了和当前 FedIG 保持一致，强制 dummy 数量与 synthetic data 数量一致
        if num_dummy != expected_num:
            num_dummy = expected_num

        dummy_data = torch.randn(
            size=(num_dummy, args.channel, args.imsize[0], args.imsize[1]),
            dtype=torch.float,
            device=self.device
        ).requires_grad_(True)

        criterion = nn.CrossEntropyLoss().to(self.device)

        # 5. 使用 iDLG.py 原始的 LBFGS 优化器
        idlg_lr = float(getattr(args, "idlg_lr", 1.0))
        optimizer = torch.optim.LBFGS([dummy_data], lr=idlg_lr)

        iteration = int(getattr(args, "idlg_iteration", 20))
        if iteration <= 0:
            iteration = 1

        loss_start = None
        loss_end = None

        for iters in range(iteration):

            def closure():
                optimizer.zero_grad()

                # forward
                pred = net(dummy_data)

                # cross entropy on fixed dummy labels
                dummy_loss = criterion(pred, dummy_labels)

                # gradient of dummy batch w.r.t. model params
                dummy_dy_dx = torch.autograd.grad(
                    dummy_loss,
                    net.parameters(),
                    create_graph=True
                )

                # iDLG.py 中的梯度差
                grad_diff = 0
                for gx, gy in zip(dummy_dy_dx, original_dy_dx):
                    grad_diff = grad_diff + ((gx - gy) ** 2).sum()

                grad_diff.backward()
                return grad_diff

            optimizer.step(closure)

            current_loss = closure().item()

            if iters == 0:
                loss_start = current_loss
            loss_end = current_loss

            if current_loss < 0.000001:
                break

        # 6. 将 10 张图整体写入 synthetic data
        self._set_idlg_result_to_synthetic_data(
            dummy_data=dummy_data.detach(),
            dummy_labels=dummy_labels.detach(),
            args=args
        )

        # 7. 重建 FedIG/TESLA 后续要用的优化器
        self._reset_synthetic_optimizers(args)

        info["applied"] = True
        info["loss_start"] = loss_start
        info["loss_end"] = loss_end
        info["time_sec"] = time.time() - tic

        del net
        del dummy_data
        del optimizer
        del original_dy_dx

        return info

    def follow_data(self, args,syn_data, syn_label, lr_syn,id):
        self.label_syn, self.image_syn, self.syn_lr =copy.deepcopy(syn_label[id]),  copy.deepcopy(syn_data[id]), copy.deepcopy(lr_syn[id])
        if args.img_optim == "sgd":
            self.optimizer_img = torch.optim.SGD([self.image_syn], lr=args.lr_img, momentum=0.5)
            self.optimizer_label = torch.optim.SGD([self.label_syn], lr=args.lr_label, momentum=0.5)
        else:
            self.optimizer_img = torch.optim.Adam([self.image_syn], lr=args.lr_img)
            self.optimizer_label = torch.optim.Adam([self.label_syn], lr=args.lr_label)
        if args.lr_optim == "sgd":
            self.optimizer_lr = torch.optim.SGD([self.syn_lr], lr=args.lr_lr, momentum=0.5)
        else:
            self.optimizer_lr = torch.optim.Adam([self.syn_lr], lr=args.lr_lr)
        
    def _init_or_zero_grad(self, tensor):
        """Ensure tensor.grad exists and is zeroed."""
        if tensor.grad is None:
            tensor.grad = torch.zeros_like(tensor)
        else:
            tensor.grad.zero_()

    def _scatter_add_grad(self, target_tensor, indices, grad_values):
        """
        Accumulate gradients from a gathered synthetic batch back to the full
        synthetic tensor.

        target_tensor:
            Full synthetic tensor, e.g. self.image_syn or self.label_syn.
        indices:
            Synthetic indices used in the current inner step.
        grad_values:
            Gradient contribution for target_tensor[indices].
        """
        if grad_values is None:
            return

        if target_tensor.grad is None:
            target_tensor.grad = torch.zeros_like(target_tensor)

        with torch.no_grad():
            target_tensor.grad.index_add_(0, indices, grad_values.detach())

    def _rollout_synthetic_sgd_no_graph(
        self,
        student_net,
        starting_params,
        syn_images,
        syn_labels,
        syn_lr,):
        """
        Low-memory forward rollout.

        Input:
            student_net:
                ReparamModule network used for flat-parameter forward.
            starting_params:
                Flattened model parameters at the beginning of reconstruction.
                Shape: [num_params].
            syn_images:
                Synthetic images, self.image_syn.
            syn_labels:
                Synthetic soft labels, self.label_syn.
            syn_lr:
                Synthetic inner-loop learning rate, self.syn_lr.

        Output:
            param_snapshots:
                List of detached flat parameter snapshots.
                Length = self.syn_steps + 1.
                param_snapshots[0] is starting_params.
                param_snapshots[n] is the parameter after n synthetic SGD steps.
            used_indices:
                List of synthetic batch indices used at each step.
                Length = self.syn_steps.
        """
        param_snapshots = [starting_params.detach().clone()]
        used_indices = []

        current_params = starting_params.detach().clone()

        indices_chunks = []

        for step in range(self.syn_steps):
            if not indices_chunks:
                indices = torch.randperm(len(syn_images), device=syn_images.device)
                indices_chunks = list(torch.split(indices, self.batch_syn))

            these_indices = indices_chunks.pop()
            used_indices.append(these_indices.detach().clone())

            # Rebuild only the current-step graph.
            current_params_req = current_params.detach().clone().requires_grad_(True)

            # First pass only needs the parameter trajectory.
            # Do not keep graph to synthetic data in this pass.
            x_batch = syn_images.detach()[these_indices]
            y_batch = syn_labels.detach()[these_indices]

            logits = student_net(x_batch, flat_param=current_params_req)
            ce_loss = kd_loss(logits, y_batch)

            grad_w = torch.autograd.grad(
                ce_loss,
                current_params_req,
                create_graph=False,
                retain_graph=False,
            )[0]

            current_params = current_params_req.detach() - syn_lr.detach() * grad_w.detach()
            param_snapshots.append(current_params.detach().clone())

            del current_params_req, x_batch, y_batch, logits, ce_loss, grad_w

        return param_snapshots, used_indices
    
    def _compute_reconstruction_loss_value(
        self,
        final_params,
        starting_params,
        target_params,):
        """
        Select between the original FedIG relative parameter MSE and
        the full-update cosine-based losses.

        The cosine-based modes compare model updates:
            reconstructed_update = final_params - starting_params
            target_update = target_params - starting_params

        The original mode compares the reconstructed and target absolute
        parameters, normalized by the initial squared parameter distance.
        """
        return fedre_reconstruction_loss(
            final_params,
            starting_params,
            target_params,
            mode=self.reconstruction_loss_mode,
            cosine_weight=self.cosine_loss_weight,
            l2_weight=self.l2_loss_weight,
        )

    def _tesla_backward_reconstruction(
        self,
        student_net,
        param_snapshots,
        used_indices,
        target_params,
        starting_params,
        syn_images,
        syn_labels,
        syn_lr,):
        """
        TESLA-style constant-memory backward for FedRE reconstruction.

        This function does NOT call optimizer.step().
        It only accumulates gradients into:
            syn_images.grad
            syn_labels.grad
            syn_lr.grad

        Input:
            student_net:
                ReparamModule network.
            param_snapshots:
                Detached parameter snapshots from _rollout_synthetic_sgd_no_graph().
            used_indices:
                Synthetic batch indices used in the rollout.
            target_params:
                Flattened target parameters.
            starting_params:
                Flattened starting parameters.
            syn_images:
                self.image_syn, requires_grad=True.
            syn_labels:
                self.label_syn, requires_grad=True.
            syn_lr:
                self.syn_lr, requires_grad=True.

        Output:
            grand_loss:
                Detached scalar reconstruction loss.
        """
        final_params = (
            param_snapshots[-1]
            .detach()
            .clone()
            .requires_grad_(True)
        )

        grand_loss_with_graph = self._compute_reconstruction_loss_value(
            final_params=final_params,
            starting_params=starting_params.detach(),
            target_params=target_params.detach(),
        )

        # The terminal adjoint must match the selected reconstruction loss.
        # Autograd keeps this correct for either reconstruction objective.
        lambda_next = torch.autograd.grad(
            grand_loss_with_graph,
            final_params,
            create_graph=False,
            retain_graph=False,
        )[0].detach()
        grand_loss = grand_loss_with_graph.detach()

        # Make sure grads exist and start from zero.
        self._init_or_zero_grad(syn_images)
        self._init_or_zero_grad(syn_labels)
        self._init_or_zero_grad(syn_lr)

        # Reverse through synthetic SGD steps.
        for step in reversed(range(self.syn_steps)):
            indices = used_indices[step]

            # Current parameter snapshot w_n.
            w_n = param_snapshots[step].detach().clone().requires_grad_(True)

            # Use the same synthetic batch as in the rollout.
            # Do not detach syn_images/syn_labels here, because this pass
            # computes gradients to them.
            x_batch = syn_images[indices]
            y_batch = syn_labels[indices]

            logits = student_net(x_batch, flat_param=w_n)
            ce_loss = kd_loss(logits, y_batch)

            # a_n = grad_w f(K, w_n)
            # create_graph=True is needed because we need d(lambda^T a_n)/dK
            # and d(lambda^T a_n)/dw_n.
            a_n = torch.autograd.grad(
                ce_loss,
                w_n,
                create_graph=True,
                retain_graph=True,
            )[0]

            dot = torch.dot(a_n.reshape(-1), lambda_next.reshape(-1))

            grad_outputs = torch.autograd.grad(
                dot,
                [w_n, x_batch, y_batch],
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )

            grad_dot_w = grad_outputs[0]
            grad_dot_x = grad_outputs[1]
            grad_dot_y = grad_outputs[2]

            if grad_dot_w is None:
                grad_dot_w = torch.zeros_like(w_n)

            # Current step:
            #   w_{n+1} = w_n - syn_lr * a_n
            #
            # Contribution to synthetic images / labels:
            #   delta_K = -syn_lr * d(lambda_{n+1}^T a_n) / dK
            lr_value = syn_lr.detach()

            if grad_dot_x is not None:
                delta_x = -lr_value * grad_dot_x
                self._scatter_add_grad(syn_images, indices, delta_x)

            if grad_dot_y is not None:
                delta_y = -lr_value * grad_dot_y
                self._scatter_add_grad(syn_labels, indices, delta_y)

            # Contribution to syn_lr:
            #   dL/dsyn_lr += -lambda_{n+1}^T a_n
            #
            # syn_lr is normally a scalar tensor in this code.
            delta_lr = -torch.dot(
                lambda_next.reshape(-1),
                a_n.detach().reshape(-1),
            ).detach()

            with torch.no_grad():
                if syn_lr.grad is None:
                    syn_lr.grad = torch.zeros_like(syn_lr)

                if syn_lr.numel() == 1:
                    syn_lr.grad.add_(delta_lr.reshape_as(syn_lr))
                else:
                    # Conservative fallback for non-scalar syn_lr.
                    syn_lr.grad.add_(torch.ones_like(syn_lr) * delta_lr)

            # Reverse recurrence:
            #   lambda_n = lambda_{n+1}
            #              - syn_lr * d(lambda_{n+1}^T a_n) / dw_n
            lambda_prev = lambda_next - lr_value * grad_dot_w.detach()
            lambda_next = lambda_prev.detach()

            del (
                w_n,
                x_batch,
                y_batch,
                logits,
                ce_loss,
                a_n,
                dot,
                grad_outputs,
                grad_dot_w,
                grad_dot_x,
                grad_dot_y,
            )

        return grand_loss

    def synthesize_single(self, start_trajectories,end_trajectories,syn_data, syn_label, lr_syn,  id, args, c_round):

        # ------------------------------------------------------------
        # 判断当前客户端是否是第一次生成 synthetic data。
        # 如果是 cold start，我们优先用 iDLG 直接生成完整的 10 张虚拟图像；
        # 如果不是 cold start，则继续沿用历史 synthetic data。
        # ------------------------------------------------------------
        if len(syn_data[id]) == 0:
            self.reinitilize_date(args)
            iters = self.iteration
            cold_start = True
        else:
            assert len(syn_label[id]) != 0
            self.follow_data(args,syn_data, syn_label, lr_syn,id)
            iters = self.Max_Iter
            cold_start = False

        # ------------------------------------------------------------
        # iDLG preprocessing
        # ------------------------------------------------------------
        # 这里不再是“生成 1 张图塞进某个 slot”，
        # 而是直接用 iDLG 生成完整的 10 张图作为 synthetic dataset，
        # 再把这 10 张图投入后续 FedIG / TESLA 双层优化。
        # ------------------------------------------------------------
        if getattr(args, "use_idlg_preprocess", False):
            idlg_when = getattr(args, "idlg_when", "cold")

            if idlg_when == "cold":
                should_run_idlg = cold_start
            elif idlg_when == "always":
                should_run_idlg = True
            else:
                should_run_idlg = False

            if should_run_idlg:
                start_trajectory_for_idlg = start_trajectories[id][-1]
                end_trajectory_for_idlg = end_trajectories[id][-1]

                idlg_info = self._run_idlg_preprocess(
                    start_trajectory=start_trajectory_for_idlg,
                    end_trajectory=end_trajectory_for_idlg,
                    args=args,
                    client_id=id,
                    c_round=c_round
                )

                """if idlg_info["applied"]:
                    print({
                        "event": "idlg_preprocess_finished",
                        "client_id": id,
                        "round": c_round,
                        "cold_start": cold_start,
                        "idlg_loss_start": idlg_info["loss_start"],
                        "idlg_loss_end": idlg_info["loss_end"],
                        "idlg_time_sec": round(idlg_info["time_sec"], 4),
                    })"""
        
        self.last_reconstruction_diagnostics = None
        true_iter = -1
        for it in range(0, iters):
            start_trajectory = start_trajectories[id][-1]
            end_trajectory = end_trajectories[id][-1]
            
            student_net = ReparamModule(copy.deepcopy(self.network))
            student_net.train()
            num_params = sum([np.prod(p.size()) for p in (student_net.parameters())])
            starting_params = start_trajectory
            target_params = end_trajectory
            ##########################################################################################
            target_params = torch.cat(
                [p.data.to(self.device).reshape(-1) for p in target_params],
                0,
            ).detach()

            starting_params = torch.cat(
                [p.data.to(self.device).reshape(-1) for p in starting_params],
                0,
            ).detach()

            syn_images = self.image_syn
            y_hat = self.label_syn

            # Clear gradients before manually accumulating TESLA-style gradients.
            self.optimizer_img.zero_grad(set_to_none=True)
            self.optimizer_label.zero_grad(set_to_none=True)
            self.optimizer_lr.zero_grad(set_to_none=True)

            # ------------------------------------------------------------
            # First pass:
            # Low-memory synthetic SGD rollout.
            # This saves only detached parameter snapshots, not the whole
            # N-step autograd graph.
            # ------------------------------------------------------------
            param_snapshots, used_indices = self._rollout_synthetic_sgd_no_graph(
                student_net=student_net,
                starting_params=starting_params,
                syn_images=syn_images,
                syn_labels=y_hat,
                syn_lr=self.syn_lr,
            )
            # The selected reconstruction score is used for early stopping
            # and, after synthesis finishes, client anomaly detection.
            grand_loss = self._compute_reconstruction_loss_value(
                final_params=param_snapshots[-1],
                starting_params=starting_params,
                target_params=target_params,
            )
            if self.reconstruction_loss_mode == "original_relative_mse":
                diagnostics = update_diagnostics(
                    final_params=param_snapshots[-1],
                    starting_params=starting_params,
                    target_params=target_params,
                )
                self.last_reconstruction_diagnostics = {
                    name: value.detach().item()
                    for name, value in diagnostics.items()
                }
            # Keep the original early-stop behavior.
            # If already below threshold, do not update synthetic data.
            if grand_loss.detach().cpu() < self.bilevel_stop_threshold:
                true_iter = it + 1
                break

            # ------------------------------------------------------------
            # Second pass:
            # TESLA-style constant-memory backward.
            # It fills:
            #   self.image_syn.grad
            #   self.label_syn.grad
            #   self.syn_lr.grad
            # but does not call optimizer.step().
            # ------------------------------------------------------------
            grand_loss = self._tesla_backward_reconstruction(
                student_net=student_net,
                param_snapshots=param_snapshots,
                used_indices=used_indices,
                target_params=target_params,
                starting_params=starting_params,
                syn_images=syn_images,
                syn_labels=y_hat,
                syn_lr=self.syn_lr,
            )

            # Optional safety checks. Remove them if they slow training.
            assert self.image_syn.grad is not None, "image_syn.grad is None after TESLA backward"
            assert self.label_syn.grad is not None, "label_syn.grad is None after TESLA backward"
            assert self.syn_lr.grad is not None, "syn_lr.grad is None after TESLA backward"

            self.optimizer_img.step()
            self.optimizer_lr.step()
            self.optimizer_label.step()

            del param_snapshots
            del used_indices
            #################################################
        if true_iter != -1:
            iters = true_iter
        return grand_loss.detach().item(), self.image_syn, self.label_syn, self.syn_lr, iters
