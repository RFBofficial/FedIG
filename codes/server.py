import random
from collections import OrderedDict
from copy import deepcopy
import models as model_utils
from utils import *
from client import Device
import hdbscan
from utils import kd_loss, DiffAugment
from defense import (
  multi_krum as aggregate_multi_krum,
  trimmed_mean as aggregate_trimmed_mean,
)
from signguard_defense import signguard as aggregate_signguard
from cosdefense_defense import cosdefense_filter
from foolsgold_defense import foolsgold as aggregate_foolsgold
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def cos_sim_nd(tensor1, tensor2):
    # return 1 - (p * q / (p.norm() * q.norm())).sum()
    dot_product = torch.sum(tensor1 * tensor2)
    norm1 = torch.norm(tensor1)
    norm2 = torch.norm(tensor2)
    similarity = (dot_product+1e-8)/ (norm1 * norm2 + 1e-8)
    return 1-similarity
def cos(a, b):
    res = np.sum(a*b.T)/((np.sqrt(np.sum(a * a.T)) + 1e-9)
                         * (np.sqrt(np.sum(b * b.T))) + 1e-9)
    '''relu'''
    if res < 0:
        res = 0
    return res

def model2vector(model):
    nparr = np.array([])
    for key, var in model.items():
        nplist = var.cpu().numpy()
        nplist = nplist.ravel()
        nparr = np.append(nparr, nplist)
    return nparr

def cosScoreAndClipValue(net1, net2):
    '''net1 -> centre, net2 -> local, net3 -> early model'''
    vector1 = model2vector(net1)
    vector2 = model2vector(net2)

    return cos(vector1, vector2), norm_clip(vector1, vector2)


def norm_clip(nparr1, nparr2):
    '''v -> nparr1, v_clipped -> nparr2'''
    vnum = np.linalg.norm(nparr1, ord=None, axis=None, keepdims=False) + 1e-9
    # import pdb; pdb.set_trace()
    return vnum / (np.linalg.norm(nparr2, ord=None, axis=None, keepdims=False) + 1e-9)


def get_update(update, model):
    '''get the update weight'''
    output = OrderedDict()
    for key, var in update.items():
        output[key] = update[key].detach()-model[key].detach()
    return output

def epoch(mode, dataloader, net, optimizer, criterion, aug=True, args=None):
    loss_avg, acc_avg, num_exp = 0, 0, 0
    net = net.cuda()
    if mode == 'train':
        net.train()
    else:
        net.eval()

    for i_batch, datum in enumerate(dataloader):
        img = datum[0].float().cuda()
        lab = datum[1].cuda()
        if aug and mode == "train":
            img = DiffAugment(img, args.dsa_strategy, param=args.dsa_param)
        n_b = lab.shape[0]
        output = net(img)
        loss = criterion(output, lab)
        if mode == 'train':
            acc = np.sum(np.equal(np.argmax(output.cpu().data.numpy(), axis=-1), np.argmax(lab.cpu().data.numpy(), axis=-1)))
        else:
            acc = np.sum(np.equal(np.argmax(output.cpu().data.numpy(), axis=-1), lab.cpu().data.numpy()))
        loss_avg += loss.item()*n_b
        acc_avg += acc
        num_exp += n_b
        if mode == 'train':
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    loss_avg /= num_exp
    acc_avg /= num_exp

    return loss_avg, acc_avg



class Server(Device):
  def __init__(self, model_names, loader, num_classes=10, dataset = 'cifar10', val_loader=None):
    super().__init__(loader)
    # import pdb; pdb.set_trace()
    print(f"dataset server {dataset}")
    self.model_dict = {model_name : partial(model_utils.get_model(model_name)[0], num_classes=num_classes, dataset = dataset)().to(device) for model_name in model_names}
    self.parameter_dict = {model_name : {key : value for key, value in model.named_parameters()} for model_name, model in self.model_dict.items()}
    self.val_loader = val_loader
    self.my_client = {model_name: partial(model_utils.get_model(model_name)[0], num_classes=num_classes, dataset = dataset)().to(device) for model_name in model_names}
    self.foolsgold_history = {}

    
    self.models = list(self.model_dict.values())


  def evaluate_ensemble(self):
    return eval_op_ensemble(self.models, self.loader)

  def evaluate_validation(self):
    if self.val_loader is None:
      raise ValueError("Server validation loader is not configured")
    return eval_op_ensemble(self.models, self.val_loader)

  def evaluate_client_coalition_validation(self, clients):
    """Evaluate a temporary FedAvg coalition on the server validation set."""
    if self.val_loader is None:
      raise ValueError("Server validation loader is not configured")

    temporary_models = {
      model_name: deepcopy(model)
      for model_name, model in self.model_dict.items()
    }
    clients_by_model = {
      model_name: [
        client
        for client in clients
        if client.model_name == model_name
      ]
      for model_name in temporary_models
    }

    with torch.no_grad():
      for model_name, model_clients in clients_by_model.items():
        if not model_clients:
          continue
        temporary_parameters = dict(
          temporary_models[model_name].named_parameters()
        )
        for parameter_name, target_parameter in temporary_parameters.items():
          source_parameters = [
            client.W[parameter_name].detach().to(
              device=target_parameter.device,
              dtype=target_parameter.dtype,
            )
            for client in model_clients
          ]
          target_parameter.copy_(torch.stack(source_parameters).mean(dim=0))

    result = eval_op_ensemble(
      list(temporary_models.values()),
      self.val_loader,
    )
    del temporary_models
    return float(result["test_accuracy"])

  def evaluate_ensemble_with_preds(self):
    return eval_op_ensemble_with_preds(self.models, self.loader)

  def evaluate_attack(self, loader=None):
    return eval_op_ensemble_attack(self.models, self.loader if not loader else loader)


  def evaluate_tr_lf_attack(self, loader=None):
    return eval_op_ensemble_tr_lf_attack(self.models, self.loader if not loader else loader)

  def evaluate_attack_with_preds(self, loader=None):
    return eval_op_ensemble_attack_with_preds(self.models, self.loader if not loader else loader)


  def centralized_training(self,syn_data, syn_label,args):
    # import pdb; pdb.set_trace()
    syn_data = torch.cat(syn_data[0:72],dim = 0)
    syn_label = torch.cat(syn_label[0:72],dim = 0)
    for model_name in self.my_client:
      evaluate_synset(0, self.my_client[model_name],0.1,syn_data, syn_label, self.loader, args)
    exit()

  def select_clients(self, clients, frac=1.0):
    k = int(len(clients) * frac)
    ordered_clients = sorted(clients, key=lambda client: client.id)
    return ordered_clients[:k]

  def select_clients_masked(self, clients, frac=1.0, mask = None):
    # return [clients[0]]
    available_clients = [item for i, item in enumerate(clients) if mask[i]]
    available_clients = sorted(available_clients, key=lambda client: client.id)
    k=int(len(clients)*frac)
    if k > len(available_clients):
        return available_clients
        raise ValueError("Sample larger than population or not enough masked values.")
    return available_clients[:k]


  def fedavg(self, clients):
    unique_client_model_names = np.unique([client.model_name for client in clients])
    self.weights = torch.Tensor([1. / len(clients)] * len(clients))
    for model_name in unique_client_model_names:
      reduce_average(target=self.parameter_dict[model_name], sources=[client.W for client in clients if client.model_name == model_name])

  def _validate_single_model_clients(self, clients, defense_method):
    if not clients:
      raise ValueError(
        f"{defense_method} requires at least one client"
      )
    model_names = {client.model_name for client in clients}
    if len(model_names) != 1:
      raise ValueError(
        f"{defense_method} requires clients with the same model "
        f"structure, received model names {sorted(model_names)}"
      )
    return next(iter(model_names))

  def _client_updates(self, clients, model_name):
    reference_parameters = self.parameter_dict[model_name]
    updates = []
    for client in clients:
      if list(client.W.keys()) != list(reference_parameters.keys()):
        raise ValueError(
          "Client and server parameter keys or key order differ"
        )
      client_update = OrderedDict()
      for name, reference_parameter in reference_parameters.items():
        client_parameter = client.W[name]
        if client_parameter.shape != reference_parameter.shape:
          raise ValueError(
            f"Client parameter {name!r} shape differs from server"
          )
        client_update[name] = (
          client_parameter.detach()
          - reference_parameter.detach().to(
            device=client_parameter.device,
            dtype=client_parameter.dtype,
          )
        )
      updates.append(client_update)
    return updates

  def apply_aggregated_update(self, model_name, aggregated_update):
    target_parameters = self.parameter_dict[model_name]
    if list(aggregated_update.keys()) != list(target_parameters.keys()):
      raise ValueError(
        "Aggregated update and server parameter keys differ"
      )
    with torch.no_grad():
      for name, target_parameter in target_parameters.items():
        update = aggregated_update[name].to(
          device=target_parameter.device,
          dtype=target_parameter.dtype,
        )
        if update.shape != target_parameter.shape:
          raise ValueError(
            f"Aggregated parameter {name!r} shape differs from server"
          )
        target_parameter.add_(update)

  def prepare_multi_krum(
    self,
    clients,
    f,
    select_count=None,
  ):
    model_name = self._validate_single_model_clients(
      clients,
      "Multi-Krum",
    )
    updates = self._client_updates(clients, model_name)
    aggregated_update, selected_indices, scores = (
      aggregate_multi_krum(
        updates,
        f=f,
        select_count=select_count,
      )
    )
    selected_clients = [
      clients[index]
      for index in selected_indices
    ]
    return {
      "model_name": model_name,
      "aggregated_update": aggregated_update,
      "selected_clients": selected_clients,
      "selected_indices": selected_indices,
      "scores": scores,
      "f": int(f),
      "neighbor_count": len(clients) - int(f) - 2,
    }

  def prepare_trimmed_mean(
    self,
    clients,
    trim_num=None,
    trim_ratio=None,
  ):
    model_name = self._validate_single_model_clients(
      clients,
      "Trimmed-Mean",
    )
    updates = self._client_updates(clients, model_name)
    aggregated_update, resolved_trim_num = (
      aggregate_trimmed_mean(
        updates,
        trim_num=trim_num,
        trim_ratio=trim_ratio,
      )
    )
    return {
      "model_name": model_name,
      "aggregated_update": aggregated_update,
      "trim_num": resolved_trim_num,
      "trim_ratio": trim_ratio,
    }

  def prepare_signguard(
    self,
    clients,
    config=None,
    seed=0,
  ):
    model_name = self._validate_single_model_clients(
      clients,
      "SignGuard",
    )
    updates = self._client_updates(clients, model_name)
    (
      aggregated_update,
      selected_indices,
      diagnostics,
    ) = aggregate_signguard(
      updates,
      config=config,
      seed=seed,
    )
    selected_clients = [
      clients[index]
      for index in selected_indices
    ]
    selected_client_ids = [
      client.id
      for client in selected_clients
    ]
    return {
      "model_name": model_name,
      "aggregated_update": aggregated_update,
      "selected_clients": selected_clients,
      "selected_indices": selected_indices,
      "diagnostics": diagnostics,
      "csv_record": diagnostics.to_csv_record(
        selected_client_ids
      ),
    }

  def prepare_foolsgold(
    self,
    clients,
    config=None,
  ):
    model_name = self._validate_single_model_clients(
      clients,
      "Foolsgold",
    )
    updates = self._client_updates(clients, model_name)
    trainable_parameter_names = [
      name
      for name, parameter in self.parameter_dict[model_name].items()
      if parameter.requires_grad
    ]
    if not trainable_parameter_names:
      raise ValueError(
        "Foolsgold requires at least one trainable model parameter"
      )
    fallback_reasons = []
    if len(trainable_parameter_names) >= 2:
      similarity_parameter_name = trainable_parameter_names[-2]
    else:
      similarity_parameter_name = trainable_parameter_names[-1]
      fallback_reasons.append(
        "single_parameter_uses_last_parameter"
      )

    if not hasattr(self, "foolsgold_history"):
      self.foolsgold_history = {}
    model_history = self.foolsgold_history.setdefault(
      model_name,
      {},
    )
    history_vectors = []
    for client, update in zip(clients, updates):
      current_vector = (
        update[similarity_parameter_name]
        .detach()
        .reshape(-1)
        .to(device="cpu", dtype=torch.float64)
      )
      previous_vector = model_history.get(client.id)
      if previous_vector is None:
        previous_vector = torch.zeros_like(current_vector)
      elif previous_vector.shape != current_vector.shape:
        raise ValueError(
          "Stored FoolsGold history shape differs from the current "
          f"update for client {client.id}"
        )

      if bool(torch.isfinite(current_vector).all().item()):
        accumulated_vector = previous_vector + current_vector
        model_history[client.id] = accumulated_vector.clone()
      else:
        accumulated_vector = previous_vector.clone()
      history_vectors.append(accumulated_vector)

    aggregated_update, diagnostics = aggregate_foolsgold(
      updates,
      history_vectors,
      similarity_parameter_name=similarity_parameter_name,
      config=config,
    )
    if fallback_reasons:
      reasons = [
        reason
        for reason in diagnostics.fallback_reason.split(";")
        if reason
      ]
      for reason in fallback_reasons:
        if reason not in reasons:
          reasons.append(reason)
      diagnostics.fallback_reason = ";".join(reasons)

    predicted_malicious_client_ids = [
      clients[index].id
      for index in diagnostics.predicted_malicious_indices
    ]
    return {
      "model_name": model_name,
      "aggregated_update": aggregated_update,
      "selected_clients": list(clients),
      "selected_indices": list(range(len(clients))),
      "diagnostics": diagnostics,
      "csv_record": diagnostics.to_csv_record(
        predicted_malicious_client_ids
      ),
    }

  def prepare_cosdefense(
    self,
    clients,
    config=None,
  ):
    model_name = self._validate_single_model_clients(
      clients,
      "CosDefense",
    )
    updates = self._client_updates(clients, model_name)
    selected_indices, diagnostics = cosdefense_filter(
      self.parameter_dict[model_name],
      updates,
      config=config,
    )
    selected_clients = [
      clients[index]
      for index in selected_indices
    ]
    selected_client_ids = [
      client.id
      for client in selected_clients
    ]
    invalid_client_ids = [
      clients[index].id
      for index in diagnostics.invalid_indices
    ]
    return {
      "model_name": model_name,
      "selected_clients": selected_clients,
      "selected_indices": selected_indices,
      "diagnostics": diagnostics,
      "csv_record": diagnostics.to_csv_record(
        selected_client_ids,
        invalid_client_ids,
      ),
    }

  def median(self, clients):
        # import pdb; pdb.set_trace()
    unique_client_model_names = np.unique(
        [client.model_name for client in clients])
    for model_name in unique_client_model_names:
      reduce_median(target=self.parameter_dict[model_name], sources=[
                    client.W for client in clients if client.model_name == model_name])

  def TrimmedMean(self, clients, mali_ratio):
    unique_client_model_names = np.unique(
        [client.model_name for client in clients])
    for model_name in unique_client_model_names:
      reduce_trimmed_mean(target=self.parameter_dict[model_name], sources=[
                          client.W for client in clients if client.model_name == model_name], mali_ratio=mali_ratio)

  def krum(self, clients, mali_ratio):
    unique_client_model_names = np.unique([client.model_name for client in clients])
    for model_name in unique_client_model_names:
      reduce_krum(target=self.parameter_dict[model_name], sources=[client.W for client in clients if client.model_name == model_name], mali_ratio = mali_ratio)

  def normbound(self, clients, mali_ratio):
    unique_client_model_names = np.unique([client.model_name for client in clients])
    self.weights = torch.Tensor([1. / len(clients)] * len(clients))
    user_num = len(clients)
    weight = []
    for name in  self.parameter_dict[unique_client_model_names[0]]:
        weight.append(torch.flatten( self.parameter_dict[unique_client_model_names[0]][name].detach()))
    weight = torch.cat(weight)
    new_model = []
    updates = []
    for client in clients:
        source = client.W
        new_model_i = []
        for name in client.W:
            new_model_i.append(torch.flatten(source[name].detach()))
        new_model_i = torch.cat(new_model_i)
        updates_i = new_model_i - weight
        new_model.append(new_model_i)
        updates.append(updates_i)
    new_model = torch.stack(new_model)
    # updates = torch.stack(updates)
    norm_list = [update.norm().unsqueeze(dim=0) for update in updates]
    # import pdb; pdb.set_trace()
    benign_norm_list = []
    for client, norm in zip(clients,norm_list):
      if client.id < (1 - mali_ratio)* user_num:
        benign_norm_list.append(norm)
    if len(benign_norm_list) != 0:
      median_tensor = sum(benign_norm_list)/len(benign_norm_list)
    else:
      median_tensor = sum(norm_list)/len(norm_list)
    # import pdb; pdb.set_trace()
    clipped_models = [update * min(1, (median_tensor+1e-8) / (update.norm()+1e-8)) for update in updates]
    clipped_models = torch.mean(torch.stack(clipped_models), dim=0)
    for model_name in unique_client_model_names:
      idx = 0
      for name in self.parameter_dict[model_name]:
        self.parameter_dict[model_name][name].data = self.parameter_dict[model_name][name].data + clipped_models[idx:(idx+self.parameter_dict[model_name][name].data.numel())].reshape(self.parameter_dict[model_name][name].data.shape)
        idx += self.parameter_dict[model_name][name].data.numel()
