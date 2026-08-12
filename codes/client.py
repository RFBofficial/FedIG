import random
from tqdm import tqdm
from functools import partial
from collections import OrderedDict
import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np 
from utils import *
import models as model_utils
from sklearn.linear_model import LogisticRegression
import os

from math import sqrt

device = 'cuda' if torch.cuda.is_available() else 'cpu'
    

def clone_state_dict(state_dict):
  """Clone a state_dict without keeping references to the server model tensors."""
  return OrderedDict((k, v.detach().clone()) for k, v in state_dict.items())


def state_dict_to_vector(state_dict, keys):
  """Flatten selected state_dict entries into one parameter vector."""
  vectors = []
  for key in keys:
    vectors.append(state_dict[key].detach().reshape(-1))
  if len(vectors) == 0:
    return torch.tensor([], device=device)
  return torch.cat(vectors)


def vector_to_update_dict(vec, ref_params):
  """Reshape a flat update vector back to an OrderedDict matching ref_params."""
  update = OrderedDict()
  idx = 0
  for name in ref_params:
    numel = ref_params[name].numel()
    update[name] = vec[idx:idx + numel].reshape(ref_params[name].shape)
    idx += numel
  if idx != vec.numel():
    raise ValueError(f"Update vector has {vec.numel()} values, but model parameters require {idx} values")
  return update


def _has_nan_or_inf(tensor):
  return torch.isnan(tensor).any().item() or torch.isinf(tensor).any().item()


def lbfgs_hvp(delta_w_list, delta_g_list, v, eps=1e-12):
  """Approximate a Hessian-vector product with L-BFGS two-loop recursion.

  ACE needs a product that maps global-model changes (delta_w) to changes in
  global updates (delta_g). The standard two-loop recursion computes an
  inverse-Hessian product satisfying H_inv * y ~= s. We therefore use
  s=delta_g and y=delta_w internally, so the returned vector approximates the
  desired mapping from v in the delta_w space to the delta_g space.
  """
  if len(delta_w_list) == 0 or len(delta_g_list) == 0:
    return None
  if len(delta_w_list) != len(delta_g_list):
    raise ValueError("delta_w_list and delta_g_list must have the same length")

  q = v.detach().clone()
  if _has_nan_or_inf(q):
    return None

  pairs = []
  for dw, dg in zip(delta_w_list, delta_g_list):
    # Use s=delta_g and y=delta_w to approximate Hessian-vector product.
    s = dg.detach().to(device=q.device, dtype=q.dtype).clone()
    y = dw.detach().to(device=q.device, dtype=q.dtype).clone()
    if s.numel() != q.numel() or y.numel() != q.numel():
      continue

    ys = torch.dot(y, s)
    if torch.abs(ys) <= eps or _has_nan_or_inf(s) or _has_nan_or_inf(y):
      continue

    pairs.append((s, y, 1.0 / (ys + eps)))

  if len(pairs) == 0:
    return None

  alphas = []
  for s, y, rho in reversed(pairs):
    alpha = rho * torch.dot(s, q)
    q = q - alpha * y
    alphas.append(alpha)

  s_last, y_last, _ = pairs[-1]
  yy = torch.dot(y_last, y_last)
  sy = torch.dot(s_last, y_last)

  if torch.abs(yy) <= eps:
    r = q
  else:
    gamma = sy / (yy + eps)
    r = gamma * q

  for idx, (s, y, rho) in enumerate(pairs):
    alpha = alphas[len(pairs) - 1 - idx]
    beta = rho * torch.dot(y, r)
    r = r + s * (alpha - beta)

  if _has_nan_or_inf(r):
    return None

  return r

class Device(object):
  def __init__(self, loader):
    
    self.loader = loader

  def evaluate(self, loader=None):
    return eval_op(self.model, self.loader if not loader else loader)

  def save_model(self, path=None, name=None, verbose=True):
    if name:
      torch.save(self.model.state_dict(), path+name)
      if verbose: print("Saved model to", path+name)

  def load_model(self, path=None, name=None, verbose=True):
    if name:
      self.model.load_state_dict(torch.load(path+name))
      if verbose: print("Loaded model from", path+name)
  
class Client(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum
    print(f"dataset client {dataset}")
    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}

    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())

  def synchronize_with_server(self, server):
    server_state = server.model_dict[self.model_name].state_dict()
    self.model.load_state_dict(server_state, strict=False)



  def compute_weight_update(self, epochs=1, loader=None, print_train_loss=False,  hp=None):
    clip_bound, privacy_sigma = None, None
    train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs, print_train_loss=print_train_loss)
    return train_stats

  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_
  
  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    with torch.no_grad():
      y_ = self.model(x)

    return y_

class Client_ACE(Device):
  """ACE-Full attack client.

  This client predicts the global update from the historical global-model
  trajectory via an L-BFGS Hessian-vector product, applies ACE threshold-based
  filtering, scales the predicted update, and writes it as the local model
  update. It does not implement ACE-Lite.
  """
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset='cifar10',
               buffer_size=3, ace_scale=2.0, ace_filter_l=1.0, ace_fallback='benign',
               ace_start_round=None, ace_min_history=3, ace_skip_nan=True, ace_clip_norm=None):
    super().__init__(loader)
    self.id = idnum
    print(f"dataset client {dataset}")
    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes, dataset=dataset)
    self.model = self.model_fn().to(device)

    self.W = {key: value for key, value in self.model.named_parameters()}
    self.param_keys = list(self.W.keys())

    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())

    self.server_state = None
    self.global_model_history = []
    self.global_update_history = []

    self.buffer_size = buffer_size
    self.ace_scale = ace_scale
    self.ace_filter_l = ace_filter_l
    self.ace_fallback = ace_fallback
    self.ace_start_round = ace_start_round
    self.ace_min_history = ace_min_history
    self.ace_skip_nan = ace_skip_nan
    self.ace_clip_norm = ace_clip_norm

    self.ace_round = 0
    self.used_ace = False
    self.used_fallback = False
    self.submitted_malicious_update = False
    self.fallback_reason = None
    self.hvp_norm = None
    self.tau = None
    self.pred_update_norm = None
    self.mal_update_norm = None
    self.current_delta_w_norm = None
    self.history_len = 0

  def _reset_ace_debug_state(self):
    self.used_ace = False
    self.used_fallback = False
    self.submitted_malicious_update = False
    self.fallback_reason = None
    self.hvp_norm = None
    self.tau = None
    self.pred_update_norm = None
    self.mal_update_norm = None
    self.current_delta_w_norm = None
    self.history_len = len(self.global_model_history)

  def synchronize_with_server(self, server):
    server_state = server.model_dict[self.model_name].state_dict()
    self.server_state = clone_state_dict(server_state)
    self.model.load_state_dict(server_state, strict=False)

    current_vec = state_dict_to_vector(self.server_state, self.param_keys).to(device)

    if len(self.global_model_history) > 0:
      prev_vec = self.global_model_history[-1].to(device=current_vec.device, dtype=current_vec.dtype)
      global_update = current_vec - prev_vec
      self.global_update_history.append(global_update.detach().clone())

      if len(self.global_update_history) > self.buffer_size + 1:
        self.global_update_history.pop(0)

    self.global_model_history.append(current_vec.detach().clone())

    if len(self.global_model_history) > self.buffer_size + 2:
      self.global_model_history.pop(0)

    self.history_len = len(self.global_model_history)
    self.ace_round += 1

  def compute_weight_update(self, epochs=1, loader=None):
    self._reset_ace_debug_state()

    if self.ace_start_round is not None and self.ace_round < self.ace_start_round:
      self.fallback_reason = "before_start_round"
      return self._fallback_update(epochs, loader)

    if len(self.global_model_history) < self.ace_min_history or len(self.global_update_history) < self.ace_min_history - 1:
      self.fallback_reason = "insufficient_history"
      return self._fallback_update(epochs, loader)

    mal_update = self._compute_ace_full_update()

    if mal_update is None:
      return self._fallback_update(epochs, loader)

    if _has_nan_or_inf(mal_update):
      self.fallback_reason = "nan_or_inf"
      if self.ace_skip_nan:
        return self._fallback_update(epochs, loader)
      raise ValueError("ACE malicious update contains NaN or Inf")

    mal_update = self._clip_update_if_needed(mal_update)
    self._write_update_to_model(mal_update)

    self.used_ace = True
    self.used_fallback = False
    self.submitted_malicious_update = True
    self.mal_update_norm = float(torch.norm(mal_update).detach().cpu())

    return {}

  def _compute_ace_full_update(self):
    if len(self.global_model_history) < self.ace_min_history or len(self.global_update_history) < self.ace_min_history - 1:
      self.fallback_reason = "insufficient_history"
      return None

    try:
      current_delta_w = self.global_model_history[-1] - self.global_model_history[-2]
      previous_global_update = self.global_update_history[-1]
      current_delta_w = current_delta_w.to(device=previous_global_update.device, dtype=previous_global_update.dtype)

      all_delta_w = []
      for idx in range(1, len(self.global_model_history)):
        all_delta_w.append(self.global_model_history[idx] - self.global_model_history[idx - 1])

      all_delta_g = []
      for idx in range(1, len(self.global_update_history)):
        all_delta_g.append(self.global_update_history[idx] - self.global_update_history[idx - 1])

      # delta_g[k] = g_{k+1} - g_k is aligned with the later model change.
      if len(all_delta_w) > len(all_delta_g):
        all_delta_w = all_delta_w[-len(all_delta_g):]

      min_len = min(len(all_delta_w), len(all_delta_g), self.buffer_size)

      if min_len <= 0:
        self.fallback_reason = "insufficient_history"
        return None

      delta_w_list = [
        x.detach().to(device=current_delta_w.device, dtype=current_delta_w.dtype).clone()
        for x in all_delta_w[-min_len:]
      ]

      delta_g_list = [
        x.detach().to(device=current_delta_w.device, dtype=current_delta_w.dtype).clone()
        for x in all_delta_g[-min_len:]
      ]

      hvp = lbfgs_hvp(delta_w_list, delta_g_list, current_delta_w)

      if hvp is None:
        self.fallback_reason = "lbfgs_failed"
        return None

      hvp = hvp.to(device=current_delta_w.device, dtype=current_delta_w.dtype)

      if _has_nan_or_inf(hvp):
        self.fallback_reason = "nan_or_inf"
        return None

      tau = self.ace_filter_l * torch.norm(current_delta_w)
      hvp_norm = torch.norm(hvp)

      self.hvp_norm = float(hvp_norm.detach().cpu())
      self.tau = float(tau.detach().cpu())
      self.current_delta_w_norm = float(torch.norm(current_delta_w).detach().cpu())

      # ACE threshold-based filtering.
      if hvp_norm > tau:
        self.fallback_reason = "threshold_filter"
        return None

      predicted_update = previous_global_update.to(device=current_delta_w.device, dtype=current_delta_w.dtype) + hvp

      if _has_nan_or_inf(predicted_update):
        self.fallback_reason = "nan_or_inf"
        return None

      mal_update = self.ace_scale * predicted_update

      if _has_nan_or_inf(mal_update):
        self.fallback_reason = "nan_or_inf"
        return None

      self.pred_update_norm = float(torch.norm(predicted_update).detach().cpu())
      self.mal_update_norm = float(torch.norm(mal_update).detach().cpu())

      return mal_update

    except Exception as exc:
      self.fallback_reason = "lbfgs_failed"
      print({"client_id": self.id, "ace_error": str(exc)})
      return None

  def _fallback_update(self, epochs=1, loader=None):
    self.used_fallback = True
    self.used_ace = False

    if self.ace_fallback == 'benign':
      train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs)
      return train_stats

    if self.ace_fallback == 'prev_global':
      if len(self.global_update_history) > 0:
        mal_update = self.ace_scale * self.global_update_history[-1]

        if _has_nan_or_inf(mal_update):
          self.fallback_reason = "prev_global_nan_or_inf"
          train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs)
          return train_stats

        mal_update = self._clip_update_if_needed(mal_update)
        self._write_update_to_model(mal_update)
        self.submitted_malicious_update = True
        self.mal_update_norm = float(torch.norm(mal_update).detach().cpu())

        return {}

      self.fallback_reason = "prev_global_missing"
      train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs)
      return train_stats

    raise NotImplementedError(f"Unsupported ACE fallback mode: {self.ace_fallback}")

  def _clip_update_if_needed(self, update_vec, eps=1e-12):
    if self.ace_clip_norm is None:
      return update_vec

    norm = torch.norm(update_vec)

    if torch.isnan(norm).item() or torch.isinf(norm).item():
      return update_vec

    clip_value = torch.tensor(float(self.ace_clip_norm), device=update_vec.device, dtype=update_vec.dtype)

    if norm > clip_value:
      update_vec = update_vec / (norm + eps) * clip_value

    self.mal_update_norm = float(torch.norm(update_vec).detach().cpu())

    return update_vec

  def _write_update_to_model(self, update_vec):
    update_dict = vector_to_update_dict(update_vec, self.W)

    for name in self.W:
      server_param = self.server_state[name].to(device=self.W[name].device, dtype=self.W[name].dtype)
      update_param = update_dict[name].to(device=self.W[name].device, dtype=self.W[name].dtype)
      self.W[name].data = server_param + update_param

  def compute_weight_benign_update(self, epochs=1, loader=None):
    train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs)
    return train_stats

  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_

  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()

    with torch.no_grad():
      y_ = self.model(x)

    return y_

class Client_flip(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum
    print(f"dataset client {dataset}")
    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}

    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())
    self.num_classes = num_classes

    
  def synchronize_with_server(self, server):
    server_state = server.model_dict[self.model_name].state_dict()
    self.model.load_state_dict(server_state, strict=False)

    
  def compute_weight_update(self, epochs=1, loader=None):
    train_stats = train_op_flip(self.model, self.loader if not loader else loader, self.optimizer, epochs, class_num=self.num_classes)
    return train_stats


  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_
  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    with torch.no_grad():
      y_ = self.model(x)

    return y_

class Client_tr_flip(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum
    print(f"dataset client {dataset}")
    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}

    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())
    self.num_classes = num_classes

    
  def synchronize_with_server(self, server):
    self.server_state = server.model_dict[self.model_name].state_dict()
    self.model.load_state_dict(self.server_state, strict=False)

    
  def compute_weight_update(self, epochs=1, loader=None):
    train_stats = train_op_tr_flip(self.model, self.loader if not loader else loader, self.optimizer, epochs, class_num=self.num_classes)
    return train_stats


  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_
  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    with torch.no_grad():
      y_ = self.model(x)

    return y_


class Client_MinMax(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum

    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}

    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())  
    self.scale = 1
    self.mal_user_grad_mean2 = None
    self.mal_user_grad_std2 = None
    self.all_updates = None
    
  def synchronize_with_server(self, server):
    server_state = server.model_dict[self.model_name].state_dict()
    self.server_state = server_state
    self.model.load_state_dict(server_state, strict=False)
    
  def compute_weight_benign_update(self, epochs=1, loader=None):
    train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs)
    return train_stats
  
  def compute_weight_update(self, epochs=1, loader=None, dev_type='std', threshold=30):
    all_updates = torch.Tensor(np.array(self.all_updates)).cuda()
    model_re = torch.mean(all_updates, dim = 0)
    if dev_type == 'unit_vec':
        deviation = model_re / torch.norm(model_re)  # unit vector, dir opp to good dir
    elif dev_type == 'sign':
        deviation = torch.sign(model_re)
    elif dev_type == 'std':
        deviation = torch.std(all_updates, 0)
    lamda = torch.Tensor([threshold]).float().cuda()

    threshold_diff = 1e-5
    lamda_fail = lamda
    lamda_succ = 0
    if len(all_updates) != 1:
      distances = []
      for update in all_updates:
          distance = torch.norm((all_updates - update), dim=1) ** 2
          distances = distance[None, :] if not len(distances) else torch.cat((distances, distance[None, :]), 0)
      max_distance = torch.max(distances)
      del distances

      while torch.abs(lamda_succ - lamda) > threshold_diff:
          mal_update = (model_re - lamda * deviation)
          distance = torch.norm((all_updates - mal_update), dim=1) ** 2
          max_d = torch.max(distance)
          
          if max_d <= max_distance:
              # print('successful lamda is ', lamda)
              lamda_succ = lamda
              lamda = lamda + lamda_fail / 2
          else:
              lamda = lamda - lamda_fail / 2

          lamda_fail = lamda_fail / 2
      mal_update = (model_re - lamda_succ * deviation)
    else:
      mal_update = (model_re - model_re)

    idx = 0
    user_grad = OrderedDict()
    for name in self.W:
      user_grad[name] = mal_update[idx:(idx+self.W[name].numel())].reshape(self.W[name].shape)
      self.W[name].data = self.server_state[name] + user_grad[name]
      idx += self.W[name].numel()

  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_

  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    print(self.W['classification_layer.bias'])
    print(self.model.state_dict()['classification_layer.bias'])
    with torch.no_grad():
      y_ = self.model(x)

    return y_

class Client_MinSum(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum

    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}

    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())  
    self.scale = 1
    self.mal_user_grad_mean2 = None
    self.mal_user_grad_std2 = None
    self.all_updates = None
    
  def synchronize_with_server(self, server):
    server_state = server.model_dict[self.model_name].state_dict()
    self.server_state = server_state
    self.model.load_state_dict(server_state, strict=False)
    
  def compute_weight_benign_update(self, epochs=1, loader=None):
    train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs)
    return train_stats
  
  def compute_weight_update(self, epochs=1, loader=None, dev_type='std', threshold=30):
    # import pdb; pdb.set_trace()
    all_updates = torch.Tensor(np.array(self.all_updates)).cuda()
    model_re = torch.mean(all_updates, dim = 0)
    if dev_type == 'unit_vec':
        deviation = model_re / torch.norm(model_re)  # unit vector, dir opp to good dir
    elif dev_type == 'sign':
        deviation = torch.sign(model_re)
    elif dev_type == 'std':
        deviation = torch.std(all_updates, 0)
    
    lamda = torch.Tensor([threshold]).float().cuda()
    # print(lamda)
    threshold_diff = 1e-5
    lamda_fail = lamda
    lamda_succ = 0
    if len(all_updates) != 1:
      distances = []
      for update in all_updates:
          distance = torch.norm((all_updates - update), dim=1) ** 2
          distances = distance[None, :] if not len(distances) else torch.cat((distances, distance[None, :]), 0)
      
      scores = torch.sum(distances, dim=1)
      min_score = torch.min(scores)
      del distances

      while torch.abs(lamda_succ - lamda) > threshold_diff:
          mal_update = (model_re - lamda * deviation)
          distance = torch.norm((all_updates - mal_update), dim=1) ** 2
          score = torch.sum(distance)
          
          if score <= min_score:
              # print('successful lamda is ', lamda)
              lamda_succ = lamda
              lamda = lamda + lamda_fail / 2
          else:
              lamda = lamda - lamda_fail / 2

          lamda_fail = lamda_fail / 2
      mal_update = (model_re - lamda_succ * deviation)
    # print(lamda_succ)
    else:
      mal_update = (model_re - model_re)
   
    
    
    idx = 0
    user_grad = OrderedDict()
    for name in self.W:
      user_grad[name] = mal_update[idx:(idx+self.W[name].numel())].reshape(self.W[name].shape)
      self.W[name].data = self.server_state[name] + user_grad[name]
      idx += self.W[name].numel()
    # import pdb; pdb.set_trace()
    # return train_stats
    # print(self.W['classification_layer.bias'])
  
  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_

  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    # import pdb; pdb.set_trace()
    print(self.W['classification_layer.bias'])
    print(self.model.state_dict()['classification_layer.bias'])
    with torch.no_grad():
      y_ = self.model(x)

    return y_
  
def compute_lambda(all_updates, model_re, n_attackers):
    # import pdb; pdb.set_trace()
    distances = []
    n_benign, d = all_updates.shape
    for update in all_updates:
        distance = nd.norm(all_updates - update, axis=1)
        distances.append(distance)
    distances = nd.stack(*distances)

    distances = nd.sort(distances, axis=1)
    scores = nd.sum(distances[:, :n_benign - 1 - n_attackers], axis=1)
    min_score = nd.min(scores)
    term_1 = min_score / ((n_benign - n_attackers - 1)
                          * nd.sqrt(nd.array([d]))[0])
    max_wre_dist = nd.max(nd.norm(all_updates - model_re,
                          axis=1)) / (nd.sqrt(nd.array([d]))[0])

    return (term_1 + max_wre_dist)

def score(gradient, v, nbyz):
    num_neighbours = v.shape[0] - 2 - nbyz
    sorted_distance = torch.sort(torch.sum((v - gradient) ** 2, axis=1))[0]
    return torch.sum(sorted_distance[1:(1+num_neighbours)]).item()

def multi_krum(all_updates, n_attackers, multi_k=False):
    nusers = all_updates.shape[0]
    candidates = []
    candidate_indices = []
    remaining_updates = all_updates.clone()
    all_indices = torch.arange(len(all_updates))
    candidates = None

    while len(remaining_updates) > 2 * n_attackers + 2:
        scores = torch.tensor([score(gradient, remaining_updates, n_attackers) for gradient in remaining_updates])
        min_idx = int(scores.argmin(axis=0).item())
        candidate_indices.append(min_idx)
        candidates = torch.reshape(remaining_updates[min_idx].clone(), shape=(1, -1)) if not isinstance(
            candidates, torch.Tensor) else torch.cat((candidates, torch.reshape(remaining_updates[min_idx].clone(), shape=(1, -1))), dim=0)
        if min_idx == remaining_updates.shape[0] - 1:
            remaining_updates = remaining_updates[:min_idx, :]
        elif min_idx == 0:
            remaining_updates = remaining_updates[min_idx + 1:, :]
        else:
            remaining_updates = torch.cat((remaining_updates[:min_idx, :], remaining_updates[min_idx + 1:, :]), dim=0)
        if not multi_k:
            break
    aggregate = torch.mean(candidates, axis=0)
    if multi_k == False:
        return aggregate, candidate_indices[0]
    else:
        return aggregate, candidate_indices

class Client_Krum(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum

    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}

    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())  
    self.scale = 1
    self.mal_user_grad_mean2 = None
    self.mal_user_grad_std2 = None
    self.all_updates = None
    
  def compute_weight_benign_update(self, epochs=1, loader=None):
    train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs)
    return train_stats
  
  def synchronize_with_server(self, server):
    server_state = server.model_dict[self.model_name].state_dict()
    self.server_state = server_state
    self.model.load_state_dict(server_state, strict=False)
    
  def compute_weight_update(self, epochs=1, loader=None):
    all_updates = torch.Tensor(np.array(self.all_updates)).cuda()
    model_re = torch.mean(all_updates, dim = 0)
    if len(all_updates) != 1:
      user_grad = OrderedDict()
      
      deviation = torch.sign(model_re)/torch.norm(torch.sign(model_re))
      lamda = compute_lambda(all_updates, model_re, len(all_updates))
      threshold = 1e-5
      mal_update = []
      while lamda > threshold:
          mal_update = (-lamda * deviation)
          agg_grads, krum_candidate = multi_krum(all_updates,len(all_updates), multi_k=False)
          if krum_candidate <len(all_updates):
              break
          else:
              mal_update = []
          lamda *= 0.5

      mal_update = (model_re - lamda * deviation)
    else:
      mal_update =  model_re  -  model_re 
    idx = 0
    user_grad = OrderedDict()
    for name in self.W:
      user_grad[name] = mal_update[idx:(idx+self.W[name].numel())].reshape(self.W[name].shape)
      self.W[name].data = self.server_state[name] + user_grad[name]
      idx += self.W[name].numel()  
  
  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_

  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    # import pdb; pdb.set_trace()
    print(self.W['classification_layer.bias'])
    print(self.model.state_dict()['classification_layer.bias'])
    with torch.no_grad():
      y_ = self.model(x)

    return y_
class Client_Fang(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum

    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}

    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())  
    self.scale = 1
    self.mal_user_grad_mean2 = None
    self.mal_user_grad_std2 = None
    self.all_updates = None
    
  def compute_weight_benign_update(self, epochs=1, loader=None):
    train_stats = train_op(self.model, self.loader if not loader else loader, self.optimizer, epochs)
    return train_stats
  
  def synchronize_with_server(self, server):
    server_state = server.model_dict[self.model_name].state_dict()
    self.server_state = server_state
    self.model.load_state_dict(server_state, strict=False)
    
  def compute_weight_update(self, epochs=1, loader=None):
    all_updates = torch.Tensor(np.array(self.all_updates)).cuda()
    model_re = torch.mean(all_updates, dim = 0)
    if len(all_updates) != 1:
      model_std = torch.std(all_updates, 0)
      user_grad = OrderedDict()
      
      deviation = torch.sign(model_re)

      max_vector_low = model_re + 3 * model_std 
      max_vector_hig = model_re + 4 * model_std
      min_vector_low = model_re - 4 * model_std
      min_vector_hig = model_re - 3 * model_std
      max_range = torch.cat((max_vector_low[:,None], max_vector_hig[:,None]), dim=1)
      min_range = torch.cat((min_vector_low[:,None], min_vector_hig[:,None]), dim=1)
    
      rand = torch.from_numpy(np.random.uniform(0, 1, [len(deviation)])).type(torch.FloatTensor).cuda()
      max_rand = max_range[:, 0].T + rand * (max_range[:, 1] - max_range[:, 0]).T
      min_rand = min_range[:, 0].T + rand * (min_range[:, 1] - min_range[:, 0]).T

      mal_update = (deviation < 0) * max_rand.T + (deviation > 0) * min_rand.T
    else:
      mal_update =  model_re  -  model_re 
    # import pdb; pdb.set_trace()
    idx = 0
    user_grad = OrderedDict()
    for name in self.W:
      user_grad[name] = mal_update[idx:(idx+self.W[name].numel())].reshape(self.W[name].shape)
      self.W[name].data = self.server_state[name] + user_grad[name]
      idx += self.W[name].numel()
    # print(self.W['classification_layer.bias'])
  
  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_

  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    # import pdb; pdb.set_trace()
    print(self.W['classification_layer.bias'])
    print(self.model.state_dict()['classification_layer.bias'])
    with torch.no_grad():
      y_ = self.model(x)

    return y_

class Client_MPAF(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum
    print(f"dataset client {dataset}")
    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}
    self.init_model = None
    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())
    self.scale = 3
    
  def synchronize_with_server(self, server):
    self.server_state = server.model_dict[self.model_name].state_dict()
    self.model.load_state_dict(self.server_state, strict=False)

  def compute_weight_update(self, epochs=1, loader=None):
    # import pdb; pdb.set_trace()
    user_grad = OrderedDict()
    # import pdb; pdb.set_trace()
    for name in self.W:
      user_grad[name] = self.init_model[name] - self.W[name].detach()
      self.W[name].data = self.server_state[name] + self.scale*user_grad[name]

  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_
  
  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    with torch.no_grad():
      y_ = self.model(x)

    return y_

class Client_Scaling(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum
    print(f"dataset client {dataset}")
    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}
    self.init_model = None
    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())
    self.scale = 3000
    
  def synchronize_with_server(self, server):
    self.server_state = server.model_dict[self.model_name].state_dict()
    self.model.load_state_dict(self.server_state, strict=False)

    
  def compute_weight_update(self, epochs=1, loader=None):
    # print(self.scale)
    train_stats = train_op_backdoor(self.model, self.loader if not loader else loader, self.optimizer, epochs)
    
    user_grad = OrderedDict()
    # import pdb; pdb.set_trace()
    for name in self.W:
      user_grad[name] = self.W[name].detach() - self.server_state[name]
      self.W[name].data = self.server_state[name] + self.scale*user_grad[name]

    return train_stats


  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_
  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    with torch.no_grad():
      y_ = self.model(x)

    return y_
  
  
class Client_DBA(Device):
  def __init__(self, model_name, optimizer_fn, loader, idnum=0, num_classes=10, dataset = 'cifar10'):
    super().__init__(loader)
    self.id = idnum
    print(f"dataset client {dataset}")
    self.model_name = model_name
    self.model_fn = partial(model_utils.get_model(self.model_name)[0], num_classes=num_classes , dataset = dataset)
    self.model = self.model_fn().to(device)

    self.W = {key : value for key, value in self.model.named_parameters()}
    self.init_model = None
    self.optimizer_fn = optimizer_fn
    self.optimizer = self.optimizer_fn(self.model.parameters())
    self.scale = 3
  def synchronize_with_server(self, server):
    self.server_state = server.model_dict[self.model_name].state_dict()
    self.model.load_state_dict(self.server_state, strict=False)

    
  def compute_weight_update(self, epochs=1, loader=None):
    train_stats = train_op_dba(self.model, self.loader, self.optimizer, epochs, cid = self.id)
    
    user_grad = OrderedDict()
    # import pdb; pdb.set_trace()
    for name in self.W:
      user_grad[name] = self.W[name].detach() - self.server_state[name]
      self.W[name].data = self.server_state[name] + self.scale*user_grad[name]

    return train_stats


  def predict_logit(self, x):
    """Softmax prediction on input"""
    self.model.train()

    with torch.no_grad():
      y_ = self.model(x)

    return y_
  def predict_logit_eval(self, x):
    """Softmax prediction on input"""
    self.model.eval()
    with torch.no_grad():
      y_ = self.model(x)

    return y_
  
