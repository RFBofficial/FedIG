import torch, torchvision
import numpy as np
import os, pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import fetch_20newsgroups_vectorized
import torch
import json
import numpy as np
import os

from torch.utils.data import Dataset
from torch.utils.data import DataLoader, TensorDataset
from collections import defaultdict


def dataset_targets(dataset):
  """Return targets for a dataset, including nested Subset objects."""
  if isinstance(dataset, torch.utils.data.Subset):
    parent_targets = dataset_targets(dataset.dataset)
    return np.asarray(parent_targets)[np.asarray(dataset.indices)]
  if hasattr(dataset, "targets"):
    return np.asarray(dataset.targets)
  if hasattr(dataset, "labels"):
    return np.asarray(dataset.labels)
  if isinstance(dataset, TensorDataset) and len(dataset.tensors) >= 2:
    return dataset.tensors[1].detach().cpu().numpy()
  raise TypeError(
    f"Cannot extract targets from dataset type {type(dataset).__name__}"
  )


def split_train_validation(dataset, validation_fraction=0.1, seed=0):
  """Create a deterministic stratified server validation split."""
  validation_fraction = float(validation_fraction)
  if not 0.0 < validation_fraction < 1.0:
    raise ValueError("validation_fraction must be in (0, 1)")
  if len(dataset) < 2:
    raise ValueError("At least two training examples are required")

  indices = np.arange(len(dataset))
  targets = dataset_targets(dataset)
  try:
    train_indices, validation_indices = train_test_split(
      indices,
      test_size=validation_fraction,
      random_state=seed,
      shuffle=True,
      stratify=targets,
    )
  except ValueError:
    train_indices, validation_indices = train_test_split(
      indices,
      test_size=validation_fraction,
      random_state=seed,
      shuffle=True,
    )

  return (
    torch.utils.data.Subset(dataset, train_indices.tolist()),
    torch.utils.data.Subset(dataset, validation_indices.tolist()),
  )


class GaussianNoiseDataset(Dataset):
  """Add client-specific Gaussian noise to normalized training images."""

  def __init__(self, dataset, noise_level):
    self.dataset = dataset
    self.noise_level = float(noise_level)
    if not np.isfinite(self.noise_level):
      raise ValueError("Gaussian noise level must be finite")
    if not 0.0 <= self.noise_level <= 1.0:
      raise ValueError("Gaussian noise level must be in [0, 1]")

  def __len__(self):
    return len(self.dataset)

  def __getitem__(self, index):
    image, target = self.dataset[index]
    if self.noise_level == 0.0:
      return image, target
    if not isinstance(image, torch.Tensor):
      raise TypeError(
        "GaussianNoiseDataset expects tensor images after transforms"
      )

    noisy_image = image + torch.randn_like(image) * self.noise_level
    return noisy_image, target


def resolve_client_gaussian_noise_levels(noise_levels, n_clients):
  """Validate one Gaussian noise level for every client."""
  if noise_levels is None:
    return [0.0] * n_clients
  if isinstance(noise_levels, torch.Tensor):
    noise_levels = noise_levels.detach().cpu().tolist()
  elif isinstance(noise_levels, np.ndarray):
    noise_levels = noise_levels.tolist()

  if not isinstance(noise_levels, (list, tuple)):
    raise TypeError(
      "client_gaussian_noise_levels must be an array with one value per client"
    )
  if len(noise_levels) != n_clients:
    raise ValueError(
      "client_gaussian_noise_levels length must equal the number of clients: "
      f"{len(noise_levels)} != {n_clients}"
    )

  resolved = [float(level) for level in noise_levels]
  for client_id, level in enumerate(resolved):
    if not np.isfinite(level) or not 0.0 <= level <= 1.0:
      raise ValueError(
        "Gaussian noise level must be finite and in [0, 1]: "
        f"client_id={client_id}, level={level}"
      )
  return resolved


def split_dirichlet(labels, n_clients, n_data, alpha, double_stochstic=True, seed=0):
    '''Splits data among the clients according to a dirichlet distribution with parameter alpha'''

    np.random.seed(seed)

    if isinstance(labels, torch.Tensor):
      labels = labels.numpy()
    
    n_classes = np.max(labels)+1
    # import pdb; pdb.set_trace()
    label_distribution = np.random.dirichlet([alpha]*n_clients, n_classes)

    if double_stochstic:
      label_distribution = make_double_stochstic(label_distribution)

    class_idcs = [np.argwhere(np.array(labels)==y).flatten() 
           for y in range(n_classes)]

    client_idcs = [[] for _ in range(n_clients)]
    for c, fracs in zip(class_idcs, label_distribution):
        for i, idcs in enumerate(np.split(c, (np.cumsum(fracs)[:-1]*len(c)).astype(int))):
            client_idcs[i] += [idcs]

    client_idcs = [np.concatenate(idcs) for idcs in client_idcs]

    print_split(client_idcs, labels)
  
    return client_idcs

def get_cinic10(path):
    cinic_directory = '../data/cinic10'
    cinic_mean = [0.47889522, 0.47227842, 0.43047404]
    cinic_std = [0.24205776, 0.23828046, 0.25874835]
    train_data = torchvision.datasets.ImageFolder(cinic_directory + '/train', transform=torchvision.transforms.Compose([torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(mean=cinic_mean,std=cinic_std)]))
    test_data = torchvision.datasets.ImageFolder(cinic_directory + '/test', transform=torchvision.transforms.Compose([torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(mean=cinic_mean,std=cinic_std)]))
    return train_data, test_data

def get_cifar10(path):
  transforms = torchvision.transforms.Compose([
                                          torchvision.transforms.ToTensor(),
                                          torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), 
                                                               (0.2023, 0.1994, 0.2010))
                                          ])
  train_data = torchvision.datasets.CIFAR10(root=path+"CIFAR", train=True, download=True, transform=transforms)
  test_data = torchvision.datasets.CIFAR10(root=path+"CIFAR", train=False, download=True, transform=transforms)

  return train_data, test_data

def get_fmnist(path):
    transforms = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_data = torchvision.datasets.FashionMNIST(root=path+"FMNIST", train=True, download=True, transform=transforms)
    test_data = torchvision.datasets.FashionMNIST(root=path+"FMNIST", train=False, download=True, transform=transforms)

    return train_data, test_data


def read_dir(data_dir):
    clients = []
    groups = []
    data = defaultdict(lambda: None)

    files = os.listdir(data_dir)
    files = [f for f in files if f.endswith('.json')]
    for f in files:
        file_path = os.path.join(data_dir, f)
        with open(file_path, 'r') as inf:
            cdata = json.load(inf)
        clients.extend(cdata['users'])
        if 'hierarchies' in cdata:
            groups.extend(cdata['hierarchies'])
        data.update(cdata['user_data'])

    clients = list(sorted(data.keys()))
    return clients, groups, data

def read_data(train_data_dir, test_data_dir):
    """Parses data in given train and test data directories
    assumes:
    - the data in the input directories are .json files with
        keys 'users' and 'user_data'
    - the set of train set users is the same as the set of test set users

    Return:
        clients: list of client ids
        groups: list of group ids; empty list if none found
        train_data: dictionary of train data
        test_data: dictionary of test data
    """
    train_clients, train_groups, train_data = read_dir(train_data_dir)
    test_clients, test_groups, test_data = read_dir(test_data_dir)

    assert train_clients == test_clients
    assert train_groups == test_groups

    return train_clients, train_groups, train_data, test_data

def get_data(dataset, path):
  return { "fmnist": get_fmnist, "cifar10" : get_cifar10, "cinic10" : get_cinic10}[dataset](path)


def balanced_sample_indices(labels, total_data, seed=0):
  """Samples an equal number of examples from every class."""
  if total_data is None:
    return None

  total_data = int(total_data)
  if total_data <= 0:
    return None

  if isinstance(labels, torch.Tensor):
    labels = labels.numpy()
  labels = np.array(labels)
  classes = np.unique(labels)
  n_classes = len(classes)

  if total_data % n_classes != 0:
    raise ValueError("total_data must be divisible by the number of classes for balanced sampling.")

  n_per_class = total_data // n_classes
  rng = np.random.default_rng(seed)
  sampled_idcs = []
  class_counts = {}

  for cls in classes:
    cls_idcs = np.argwhere(labels == cls).flatten()
    if n_per_class > len(cls_idcs):
      raise ValueError(
          f"total_data requires {n_per_class} samples for class {cls}, "
          f"but only {len(cls_idcs)} are available."
      )
    sampled = rng.choice(cls_idcs, n_per_class, replace=False)
    sampled_idcs.append(sampled)
    class_counts[int(cls)] = n_per_class

  sampled_idcs = np.concatenate(sampled_idcs)
  rng.shuffle(sampled_idcs)
  print(f"Balanced training subset: total={len(sampled_idcs)}, per_class={class_counts}")
  return sampled_idcs


def get_loaders(
  train_data,
  test_data,
  n_clients=10,
  alpha=0,
  batch_size=128,
  n_data=None,
  num_workers=0,
  seed=0,
  client_gaussian_noise_levels=None,
):
#   import pdb; pdb.set_trace()
  all_labels = dataset_targets(train_data)
  sample_idcs = balanced_sample_indices(all_labels, n_data, seed=seed)
  if sample_idcs is not None:
    train_data = torch.utils.data.Subset(train_data, sample_idcs)
    labels = all_labels[sample_idcs]
  else:
    labels = all_labels

  subset_idcs = split_dirichlet(labels, n_clients, n_data, alpha, seed=seed)
  client_data = [torch.utils.data.Subset(train_data, subset_idcs[i]) for i in range(n_clients)]
  noise_levels = resolve_client_gaussian_noise_levels(
    client_gaussian_noise_levels,
    n_clients,
  )
  client_data = [
    GaussianNoiseDataset(subset, noise_levels[client_id])
    for client_id, subset in enumerate(client_data)
  ]


  client_loaders = [torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=num_workers) for subset in client_data]
  test_loader = torch.utils.data.DataLoader(test_data, batch_size=256, num_workers=num_workers)
#   import pdb; pdb.set_trace()
  return client_loaders, test_loader

def get_loaders_classes(train_data, test_data, n_clients=10, alpha=0, batch_size=128, n_data=None, num_workers=0, seed=0, classes =  [0,2,4], total_num = 1500, indices=None):
    print(f"number of clients {n_clients}")
    if indices is None:
        num_per_class= int(total_num/len(classes))
        n_clients = len(classes)
        classwise_indices = [[i for i in range(len(train_data)) if train_data.targets[i] == j] for j in classes]
        for i, class_ind in enumerate(classwise_indices):
            for j in class_ind:
                train_data.targets[j] = i
        classwise_indices_sampled = [np.random.choice(indices, num_per_class, replace=False) for indices in classwise_indices]
    else:
        classwise_indices_sampled = indices
        for i, class_ind in enumerate(classwise_indices_sampled):
            for j in class_ind:
                train_data.targets[j] = i
    client_data = [torch.utils.data.Subset(train_data, classwise_indices_sampled[i]) for i in range(n_clients)]
    # client_data = [torch.utils.data.Subset(train_data, np.concatenate(classwise_indices_sampled)) for i in range(n_clients)]
    classwise_indices_test = [i for i in range(len(test_data)) if test_data.targets[i] in classes]
    for i in classwise_indices_test:
        test_data.targets[i] = classes.index(test_data.targets[i])
    test_data = torch.utils.data.Subset(test_data, classwise_indices_test)
    client_loaders = [torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=num_workers) for subset in client_data]
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=256, num_workers=num_workers)
    print(f"number of data per class: {[len(x) for x in classwise_indices_sampled]}:")
    print("train class sampled indices:")
    print(classwise_indices_sampled)
    print("test class sampled indices:")
    print(classwise_indices_test)
    return client_loaders, test_loader, classwise_indices_sampled



from torch.utils.data import Dataset
class my_subset(Dataset):
    r"""
    Subset of a dataset at specified indices.

    Arguments:
        dataset (Dataset): The whole Dataset
        indices (sequence): Indices in the whole set selected for subset
        labels(sequence) : targets as required for the indices. will be the same length as indices
    """
    def __init__(self, dataset, indices,labels):
        self.dataset = dataset
        self.indices = indices
        labels_hold = torch.ones(len(dataset)).type(torch.long) *300 #( some number not present in the #labels just to make sure
        # import pdb; pdb.set_trace()
        labels_hold[self.indices] = torch.LongTensor(labels )
        self.labels = labels_hold
        self.targets = torch.LongTensor(labels )
    def __getitem__(self, idx):
        image = self.dataset[self.indices[idx]][0]
        label = self.labels[self.indices[idx]]
        return (image, label)

    def __len__(self):
        return len(self.indices)


def split_dirichlet(labels, n_clients, n_data, alpha, double_stochstic=True, seed=0):
    '''Splits data among the clients according to a dirichlet distribution with parameter alpha'''

    np.random.seed(seed)

    if isinstance(labels, torch.Tensor):
      labels = labels.numpy()
    
    n_classes = np.max(labels)+1
    # import pdb; pdb.set_trace()
    label_distribution = np.random.dirichlet([alpha]*n_clients, n_classes)

    if double_stochstic:
      label_distribution = make_double_stochstic(label_distribution)

    class_idcs = [np.argwhere(np.array(labels)==y).flatten() 
           for y in range(n_classes)]

    client_idcs = [[] for _ in range(n_clients)]
    for c, fracs in zip(class_idcs, label_distribution):
        for i, idcs in enumerate(np.split(c, (np.cumsum(fracs)[:-1]*len(c)).astype(int))):
            client_idcs[i] += [idcs]

    client_idcs = [np.concatenate(idcs) for idcs in client_idcs]

    print_split(client_idcs, labels)
  
    return client_idcs

def make_double_stochstic(x):
    rsum = None
    csum = None

    n = 0 
    while n < 1000 and (np.any(rsum != 1) or np.any(csum != 1)):
        x /= x.sum(0)
        x = x / x.sum(1)[:, np.newaxis]
        rsum = x.sum(1)
        csum = x.sum(0)
        n += 1

    return x



def print_split(idcs, labels):
  n_labels = np.max(labels) + 1 
  print("Data split:")
  splits = []
  for i, idccs in enumerate(idcs):
    split = np.sum(np.array(labels)[idccs].reshape(1,-1)==np.arange(n_labels).reshape(-1,1), axis=1)
    splits += [split]
    if len(idcs) < 30 or i < 10 or i>len(idcs)-10:
      print(" - Client {}: {:55} -> sum={}".format(i,str(split), np.sum(split)), flush=True)
    elif i==len(idcs)-10:
      print(".  "*10+"\n"+".  "*10+"\n"+".  "*10)

  print(" - Total:     {}".format(np.stack(splits, axis=0).sum(axis=0)))
  print()




class IdxSubset(torch.utils.data.Dataset):

    def __init__(self, dataset, indices, return_index):
        self.dataset = dataset
        self.indices = indices
        self.return_index = return_index

    def __getitem__(self, idx):
        if self.return_index:
          return self.dataset[self.indices[idx]], idx
        else:
          return self.dataset[self.indices[idx]]#, idx

    def __len__(self):
        return len(self.indices)
