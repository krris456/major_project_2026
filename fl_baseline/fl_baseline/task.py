"""
task.py — the part that actually matters for your project.

This defines:
  1. The model (simple CNN for CIFAR-10-shaped 3x32x32 images)
  2. load_data() — pulls a NON-IID (Dirichlet-split) partition of CIFAR-10
     for a given client. Falls back to synthetic random data when the
     SYNTHETIC=1 env var is set, so you can smoke-test the whole FL pipeline
     offline before burning time on real downloads.
  3. train() / test() — a completely standard local training loop. This is
     the exact function that gets wrapped with Opacus's PrivacyEngine in
     Step 3 of your roadmap — nothing else in this file needs to change
     when you add DP later.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SYNTHETIC = os.environ.get("SYNTHETIC", "0") == "1"


class Net(nn.Module):
    """Small CNN — deliberately simple so training is fast on CPU while
    you're iterating. Swap for a bigger model once the pipeline is proven."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def get_weights(net: nn.Module):
    return [val.cpu().numpy() for val in net.state_dict().values()]


def set_weights(net: nn.Module, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = {k: torch.tensor(np.array(v)) for k, v in params_dict}
    net.load_state_dict(state_dict, strict=True)


def _synthetic_loaders(partition_id: int, batch_size: int = 32):
    """Offline stand-in for real data — proves the FL/train/test plumbing
    works without needing internet access to download CIFAR-10. Do NOT use
    this for your real results, only for debugging the pipeline itself."""
    rng = np.random.default_rng(partition_id)
    n = 200
    x = rng.standard_normal((n, 3, 32, 32)).astype(np.float32)
    y = rng.integers(0, 10, size=n)
    x_t, y_t = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    split = int(n * 0.8)
    train_ds = TensorDataset(x_t[:split], y_t[:split])
    test_ds = TensorDataset(x_t[split:], y_t[split:])
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size),
    )


def load_data(partition_id: int, num_partitions: int, alpha: float = 0.5, batch_size: int = 32):
    """Returns (trainloader, testloader) for ONE client's non-IID slice of
    CIFAR-10. `alpha` controls how skewed the split is — lower alpha =
    more non-IID (each client sees fewer classes, more realistic for your
    'this proves DP+non-IID is harder' story). alpha=0.5 is a reasonable
    starting point; try alpha=0.1 later to show the accuracy hit gets worse."""
    if SYNTHETIC:
        return _synthetic_loaders(partition_id, batch_size)

    from flwr_datasets import FederatedDataset
    from flwr_datasets.partitioner import DirichletPartitioner
    import torchvision.transforms as transforms

    partitioner = DirichletPartitioner(
        num_partitions=num_partitions, partition_by="label", alpha=alpha, seed=42
    )
    fds = FederatedDataset(dataset="uoft-cs/cifar10", partitioners={"train": partitioner})
    partition = fds.load_partition(partition_id).train_test_split(test_size=0.2, seed=42)

    pytorch_transforms = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    )

    def apply_transforms(batch):
        batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
        return batch

    partition = partition.with_transform(apply_transforms)

    def collate(batch):
        imgs = torch.stack([b["img"] for b in batch])
        labels = torch.tensor([b["label"] for b in batch])
        return imgs, labels

    trainloader = DataLoader(partition["train"], batch_size=batch_size, shuffle=True, collate_fn=collate)
    testloader = DataLoader(partition["test"], batch_size=batch_size, collate_fn=collate)
    return trainloader, testloader


def train(net: nn.Module, trainloader, epochs: int, device: torch.device) -> float:
    """Standard local training loop. This is the function Opacus's
    PrivacyEngine wraps in Step 3 — everything else stays the same."""
    net.to(device)
    net.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
    running_loss, n_batches = 0.0, 0
    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
    return running_loss / max(1, n_batches)


def test(net: nn.Module, testloader, device: torch.device):
    net.to(device)
    net.eval()
    criterion = nn.CrossEntropyLoss()
    correct, total, loss_sum, n_batches = 0, 0, 0.0, 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss_sum += criterion(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
            n_batches += 1
    accuracy = correct / max(1, total)
    return loss_sum / max(1, n_batches), accuracy
