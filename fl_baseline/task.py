
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.cnn import SimpleCNN as Net


# Same preprocessing as centralized training
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])


def get_weights(net):
    return [
        value.detach().cpu().numpy().copy()
        for value in net.state_dict().values()
    ]


def set_weights(net, parameters):
    state = net.state_dict()

    new_state = {
        key: torch.as_tensor(value, dtype=state[key].dtype)
        for key, value in zip(state.keys(), parameters)
    }

    net.load_state_dict(new_state, strict=True)


def load_data(partition_id, num_partitions, alpha=0.5, batch_size=128):

    train_dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=False,
        transform=transform
    )

    test_dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=False,
        transform=transform
    )

    # Split training data into non-IID client partitions
    rng = np.random.default_rng(42)
    labels = np.array(train_dataset.targets)

    client_indices = [[] for _ in range(num_partitions)]

    for class_id in range(10):
        indices = np.where(labels == class_id)[0]
        rng.shuffle(indices)

        proportions = rng.dirichlet(
            [alpha] * num_partitions
        )

        split_points = (
            np.cumsum(proportions)[:-1] * len(indices)
        ).astype(int)

        splits = np.split(indices, split_points)

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    if not client_indices[partition_id]:
        raise ValueError("Client received no training samples")

    train_subset = Subset(
        train_dataset,
        client_indices[partition_id]
    )

    # Separate, non-overlapping test portions
    test_rng = np.random.default_rng(123)
    test_indices = test_rng.permutation(len(test_dataset))
    test_splits = np.array_split(test_indices, num_partitions)

    test_subset = Subset(
        test_dataset,
        test_splits[partition_id].tolist()
    )

    trainloader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    testloader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return trainloader, testloader


def train(net, trainloader, epochs, device):
    net.to(device)
    net.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=0.001
    )

    total_loss = 0.0
    batches = 0

    for epoch in range(epochs):
        for images, labels in trainloader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = net(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batches += 1

    return total_loss / max(1, batches)


def test(net, testloader, device):
    net.to(device)
    net.eval()

    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    total_loss = 0.0
    batches = 0

    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = net(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
            batches += 1

    accuracy = correct / max(1, total)
    return total_loss / max(1, batches), accuracy

