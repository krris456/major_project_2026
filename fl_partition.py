import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,  # already downloaded from your earlier run, this just reuses it
    transform=transform
)

def dirichlet_partition(dataset, num_clients, alpha=0.5, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.array(dataset.targets)
    num_classes = len(set(labels))

    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]
    for idx in class_indices:
        rng.shuffle(idx)

    client_indices = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        proportions = rng.dirichlet(alpha=[alpha] * num_clients)
        split_points = (np.cumsum(proportions) * len(class_indices[c])).astype(int)[:-1]
        for client_id, split in enumerate(np.split(class_indices[c], split_points)):
            client_indices[client_id].extend(split.tolist())

    return client_indices


client_idx_lists = dirichlet_partition(train_dataset, num_clients=5, alpha=0.5)
client_datasets = [Subset(train_dataset, idxs) for idxs in client_idx_lists]

for i, idxs in enumerate(client_idx_lists):
    counts = np.bincount([train_dataset.targets[j] for j in idxs], minlength=10)
    print(f"Client {i}: {len(idxs)} samples, class counts: {counts}")

client_loader = DataLoader(client_datasets[0], batch_size=128, shuffle=True)

images, labels = next(iter(client_loader))
print("Batch shape:", images.shape)
print("Labels in this batch:", labels.unique())
