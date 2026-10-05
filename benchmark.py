
import time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.cnn import SimpleCNN


# -------------------------
# Configuration
# -------------------------

BATCH_SIZE = 128

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CPU threads:", torch.get_num_threads())


# -------------------------
# CIFAR-10 dataset
# -------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])


print("\nLoading CIFAR-10...")

dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

print("Dataset loaded.")
print("Number of images:", len(dataset))


# -------------------------
# DataLoader
# -------------------------

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


# -------------------------
# Model
# -------------------------

print("\nCreating model...")

model = SimpleCNN()

criterion = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# -------------------------
# Get one batch
# -------------------------

images, labels = next(iter(loader))

print("Batch shape:", images.shape)
print("Labels shape:", labels.shape)


# -------------------------
# Warm-up
# -------------------------

print("\nRunning warm-up...")

for i in range(2):

    optimizer.zero_grad()

    outputs = model(images)

    loss = criterion(outputs, labels)

    loss.backward()

    optimizer.step()


# -------------------------
# Benchmark
# -------------------------

print("\nBenchmarking 10 batches...")

start = time.time()

for i in range(10):

    optimizer.zero_grad()

    # Forward pass
    outputs = model(images)

    # Calculate loss
    loss = criterion(outputs, labels)

    # Backward pass
    loss.backward()

    # Update weights
    optimizer.step()


end = time.time()


# -------------------------
# Results
# -------------------------

total_time = end - start
average_time = total_time / 10

print("\n==============================")
print("        BENCHMARK RESULT")
print("==============================")

print(f"10 batches took: {total_time:.2f} seconds")
print(f"Average per batch: {average_time:.2f} seconds")

print("==============================")
