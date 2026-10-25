
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

from models.cnn import SimpleCNN

torch.set_num_threads(2)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=False,
    transform=transform
)

# Small subset for quick testing
subset = Subset(dataset, range(256))
loader = DataLoader(subset, batch_size=32, shuffle=True)

model = SimpleCNN()
model.train()

# Check whether model supports DP-SGD
ModuleValidator.validate(model, strict=True)
print("Model is compatible with Opacus!")

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

privacy_engine = PrivacyEngine(accountant="rdp")

# Enable differential privacy
model, optimizer, private_loader = (
    privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        noise_multiplier=1.1,
        max_grad_norm=1.0
    )
)

criterion = nn.CrossEntropyLoss()

# Run a single private training batch
images, labels = next(iter(private_loader))

optimizer.zero_grad()

outputs = model(images)
loss = criterion(outputs, labels)

loss.backward()
optimizer.step()

epsilon = privacy_engine.get_epsilon(
    delta=1e-5
)

print("\nDP-SGD test completed!")
print(f"Training loss: {loss.item():.4f}")
print(f"Example privacy budget epsilon: {epsilon:.4f}")
print("Delta: 1e-5")
