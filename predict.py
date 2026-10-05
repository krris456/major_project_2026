import torch
from torchvision import datasets, transforms
from models.cnn import SimpleCNN


# -------------------------
# Device
# -------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------
# CIFAR-10 classes
# -------------------------

classes = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


# -------------------------
# Transform
# -------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])


# -------------------------
# Load CIFAR-10 test data
# -------------------------

test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


# -------------------------
# Load model
# -------------------------

model = SimpleCNN().to(DEVICE)

# IMPORTANT:
# This requires a saved model file.
model.load_state_dict(
    torch.load("model.pth", map_location=DEVICE)
)

model.eval()


# -------------------------
# Select an image
# -------------------------

image, label = test_dataset[0]

image = image.unsqueeze(0).to(DEVICE)


# -------------------------
# Prediction
# -------------------------

with torch.no_grad():

    outputs = model(image)

    probabilities = torch.softmax(outputs, dim=1)

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()


print("Actual class:    ", classes[label])
print("Predicted class: ", classes[predicted_class])
print(
    "Confidence:      ",
    f"{probabilities[0][predicted_class].item() * 100:.2f}%"
)
