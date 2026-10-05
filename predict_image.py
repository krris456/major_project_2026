import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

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
# Image path
# -------------------------

image_path = input("enter image path :")


# -------------------------
# Transform
# -------------------------

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])


# -------------------------
# Load image
# -------------------------

image = Image.open(image_path).convert("RGB")

image = transform(image)

# Add batch dimension
image = image.unsqueeze(0).to(DEVICE)


# -------------------------
# Load model
# -------------------------

model = SimpleCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        "model.pth",
        map_location=DEVICE
    )
)

model.eval()


# -------------------------
# Prediction
# -------------------------

with torch.no_grad():

    outputs = model(image)

    probabilities = F.softmax(
        outputs,
        dim=1
    )

    confidence, predicted = torch.max(
        probabilities,
        1
    )


# -------------------------
# Result
# -------------------------

predicted_class = classes[predicted.item()]

confidence = confidence.item() * 100

print("\n-------------------------")
print("Prediction:", predicted_class)
print(f"Confidence: {confidence:.2f}%")
print("-------------------------")
