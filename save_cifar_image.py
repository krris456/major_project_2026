from torchvision import datasets
from PIL import Image

# Load CIFAR-10 test dataset
dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=False
)

# CIFAR-10 classes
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

# Find a cat
for i in range(len(dataset)):
    image, label = dataset[i]

    if classes[label] == "dog":
        image.save("cifar_dog.png")
        print("Saved:", "cifar_cat.png")
        print("Class:", classes[label])
        print("Image size:", image.size)
        break
