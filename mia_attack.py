
import sys
import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import roc_auc_score

from models.cnn import SimpleCNN


# ---------------------------------
# Configuration
# ---------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

rng = np.random.default_rng(143)

# Select model from command line
checkpoint = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "fl_model.pth"
)

if not Path(checkpoint).is_file():
    raise FileNotFoundError(
        f"Model file not found: {checkpoint}"
    )

print("\n================================")
print(" MEMBERSHIP INFERENCE ATTACK")
print("================================")
print("Attacking model:", checkpoint)
print("Device:", DEVICE)


# ---------------------------------
# Load trained model
# ---------------------------------

model = SimpleCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print("Model loaded successfully!")


# ---------------------------------
# CIFAR-10 preprocessing
# ---------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])


# ---------------------------------
# Load member and non-member data
# ---------------------------------

# Members: Training images
train_data = datasets.CIFAR10(
    root="./data",
    train=True,
    download=False,
    transform=transform
)

# Non-members: Test images
test_data = datasets.CIFAR10(
    root="./data",
    train=False,
    download=False,
    transform=transform
)

print("Training images:", len(train_data))
print("Test images:", len(test_data))


# ---------------------------------
# Calculate per-image prediction loss
# ---------------------------------

def calculate_losses(dataset, indices):

    subset = Subset(dataset, indices.tolist())

    loader = DataLoader(
        subset,
        batch_size=128,
        shuffle=False
    )

    all_losses = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            losses = F.cross_entropy(
                outputs,
                labels,
                reduction="none"
            )

            all_losses.extend(
                losses.cpu().numpy()
            )

    return np.array(all_losses)


# ---------------------------------
# Select member and non-member samples
# ---------------------------------

NUM_SAMPLES = 2000
CALIBRATION_SAMPLES = 500

member_indices = rng.permutation(
    len(train_data)
)[:NUM_SAMPLES]

nonmember_indices = rng.permutation(
    len(test_data)
)[:NUM_SAMPLES]

member_losses = calculate_losses(
    train_data,
    member_indices
)

nonmember_losses = calculate_losses(
    test_data,
    nonmember_indices
)


# ---------------------------------
# Calibrate attack threshold
# ---------------------------------

cal_member = member_losses[:CALIBRATION_SAMPLES]
cal_nonmember = nonmember_losses[:CALIBRATION_SAMPLES]

cal_losses = np.concatenate([
    cal_member,
    cal_nonmember
])

cal_labels = np.concatenate([
    np.ones(CALIBRATION_SAMPLES, dtype=int),
    np.zeros(CALIBRATION_SAMPLES, dtype=int)
])

# Lower loss suggests membership
thresholds = np.quantile(
    cal_losses,
    np.linspace(0, 1, 201)
)

best_threshold = max(
    thresholds,
    key=lambda t: np.mean(
        (cal_losses <= t) == cal_labels
    )
)


# ---------------------------------
# Evaluate attack on unseen examples
# ---------------------------------

eval_member = member_losses[CALIBRATION_SAMPLES:]
eval_nonmember = nonmember_losses[CALIBRATION_SAMPLES:]

true_positive_rate = np.mean(
    eval_member <= best_threshold
)

false_positive_rate = np.mean(
    eval_nonmember <= best_threshold
)

attack_accuracy = (
    true_positive_rate +
    (1 - false_positive_rate)
) / 2

attack_advantage = (
    true_positive_rate - false_positive_rate
)


# ---------------------------------
# Calculate ROC-AUC
# ---------------------------------

true_labels = np.concatenate([
    np.ones(len(eval_member)),
    np.zeros(len(eval_nonmember))
])

attack_scores = -np.concatenate([
    eval_member,
    eval_nonmember
])

auc = roc_auc_score(
    true_labels,
    attack_scores
)


# ---------------------------------
# Display results
# ---------------------------------

print("\n================================")
print("          MIA RESULTS")
print("================================")

print(f"Model: {checkpoint}")
print(f"Threshold: {best_threshold:.4f}")

print(
    f"Member average loss: "
    f"{eval_member.mean():.4f}"
)

print(
    f"Non-member average loss: "
    f"{eval_nonmember.mean():.4f}"
)

print(
    f"MIA Attack Accuracy: "
    f"{attack_accuracy * 100:.2f}%"
)

print(
    f"True Positive Rate: "
    f"{true_positive_rate * 100:.2f}%"
)

print(
    f"False Positive Rate: "
    f"{false_positive_rate * 100:.2f}%"
)

print(f"ROC-AUC: {auc:.4f}")

print(
    f"Attack Advantage: "
    f"{attack_advantage * 100:.2f}%"
)


print("Random Guessing Baseline: 50.00%")

# ---------------------------------
# Confusion Matrix
# ---------------------------------

# Actual members
tp = int(np.sum(eval_member <= best_threshold))
fn = int(np.sum(eval_member > best_threshold))

# Actual non-members
fp = int(np.sum(eval_nonmember <= best_threshold))
tn = int(np.sum(eval_nonmember > best_threshold))

print("\n================================")
print("         CONFUSION MATRIX")
print("================================")

print(
    f"{'Actual group':<20}"
    f"{'Predicted member':>20}"
    f"{'Predicted non-member':>25}"
)

print("-" * 65)

member_label = f"{len(eval_member):,} members"
nonmember_label = f"{len(eval_nonmember):,} non-members"

print(
    f"{member_label:<20}"
    f"{tp:>20,}"
    f"{fn:>25,}"
)

print(
    f"{nonmember_label:<20}"
    f"{fp:>20,}"
    f"{tn:>25,}"
)

print("-" * 65)

total_correct = tp + tn
total_images = len(eval_member) + len(eval_nonmember)

print(f"Correct predictions: {total_correct:,}/{total_images:,}")
print("================================")

