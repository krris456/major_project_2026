
import torch
import torch.nn as nn

from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus.validators import ModuleValidator


NOISE_MULTIPLIER = 1.1
MAX_GRAD_NORM = 1.0


def train_private(
    net,
    trainloader,
    epochs,
    device,
    max_steps=None
):
    """
    Train a client CNN using DP-SGD.

    max_steps=5 for a quick smoke test.
    max_steps=None for the full experiment.
    """

    net.to(device)
    net.train()

    ModuleValidator.validate(net, strict=True)

    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=0.001
    )

    privacy_engine = PrivacyEngine(
        accountant="rdp"
    )

    private_model, private_optimizer, private_loader = (
        privacy_engine.make_private(
            module=net,
            optimizer=optimizer,
            data_loader=trainloader,
            noise_multiplier=NOISE_MULTIPLIER,
            max_grad_norm=MAX_GRAD_NORM,
            poisson_sampling=True
        )
    )

    criterion = nn.CrossEntropyLoss()
    losses = []

    for epoch in range(epochs):

        with BatchMemoryManager(
            data_loader=private_loader,
            max_physical_batch_size=32,
            optimizer=private_optimizer
        ) as memory_loader:

            for images, labels in memory_loader:

                images = images.to(device)
                labels = labels.to(device)

                private_optimizer.zero_grad()

                outputs = private_model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                private_optimizer.step()

                losses.append(loss.item())

                # Count completed logical DP steps,
                # not physical memory batches.
                if (
                    max_steps is not None
                    and len(privacy_engine.accountant) >= max_steps
                ):
                    break

        if (
            max_steps is not None
            and len(privacy_engine.accountant) >= max_steps
        ):
            break

    history = privacy_engine.accountant.history

    if len(history) != 1:
        raise RuntimeError(
            f"Unexpected accountant history: {history}"
        )

    noise, sample_rate, steps = history[0]

    print(
        f"DP training completed: "
        f"{steps} steps, sample rate={sample_rate:.6f}"
    )

    return {
        "noise_multiplier": float(noise),
        "sample_rate": float(sample_rate),
        "dp_steps": int(steps)
    }
