
import json
import torch

from opacus.accountants import RDPAccountant

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from flwr.common import Context, ndarrays_to_parameters
from flwr.server import (
    ServerApp,
    ServerAppComponents,
    ServerConfig
)
from flwr.server.strategy import FedAvg

from fl_baseline.task import (
    Net,
    get_weights,
    set_weights,
    test
)


# Change to False for the full experiment
SMOKE_TEST = False

NUM_ROUNDS = 1 if SMOKE_TEST else 10
DELTA = 1e-5

CHECKPOINT = (
    "dp_fl_smoketest.pth"
    if SMOKE_TEST
    else "dp_fl_model.pth"
)

PRIVACY_LOG = (
    "dp_privacy_smoketest.json"
    if SMOKE_TEST
    else "dp_privacy.json"
)


def get_evaluate_fn():

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=False,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False
    )

    model = Net()

    def evaluate(server_round, parameters, config):

        set_weights(model, parameters)

        loss, accuracy = test(
            model,
            loader,
            torch.device("cpu")
        )

        print(
            f"DP-FL Round {server_round}: "
            f"Test Accuracy = {accuracy * 100:.2f}%"
        )

        if server_round > 0:
            torch.save(
                model.state_dict(),
                CHECKPOINT
            )

        return float(loss), {
            "accuracy": float(accuracy)
        }

    return evaluate


def server_fn(context: Context):

    net = Net()

    initial_parameters = ndarrays_to_parameters(
        get_weights(net)
    )

    # Separate accountant per client
    accountants = {
        i: RDPAccountant()
        for i in range(5)
    }

    privacy_history = []

    def aggregate_dp_metrics(results):

        seen_clients = set()

        for num_examples, metrics in results:

            partition_id = int(
                metrics["partition_id"]
            )

            if partition_id in seen_clients:
                raise ValueError(
                    "Duplicate client accounting result"
                )

            seen_clients.add(partition_id)

            accountant = accountants[partition_id]

            noise = float(
                metrics["noise_multiplier"]
            )

            sample_rate = float(
                metrics["sample_rate"]
            )

            steps = int(
                metrics["dp_steps"]
            )

            # Compose all DP optimizer steps
            for _ in range(steps):
                accountant.step(
                    noise_multiplier=noise,
                    sample_rate=sample_rate
                )

        if len(seen_clients) != 5:
            raise RuntimeError(
                "Not all five clients reported privacy metrics"
            )

        epsilons = {
            str(i): float(
                accountants[i].get_epsilon(
                    delta=DELTA
                )
            )
            for i in range(5)
        }

        max_epsilon = max(
            epsilons.values()
        )

        round_number = len(privacy_history) + 1

        entry = {
            "round": round_number,
            "delta": DELTA,
            "client_epsilons": epsilons,
            "max_epsilon": max_epsilon
        }

        privacy_history.append(entry)

        with open(PRIVACY_LOG, "w") as f:
            json.dump(
                privacy_history,
                f,
                indent=2
            )

        print(
            f"DP Round {round_number}: "
            f"Maximum cumulative epsilon = "
            f"{max_epsilon:.4f}"
        )

        return {
            "max_epsilon": float(max_epsilon)
        }

    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=5,
        min_available_clients=5,
        accept_failures=False,
        initial_parameters=initial_parameters,
        evaluate_fn=get_evaluate_fn(),
        fit_metrics_aggregation_fn=aggregate_dp_metrics
    )

    config = ServerConfig(
        num_rounds=NUM_ROUNDS
    )

    return ServerAppComponents(
        strategy=strategy,
        config=config
    )


app = ServerApp(server_fn=server_fn)
