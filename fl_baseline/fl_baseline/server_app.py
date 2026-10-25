
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from fl_baseline.task import Net, get_weights, set_weights, test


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

    testloader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False
    )

    model = Net()
    device = torch.device("cpu")

    def evaluate(server_round, parameters, config):
        set_weights(model, parameters)

        loss, accuracy = test(model, testloader, device)

        print(
            f"Global round {server_round}: "
            f"Test Accuracy = {accuracy * 100:.2f}%"
        )

        if server_round > 0:
            torch.save(
                model.state_dict(),
                "fl_smoketest.pth"
            )

        return float(loss), {"accuracy": float(accuracy)}

    return evaluate


def server_fn(context: Context):

    net = Net()

    initial_parameters = ndarrays_to_parameters(
        get_weights(net)
    )

    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=5,
        min_available_clients=5,
        initial_parameters=initial_parameters,
        evaluate_fn=get_evaluate_fn()
    )

    config = ServerConfig(num_rounds=1)

    return ServerAppComponents(
        strategy=strategy,
        config=config
    )


app = ServerApp(server_fn=server_fn)

