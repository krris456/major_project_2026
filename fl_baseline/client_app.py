"""client_app.py — what EACH simulated client does every round:
load its own non-IID data slice, train locally, send weights back."""

import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from fl_baseline.task import Net, get_weights, load_data, set_weights, test, train


class FlowerClient(NumPyClient):
    def __init__(self, net, trainloader, testloader, local_epochs, device):
        self.net = net
        self.trainloader = trainloader
        self.testloader = testloader
        self.local_epochs = local_epochs
        self.device = device

    def fit(self, parameters, config):
        set_weights(self.net, parameters)
        train_loss = train(self.net, self.trainloader, self.local_epochs, self.device)
        return get_weights(self.net), len(self.trainloader.dataset), {"train_loss": train_loss}

    def evaluate(self, parameters, config):
        set_weights(self.net, parameters)
        loss, accuracy = test(self.net, self.testloader, self.device)
        return loss, len(self.testloader.dataset), {"accuracy": accuracy}


def client_fn(context: Context):
    torch.set_num_threads(1)
    
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    local_epochs = context.run_config.get("local-epochs", 1)
    alpha = context.run_config.get("dirichlet-alpha", 0.5)

    net = Net()
    trainloader, testloader = load_data(partition_id, num_partitions, alpha=alpha)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    client = FlowerClient(net, trainloader, testloader, local_epochs, device)
    return client.to_client()


app = ClientApp(client_fn=client_fn)
