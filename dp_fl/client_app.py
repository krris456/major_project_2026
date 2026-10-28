
import torch

from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from fl_baseline.task import (
    Net,
    load_data,
    get_weights,
    set_weights
)

from dp_fl.training import train_private


# SMOKE TEST:
# Set to 5 for initial debugging.
# Set to None for full DP training.
MAX_STEPS_PER_ROUND = None


class DPFlowerClient(NumPyClient):

    def __init__(
        self,
        net,
        trainloader,
        local_epochs,
        device,
        partition_id
    ):
        self.net = net
        self.trainloader = trainloader
        self.local_epochs = local_epochs
        self.device = device
        self.partition_id = partition_id

    def fit(self, parameters, config):

        # Receive global CNN weights
        set_weights(self.net, parameters)

        # Train with DP-SGD
        privacy_metrics = train_private(
            self.net,
            self.trainloader,
            self.local_epochs,
            self.device,
            max_steps=MAX_STEPS_PER_ROUND
        )

        # Return DP-trained weights and public
        # accounting metadata to the server
        return (
            get_weights(self.net),
            len(self.trainloader.dataset),
            {
                "partition_id": int(self.partition_id),
                **privacy_metrics
            }
        )

    def evaluate(self, parameters, config):
        raise NotImplementedError(
            "Evaluation is performed on the server"
        )


def client_fn(context: Context):

    torch.set_num_threads(1)

    partition_id = int(
        context.node_config["partition-id"]
    )

    num_partitions = int(
        context.node_config["num-partitions"]
    )

    alpha = context.run_config.get(
        "dirichlet-alpha", 0.5
    )

    net = Net()

    trainloader, _ = load_data(
        partition_id,
        num_partitions,
        alpha=alpha,
        batch_size=128
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    client = DPFlowerClient(
        net=net,
        trainloader=trainloader,
        local_epochs=1,
        device=device,
        partition_id=partition_id
    )

    return client.to_client()


app = ClientApp(client_fn=client_fn)
