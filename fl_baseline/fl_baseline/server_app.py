"""server_app.py — orchestrates the rounds: pick clients, send the global
model, collect updates, FedAvg-aggregate them, repeat. No DP here yet —
that's added client-side in Step 3, this file barely changes."""

from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from fl_baseline.task import Net, get_weights


def server_fn(context: Context):
    num_rounds = context.run_config.get("num-server-rounds", 5)
    fraction_fit = context.run_config.get("fraction-fit", 1.0)

    net = Net()
    initial_parameters = ndarrays_to_parameters(get_weights(net))

    strategy = FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=initial_parameters,
    )
    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)


app = ServerApp(server_fn=server_fn)
