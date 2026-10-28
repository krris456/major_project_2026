
from flwr.simulation import run_simulation

from dp_fl.client_app import app as client_app
from dp_fl.server_app import app as server_app


if __name__ == "__main__":

    print("Starting DP-Federated Learning simulation")

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=5,
        backend_config={
            "client_resources": {
                "num_cpus": 1,
                "num_gpus": 0.0
            }
        }
    )
