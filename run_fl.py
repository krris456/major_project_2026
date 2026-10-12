
import os

# Real CIFAR-10 experiment, not synthetic data
os.environ["SYNTHETIC"] = "0"

from flwr.simulation import run_simulation

from fl_baseline.client_app import app as client_app
from fl_baseline.server_app import app as server_app


if __name__ == "__main__":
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
