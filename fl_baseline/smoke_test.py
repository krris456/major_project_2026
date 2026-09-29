"""
smoke_test.py — NOT part of your submitted project.

This exists only to prove the FL pipeline (model, non-IID loader, client,
server, FedAvg aggregation) actually runs end-to-end, using synthetic data
so it works without internet access. Run this locally too, any time you
change task.py/client_app.py/server_app.py, before doing a full `flwr run`.
"""

import os

os.environ["SYNTHETIC"] = "1"

from flwr.simulation import run_simulation

from fl_baseline.client_app import app as client_app
from fl_baseline.server_app import app as server_app

if __name__ == "__main__":
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=4,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )
