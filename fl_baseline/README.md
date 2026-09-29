# fl-baseline — Step 1 of your roadmap

Baseline (no privacy yet) federated learning system: Flower + PyTorch,
CIFAR-10 split non-IID across simulated clients using a Dirichlet
partitioner. This is the foundation everything else (MIA attack, DP-SGD,
epsilon sweep) gets built on top of.

## Project layout

```
fl_baseline/
├── fl_baseline/
│   ├── __init__.py
│   ├── task.py         # model, non-IID data loading, train/test loop
│   ├── client_app.py   # what each simulated client does per round
│   └── server_app.py   # FedAvg orchestration
├── pyproject.toml       # Flower app config (rounds, clients, alpha, etc.)
├── smoke_test.py         # offline sanity check with synthetic data
└── README.md
```

## Run it for real (needs internet — downloads CIFAR-10 on first run)

```bash
pip install -e .
flwr run . local-simulation --stream
```

Change settings without touching code, e.g. more rounds / more non-IID:

```bash
flwr run . local-simulation --stream --run-config "num-server-rounds=10 dirichlet-alpha=0.1"
```

Lower `dirichlet-alpha` = more non-IID (each client sees fewer classes).
Start at 0.5, then try 0.1 later to show the accuracy hit gets worse —
that's useful evidence for your non-IID discussion in Step 5.

## Offline smoke test (no internet, no real results — just checks the

pipeline doesn't crash)

```bash
python smoke_test.py
```

This was already run and verified end-to-end (5 rounds, 4 clients,
FedAvg aggregation, loss/accuracy logged) using synthetic random data —
loss lands right around ln(10) ≈ 2.303, which is exactly what you'd
expect since synthetic data is pure noise with no real signal to learn.
That's confirmation the plumbing is correct, not a bug.

## What NOT to touch yet

`train()` and `test()` in `task.py` are deliberately plain — no DP code
in there. That's intentional: Step 3 of the roadmap wraps `train()`'s
optimizer with Opacus's `PrivacyEngine` and nothing else in this file
needs to change. Get Step 1 (this) and Step 2 (MIA attack against this
undefended baseline) solid first.

## Next steps (from the roadmap)

1. ✅ Baseline FL system (this)
2. ⬜ Build the MIA attack against this baseline — prove the leak is real
   before adding any defense
3. ⬜ Add Opacus PrivacyEngine into `train()` in `task.py`
4. ⬜ Re-run the MIA attack across a few epsilon values, plot the
   accuracy-vs-epsilon and attack-accuracy-vs-epsilon tradeoff curves
5. ⬜ Handle non-IID + DP interaction, write up the precise threat model
6. ⬜ Stretch: real edge hardware / DLG demo / secure aggregation
