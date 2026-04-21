# final_server.py
import sys
import io
import os
import argparse
 
sys.stdout = io.TextIOWrapper(
    sys.stdout.buffer, encoding='utf-8', errors='replace'
)
sys.stderr = io.TextIOWrapper(
    sys.stderr.buffer, encoding='utf-8', errors='replace'
)
 
import flwr as fl
import torch
from src.models2 import FedBioXAI
 
NUM_ROUNDS = 15
 
 
def weighted_average(metrics):
    accuracies = [n * m["accuracy"] for n, m in metrics]
    total      = sum(n for n, _ in metrics)
    return {"accuracy": sum(accuracies) / total}
 
 
class FinalStrategy(fl.server.strategy.FedAvg):
 
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_acc          = 0.0
        self.latest_parameters = None
 
    def aggregate_fit(self, rnd, results, failures):
        if failures:
            print(f"[WARN] Round {rnd} | {len(failures)} client failure(s) — continuing")
        aggregated = super().aggregate_fit(rnd, results, failures)
        if aggregated:
            self.latest_parameters = aggregated[0]
        print(f"[SERVER] Round {rnd} fit complete ({len(results)} clients)")
        return aggregated
 
    def aggregate_evaluate(self, rnd, results, failures):
        aggregated = super().aggregate_evaluate(rnd, results, failures)
        if aggregated is None:
            return None
 
        loss, metrics = aggregated
        acc = metrics.get("accuracy", 0)
        print(f"[SERVER] Round {rnd} | avg_acc={acc:.4f}")
 
        if self.latest_parameters is not None:
            ndarrays   = fl.common.parameters_to_ndarrays(
                self.latest_parameters
            )
            model      = FedBioXAI()
            state_dict = {
                k: torch.tensor(v, dtype=torch.float32)
                for k, v in zip(model.state_dict().keys(), ndarrays)
            }
            model.load_state_dict(state_dict)
            torch.save(model.state_dict(), "best_model.pth")
 
            if acc > self.best_acc:
                self.best_acc = acc
                print(f"[BEST] Round {rnd} | acc={acc:.4f} | Saved")
 
        return loss, metrics
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to .pth checkpoint to resume training from"
    )
    parser.add_argument(
        "--min-clients", type=int, default=4,
        help="Minimum clients required per round"
    )
    args = parser.parse_args()
 
    print(f"[INFO] Final server | {NUM_ROUNDS} rounds | min_clients={args.min_clients}")
 
    m     = FedBioXAI()
    total = sum(p.numel() for p in m.parameters())
    print(f"[INFO] Model parameters: {total:,}")
    import torch.nn as nn
 
    if not any(isinstance(mod, nn.LSTM) for mod in m.modules()):
        print("[ERROR] LSTM missing in model!")
        sys.exit(1)
    print("[OK] Model verified — LSTM detected")
 
    # ── Load checkpoint as initial parameters ────────────────────────────────
    initial_parameters = None
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            print(f"[INFO] Resuming from checkpoint: {args.checkpoint}")
            state_dict = torch.load(
                args.checkpoint, map_location="cpu", weights_only=True
            )
            ndarrays = [v.numpy() for v in state_dict.values()]
            initial_parameters = fl.common.ndarrays_to_parameters(ndarrays)
            print("[INFO] Checkpoint loaded — all clients will start from these weights")
        else:
            print(f"[WARN] Checkpoint not found: {args.checkpoint} — starting fresh")
    else:
        print("[INFO] No checkpoint provided — starting from random weights")
 
    strategy = FinalStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.min_clients,
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
        initial_parameters=initial_parameters,  # ← inject checkpoint here
    )
 
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )