import sys
import io

sys.stdout = io.TextIOWrapper(
    sys.stdout.buffer, encoding='utf-8', errors='replace'
)
sys.stderr = io.TextIOWrapper(
    sys.stderr.buffer, encoding='utf-8', errors='replace'
)

import flwr as fl
import torch
import numpy as np

from src.models2 import FedBioXAI


def weighted_average(metrics):
    accuracies = [n * m["accuracy"] for n, m in metrics]
    total      = sum(n for n, _ in metrics)
    return {"accuracy": sum(accuracies) / total}


class SaveModelStrategy(fl.server.strategy.FedAvg):

    def __init__(self, test_subject, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.test_subject      = test_subject
        self.best_acc          = 0.0
        self.latest_parameters = None

    def aggregate_fit(self, rnd, results, failures):
        if failures:
            print(f"[WARN] Round {rnd} | {len(failures)} failures")

        aggregated = super().aggregate_fit(rnd, results, failures)

        if aggregated is not None:
            self.latest_parameters = aggregated[0]

        print(f"[SERVER] Round {rnd} aggregation complete")
        return aggregated

    def aggregate_evaluate(self, rnd, results, failures):
        aggregated = super().aggregate_evaluate(rnd, results, failures)
        if aggregated is None:
            return None

        loss, metrics = aggregated
        acc = metrics.get("accuracy", 0)
        print(f"[SERVER] Round {rnd} | Accuracy: {acc:.4f}")

        if acc > self.best_acc and self.latest_parameters is not None:
            self.best_acc = acc

            ndarrays   = fl.common.parameters_to_ndarrays(
                self.latest_parameters
            )
            model      = FedBioXAI()
            state_dict = {
                k: torch.tensor(v, dtype=torch.float32)
                for k, v in zip(model.state_dict().keys(), ndarrays)
            }
            model.load_state_dict(state_dict)

            # Save subject-specific best
            subject_path = f"best_model_{self.test_subject}.pth"
            torch.save(model.state_dict(), subject_path)

            # Also save generic path for run_loso.py compatibility
            torch.save(model.state_dict(), "best_model.pth")

            print(f"[BEST] Round {rnd} | acc={acc:.4f} | "
                  f"Saved: {subject_path}")

        return loss, metrics


def main(test_subject):
    strategy = SaveModelStrategy(
        test_subject=test_subject,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=4,
        min_evaluate_clients=4,
        min_available_clients=4,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=20),
        strategy=strategy,
    )


if __name__ == "__main__":
    ts = sys.argv[1] if len(sys.argv) > 1 else "S2"
    print(f"[INFO] Server starting | test subject = {ts}")
    main(ts)