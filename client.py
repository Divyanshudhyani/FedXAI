import sys
import torch
import torch.nn as nn
import flwr as fl
import numpy as np

from src.models2 import FedBioXAI
from src.dataloader import FedBioDataset
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

try:
    import torch_directml
    device = torch_directml.device()
    print("[INFO] Using DirectML GPU")
except:
    device = torch.device("cpu")
    print("[INFO] Using CPU")

NUM_EPOCHS = 3


def build_inputs(batch, train=True):
    """
    Build model inputs from a batch.
    Applies modality dropout during training (30% per signal).
    Guarantees at least one signal is always present.
    """
    inputs    = {}
    mask_list = []
    B         = batch["label"].shape[0]
    present   = []

    for key in ["ecg", "eda", "emg"]:
        if key in batch:
            if train and torch.rand(1).item() < 0.3:
                inputs[key] = None
                mask_list.append(0)
            else:
                inputs[key] = batch[key].to(device)
                mask_list.append(1)
                present.append(key)
        else:
            inputs[key] = None
            mask_list.append(0)

    # Safety — guarantee at least one signal
    if not present:
        inputs["ecg"] = batch["ecg"].to(device)
        mask_list[0]  = 1

    inputs["context"] = batch.get(
        "context", torch.zeros(B, 12)
    ).to(device)

    mask = torch.tensor(
        mask_list, dtype=torch.float32, device=device
    ).unsqueeze(0).repeat(B, 1)

    inputs["mask"] = mask
    return inputs


class BioClient(fl.client.NumPyClient):

    def __init__(self, subject_id):
        self.subject_id = subject_id

        dataset = FedBioDataset(subject_id)

        # drop_last=True prevents BatchNorm crash when the final
        # batch has only 1 sample (BatchNorm needs batch_size > 1)
        self.train_loader = DataLoader(
            dataset, batch_size=32, shuffle=True, drop_last=True
        )

        self.model     = FedBioXAI().to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=5e-5, weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=1, gamma=0.95
        )
        self.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(
                [0.62, 1.15, 3.0], dtype=torch.float32
            ).to(device)
        )

        print(f"[INFO] Client {subject_id} | "
              f"{len(dataset)} samples | "
              f"{len(self.train_loader)} batches")

    def get_parameters(self, config):
        return [
            val.cpu().numpy()
            for _, val in self.model.state_dict().items()
        ]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict  = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in params_dict
        }
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()

        total_loss    = 0.0
        total_samples = 0

        for epoch in range(NUM_EPOCHS):
            epoch_loss    = 0.0
            epoch_samples = 0

            for batch in self.train_loader:
                inputs = build_inputs(batch, train=True)
                labels = batch["label"].to(device)

                self.optimizer.zero_grad()
                outputs = self.model(inputs)

                loss = (
                    self.criterion(outputs["fusion"], labels) +
                    0.3 * self.criterion(outputs["ecg"],    labels) +
                    0.3 * self.criterion(outputs["eda"],    labels) +
                    0.3 * self.criterion(outputs["emg"],    labels)
                )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 1.0
                )
                self.optimizer.step()

                epoch_loss    += loss.item() * labels.size(0)
                epoch_samples += labels.size(0)

            print(f"[TRAIN] {self.subject_id} | "
                  f"Epoch {epoch+1}/{NUM_EPOCHS} | "
                  f"Loss {epoch_loss/epoch_samples:.4f}")

            total_loss    += epoch_loss
            total_samples += epoch_samples

        self.scheduler.step()
        avg_loss = total_loss / total_samples

        return (
            self.get_parameters({}),
            total_samples,
            {"loss": avg_loss}
        )

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()

        total_loss = 0.0
        preds      = []
        labels_all = []

        with torch.no_grad():
            for batch in self.train_loader:
                inputs = build_inputs(batch, train=False)
                labels = batch["label"].to(device)
                outputs = self.model(inputs)

                loss = self.criterion(outputs["fusion"], labels)
                total_loss += loss.item() * labels.size(0)

                p = torch.argmax(outputs["fusion"], dim=1)
                preds.extend(p.cpu().numpy())
                labels_all.extend(labels.cpu().numpy())

        acc      = accuracy_score(labels_all, preds)
        avg_loss = total_loss / len(labels_all)

        print(f"[EVAL] {self.subject_id} | "
              f"Loss {avg_loss:.4f} | Acc {acc:.4f}")

        return avg_loss, len(labels_all), {"accuracy": acc}


if __name__ == "__main__":
    sid = sys.argv[1] if len(sys.argv) > 1 else "S2"
    print(f"[INFO] Starting client: {sid}")

    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=BioClient(sid).to_client()
    )