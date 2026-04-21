import os

content = r'''import torch
import torch.nn as nn


class BioEncoder(nn.Module):
    def __init__(self, out_features=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(128, out_features),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        x = h_n.squeeze(0)
        return self.fc(x)


class AttentionFusion(nn.Module):
    def __init__(self, embedding_dim, num_modalities=3):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim * num_modalities, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_modalities),
            nn.Softmax(dim=1)
        )

    def forward(self, embeddings, mask=None):
        concat  = torch.cat(embeddings, dim=1)
        weights = self.attention(concat)
        if mask is not None:
            weights = weights * mask
            weights = weights / (
                weights.sum(dim=1, keepdim=True) + 1e-8
            )
        stacked = torch.stack(embeddings, dim=1)
        fused   = torch.sum(stacked * weights.unsqueeze(-1), dim=1)
        return fused, weights


class FedBioXAI(nn.Module):
    def __init__(self, embedding_dim=64, context_dim=12, num_classes=3):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.ecg_enc = BioEncoder(embedding_dim)
        self.eda_enc = BioEncoder(embedding_dim)
        self.emg_enc = BioEncoder(embedding_dim)

        self.ecg_head = nn.Sequential(
            nn.Linear(embedding_dim, 32), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(32, num_classes)
        )
        self.eda_head = nn.Sequential(
            nn.Linear(embedding_dim, 32), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(32, num_classes)
        )
        self.emg_head = nn.Sequential(
            nn.Linear(embedding_dim, 32), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(32, num_classes)
        )

        self.fusion = AttentionFusion(embedding_dim, num_modalities=3)

        fusion_input_dim = embedding_dim * 4 + context_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def _encode(self, encoder, x, batch_size, device):
        if x is None:
            return torch.zeros(
                batch_size, self.embedding_dim, device=device
            )
        return encoder(x)

    def forward(self, inputs):
        context    = inputs["context"]
        batch_size = context.size(0)
        device     = context.device

        ecg_present = "ecg" in inputs and inputs["ecg"] is not None
        eda_present = "eda" in inputs and inputs["eda"] is not None
        emg_present = "emg" in inputs and inputs["emg"] is not None

        if not any([ecg_present, eda_present, emg_present]):
            raise ValueError("At least one signal must be provided")

        mask = torch.tensor(
            [[
                float(ecg_present),
                float(eda_present),
                float(emg_present)
            ]],
            device=device
        ).expand(batch_size, -1)

        e_ecg = self._encode(
            self.ecg_enc, inputs.get("ecg"), batch_size, device
        )
        e_eda = self._encode(
            self.eda_enc, inputs.get("eda"), batch_size, device
        )
        e_emg = self._encode(
            self.emg_enc, inputs.get("emg"), batch_size, device
        )

        ecg_pred = self.ecg_head(e_ecg)
        eda_pred = self.eda_head(e_eda)
        emg_pred = self.emg_head(e_emg)

        fused, attn_weights = self.fusion(
            [e_ecg, e_eda, e_emg], mask=mask
        )

        combined    = torch.cat(
            [e_ecg, e_eda, e_emg, fused, context], dim=1
        )
        fusion_pred = self.classifier(combined)

        return {
            "fusion":    fusion_pred,
            "ecg":       ecg_pred,
            "eda":       eda_pred,
            "emg":       emg_pred,
            "attention": attn_weights
        }


if __name__ == "__main__":
    model  = FedBioXAI()
    inputs = {
        "ecg":     torch.randn(4, 700),
        "eda":     torch.randn(4, 700),
        "emg":     torch.randn(4, 700),
        "context": torch.zeros(4, 12),
    }
    out   = model(inputs)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total:,}")
    print(f"Fusion:     {out['fusion'].shape}")
    if total > 500_000:
        print("CORRECT")
    else:
        print("WRONG")
'''

path = os.path.join("src", "models2.py")
with open(path, "w", encoding="utf-8") as f:
    f.write(content)
print(f"Written: {path}")