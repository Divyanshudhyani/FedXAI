import torch
import torch.nn as nn
print(">>> USING models2.py <<<")

class BioEncoder(nn.Module):
    """
    1D-CNN + LSTM encoder for physiological signals.
    CNN extracts local patterns, LSTM captures temporal dependencies.

    Input:  (B, signal_length) or (B, 1, signal_length)
    Output: (B, out_features)
    """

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
            x = x.unsqueeze(1)          # (B, 1, L)

        x = self.cnn(x)                  # (B, 32, L/4)
        x = x.permute(0, 2, 1)          # (B, L/4, 32)
        _, (h_n, _) = self.lstm(x)      # h_n: (1, B, 128)
        x = h_n.squeeze(0)              # (B, 128)
        return self.fc(x)               # (B, out_features)


class AttentionFusion(nn.Module):
    """
    Learns which modality to trust per sample.
    Applies mask to handle missing modalities.
    """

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
        fused   = torch.sum(
            stacked * weights.unsqueeze(-1), dim=1
        )

        return fused, weights


class FedBioXAI(nn.Module):
    """
    Multi-modal physiological signal classifier for WESAD.

    Signals:  ECG, EDA, EMG
    Classes:  3 (neutral=0, stress=1, amusement=2)

    Architecture:
        Per-modality 1D-CNN + LSTM encoders
        Attention-based fusion with optional masking
        Individual modality heads for auxiliary loss
        Context vector integration
    """

    def __init__(
        self,
        embedding_dim=64,
        context_dim=12,
        num_classes=3,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim

        # Per-modality encoders
        self.ecg_enc = BioEncoder(embedding_dim)
        self.eda_enc = BioEncoder(embedding_dim)
        self.emg_enc = BioEncoder(embedding_dim)

        # Individual modality heads
        self.ecg_head = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
        self.eda_head = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
        self.emg_head = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )

        # Attention fusion
        self.fusion = AttentionFusion(embedding_dim, num_modalities=3)

        # Final classifier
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
        context    = inputs['context']
        batch_size = context.size(0)
        device     = context.device

        # Auto-detect which modalities are present
        ecg_present = 'ecg' in inputs and inputs['ecg'] is not None
        eda_present = 'eda' in inputs and inputs['eda'] is not None
        emg_present = 'emg' in inputs and inputs['emg'] is not None

        # Build mask automatically
        mask = torch.tensor(
            [[
                float(ecg_present),
                float(eda_present),
                float(emg_present)
            ]],
            device=device
        ).expand(batch_size, -1)

        # Safety check
        if not any([ecg_present, eda_present, emg_present]):
            raise ValueError(
                "At least one signal must be provided"
            )

        # Encode each modality
        e_ecg = self._encode(
            self.ecg_enc, inputs.get('ecg'), batch_size, device
        )
        e_eda = self._encode(
            self.eda_enc, inputs.get('eda'), batch_size, device
        )
        e_emg = self._encode(
            self.emg_enc, inputs.get('emg'), batch_size, device
        )

        # Individual predictionsss
        ecg_pred = self.ecg_head(e_ecg)
        eda_pred = self.eda_head(e_eda)
        emg_pred = self.emg_head(e_emg)

        # Attention fusion
        fused, attn_weights = self.fusion(
            [e_ecg, e_eda, e_emg], mask=mask
        )

        # Final classification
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


# ── Sanity check ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model  = FedBioXAI(embedding_dim=64, context_dim=12)
    B      = 4
    inputs = {
        'ecg':     torch.randn(B, 700),
        'eda':     torch.randn(B, 700),
        'emg':     torch.randn(B, 700),
        'context': torch.zeros(B, 12),
    }

    out = model(inputs)
    print(">>> USING UPDATED MODEL WITH LSTM <<<")
    print("=== Output shapes ===")
    for k, v in out.items():
        print(f"  {k:10s}: {v.shape}")

    total = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total:,}")
    print(f"Expected:         ~2,500,000")

    if any(isinstance(m, nn.LSTM) for m in model.modules()):
        print("Model is correct (LSTM present)")
    else:
        print("WRONG — LSTM missing")