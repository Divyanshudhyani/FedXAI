import torch
import torch.nn as nn
import torch.nn.functional as F
print(">>> USING models.py <<<")
# ─────────────────────────────────────────────
# Improved CNN Encoder (DirectML Friendly)
# ─────────────────────────────────────────────
class BioEncoder(nn.Module):
    def __init__(self, out_features=32):
        super().__init__()
        
        # Using Dilated Convolutions to capture temporal patterns 
        # that an LSTM would normally handle.
        self.features = nn.Sequential(
            # Layer 1: Local patterns
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Layer 2: Broader patterns (Dilation = 2)
            nn.Conv1d(16, 32, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Layer 3: Global context (Dilation = 4)
            nn.Conv1d(32, 64, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        
        self.projection = nn.Linear(64, out_features)

    def forward(self, x):
        if x is None: return None
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        x = self.features(x)
        return self.projection(x)


# ─────────────────────────────────────────────
# Main Model (Optimized for DirectML)
# ─────────────────────────────────────────────
class FedBioXAI(nn.Module):
    def __init__(self, embedding_dim=32, context_dim=12, num_classes=3):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Encoders (LSTMs removed for DML compatibility)
        self.ecg_enc = BioEncoder(embedding_dim)
        self.eda_enc = BioEncoder(embedding_dim)
        self.emg_enc = BioEncoder(embedding_dim)

        # Individual modality heads (XAI)
        self.ecg_head = nn.Linear(embedding_dim, num_classes)
        self.eda_head = nn.Linear(embedding_dim, num_classes)
        self.emg_head = nn.Linear(embedding_dim, num_classes)

        # Attention fusion
        self.attention_net = nn.Sequential(
            nn.Linear(embedding_dim * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
            nn.Softmax(dim=1)
        )

        # Fusion classifier
        # Input size: (3 modalities) + (1 fused) + (context)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim * 4 + context_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def get_embedding(self, encoder, x, mask_bit, device):
        """Processes modality if mask allows, staying on the DML device."""
        batch_size = mask_bit.shape[0]
        if x is not None and mask_bit.any():
            # Run encoder
            emb = encoder(x)
            # Mask out specific indices where sensor might be missing in a mixed batch
            return emb * mask_bit.unsqueeze(-1)
        else:
            return torch.zeros(batch_size, self.embedding_dim, device=device)

    def forward(self, inputs):
        """
        inputs: {
            "ecg": tensor (B, Seq), "eda": tensor, "emg": tensor,
            "context": tensor (B, context_dim),
            "mask": tensor (B, 3)
        }
        """
        context = inputs["context"]
        mask = inputs["mask"].float() # (B, 3)
        device = context.device

        # 1. Direct Encoding (No LSTM = No DML crashes)
        e_ecg = self.get_embedding(self.ecg_enc, inputs.get("ecg"), mask[:, 0], device)
        e_eda = self.get_embedding(self.eda_enc, inputs.get("eda"), mask[:, 1], device)
        e_emg = self.get_embedding(self.emg_enc, inputs.get("emg"), mask[:, 2], device)

        # 2. XAI Predictions
        ecg_pred = self.ecg_head(e_ecg)
        eda_pred = self.eda_head(e_eda)
        emg_pred = self.emg_head(e_emg)

        # 3. Masked Attention
        combined_feats = torch.cat([e_ecg, e_eda, e_emg], dim=1)
        attn_weights = self.attention_net(combined_feats)
        
        # Zero out weights for missing modalities and re-normalize
        attn_weights = attn_weights * mask
        attn_weights = attn_weights / (attn_weights.sum(dim=1, keepdim=True) + 1e-8)

        # 4. Weighted Fusion
        stacked_modalities = torch.stack([e_ecg, e_eda, e_emg], dim=1) # (B, 3, D)
        fused = torch.sum(stacked_modalities * attn_weights.unsqueeze(-1), dim=1)

        # 5. Final Classification
        # Concat original embeddings + fused embedding + context
        final_input = torch.cat([e_ecg, e_eda, e_emg, fused, context], dim=1)
        fusion_out = self.classifier(final_input)

        return {
            "fusion": fusion_out,
            "ecg": ecg_pred,
            "eda": eda_pred,
            "emg": emg_pred,
            "attention": attn_weights
        }