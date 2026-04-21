import sys
import torch
import numpy as np
import os
from torch.utils.data import DataLoader
from src.models2 import FedBioXAI  # Updated to models2
from src.dataloader import FedBioDataset
from sklearn.metrics import accuracy_score, classification_report

device = torch.device("cpu") # CPU is fine for evaluation

def evaluate_model(model_path, subject):
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        return 0.0

    try:
        dataset = FedBioDataset(subject_id=subject)
        loader  = DataLoader(dataset, batch_size=64, shuffle=False)

        model = FedBioXAI().to(device)
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint)
        model.eval()

        preds  = []
        labels = []

        with torch.no_grad():
            for batch in loader:
                # 1. Prepare signals
                # We assume all signals are present for final evaluation
                inputs = {
                    "ecg": batch["ecg"].to(device),
                    "eda": batch["eda"].to(device),
                    "emg": batch["emg"].to(device),
                    "context": batch.get("context", torch.zeros(batch["label"].shape[0], 12)).to(device)
                }
                
                # 2. Build the Mask (All 1s because we use all sensors for testing)
                B = batch["label"].shape[0]
                inputs["mask"] = torch.ones(B, 3, device=device)

                y = batch["label"].to(device)

                # 3. Predict
                outputs = model(inputs)["fusion"]
                p = torch.argmax(outputs, dim=1)

                preds.extend(p.cpu().numpy())
                labels.extend(y.cpu().numpy())

        acc = accuracy_score(labels, preds)
        
        print(f"\n[RESULT] Final Evaluation for Subject {subject}")
        print(f"Accuracy: {acc:.4f}")
        print("Classification Report:")
        print(classification_report(labels, preds, target_names=["Neutral", "Stress", "Amusement"]))
        
        return acc

    except Exception as e:
        print(f"[ERROR] evaluate_model crashed: {e}")
        import traceback
        traceback.print_exc()
        return 0.0

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <model_path> <subject_id>")
    else:
        evaluate_model(sys.argv[1], sys.argv[2])