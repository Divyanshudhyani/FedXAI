# evaluate_final.py

import sys
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src.models2 import FedBioXAI
from src.dataloader import FedBioDataset

device = torch.device("cpu")

ALL_SUBJECTS = [
    "S2",  "S3",  "S4",  "S5",  "S6",
    "S7",  "S8",  "S9",  "S10", "S11",
    "S13", "S14", "S15", "S16", "S17"
]


def build_inputs(batch, device):
    """Build inputs with all signals — no dropout for evaluation."""
    B      = batch["label"].shape[0]
    inputs = {
        "ecg": batch["ecg"].to(device),
        "eda": batch["eda"].to(device),
        "emg": batch["emg"].to(device),
        "context": batch.get(
            "context",
            torch.zeros(B, 12)
        ).to(device),
    }
    return inputs


def evaluate_on_subject(model, subject):
    """Evaluate a model on one subject. Returns accuracy + predictions."""
    dataset = FedBioDataset(subject_id=subject)
    loader  = DataLoader(dataset, batch_size=64, shuffle=False)

    preds      = []
    labels_all = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs = build_inputs(batch, device)
            y      = batch["label"].to(device)

            outputs = model(inputs)["fusion"]
            p       = torch.argmax(outputs, dim=1)

            preds.extend(p.cpu().numpy())
            labels_all.extend(y.cpu().numpy())

    acc = accuracy_score(labels_all, preds)
    return acc, labels_all, preds


def load_model(model_path):
    """Load model from file."""
    if not os.path.exists(model_path):
        print(f"[ERROR] File not found: {model_path}")
        sys.exit(1)

    size_mb = os.path.getsize(model_path) / 1e6
    print(f"[INFO] Loading: {model_path} ({size_mb:.1f} MB)")

    if size_mb < 1.0:
        print(f"[WARN] File is very small ({size_mb:.1f} MB) "
              f"— model may be corrupt or untrained")

    model      = FedBioXAI().to(device)
    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
    model.load_state_dict(state_dict)
    print(f"[INFO] Model loaded successfully")

    total = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Parameters: {total:,}")
    return model


def run_evaluation(model_path, subjects=None):
    """
    Evaluate model on given subjects.
    If subjects=None, evaluates on all 15.
    """
    if subjects is None:
        subjects = ALL_SUBJECTS

    model = load_model(model_path)

    print(f"\n{'='*50}")
    print(f"  Evaluating: {model_path}")
    print(f"  Subjects:   {len(subjects)}")
    print(f"{'='*50}\n")

    all_preds  = []
    all_labels = []
    results    = {}

    for subject in subjects:
        try:
            acc, labels, preds = evaluate_on_subject(model, subject)
            results[subject]   = acc
            all_preds.extend(preds)
            all_labels.extend(labels)

            print(f"  {subject:4s} | acc={acc:.4f} ({acc*100:.1f}%)")

        except Exception as e:
            print(f"  {subject:4s} | ERROR: {e}")
            results[subject] = 0.0

    # Overall stats
    overall_acc = accuracy_score(all_labels, all_preds)
    mean_acc    = np.mean(list(results.values()))
    std_acc     = np.std(list(results.values()))

    print(f"\n{'='*50}")
    print(f"  SUMMARY")
    print(f"{'='*50}")
    print(f"  Overall accuracy : {overall_acc*100:.2f}%")
    print(f"  Mean per-subject : {mean_acc*100:.2f}%")
    print(f"  Std  per-subject : {std_acc*100:.2f}%")
    print(f"  Best subject     : "
          f"{max(results, key=results.get)} "
          f"({max(results.values())*100:.1f}%)")
    print(f"  Worst subject    : "
          f"{min(results, key=results.get)} "
          f"({min(results.values())*100:.1f}%)")

    print(f"\n{'='*50}")
    print(f"  CLASSIFICATION REPORT (all subjects combined)")
    print(f"{'='*50}")
    print(classification_report(
        all_labels,
        all_preds,
        target_names=["Neutral", "Stress", "Amusement"]
    ))

    print(f"{'='*50}")
    print(f"  CONFUSION MATRIX")
    print(f"{'='*50}")
    cm = confusion_matrix(all_labels, all_preds)
    print(f"                Predicted")
    print(f"                Neutral  Stress  Amusement")
    labels_names = ["Neutral  ", "Stress   ", "Amusement"]
    for i, row in enumerate(cm):
        print(f"  Actual {labels_names[i]}  "
              f"{row[0]:6d}  {row[1]:6d}  {row[2]:6d}")

    # Save results to file
    save_path = model_path.replace(".pth", "_evaluation.txt")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {model_path}\n\n")
        f.write("Per-subject results:\n")
        for s, a in results.items():
            f.write(f"  {s}: {a*100:.2f}%\n")
        f.write(f"\nOverall accuracy: {overall_acc*100:.2f}%\n")
        f.write(f"Mean per-subject: {mean_acc*100:.2f}%\n")
        f.write(f"Std  per-subject: {std_acc*100:.2f}%\n")
        f.write(f"\nClassification Report:\n")
        f.write(classification_report(
            all_labels,
            all_preds,
            target_names=["Neutral", "Stress", "Amusement"]
        ))

    print(f"\n[SAVE] Results saved to: {save_path}")
    return results, overall_acc


if __name__ == "__main__":

    # Default to final_model.pth or pass path as argument
    model_path = sys.argv[1] if len(sys.argv) > 1 else "final_model.pth"

    # Optionally evaluate on specific subjects only
    # e.g. python evaluate_final.py final_model.pth S2 S3 S4
    if len(sys.argv) > 2:
        subjects = sys.argv[2:]
    else:
        subjects = None

    run_evaluation(model_path, subjects)