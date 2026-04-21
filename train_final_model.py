"""
train_final_model.py
Trains final FedBioXAI model on ALL subjects, one batch at a time.
Each batch starts from the previous batch's best checkpoint.
Skips already-completed batches automatically.
"""

import subprocess
import sys
import time
import socket
import os
import shutil
import threading
import psutil
import torch

from src.models2 import FedBioXAI

# ── Subject batches — edit REMAINING_BATCHES to skip completed ones ──────────
ALL_BATCHES = [
    ["S2",  "S3",  "S4",  "S5" ],   # Batch 1 — already done
    ["S6",  "S7",  "S8",  "S9" ],   # Batch 2
    ["S10", "S11", "S13", "S14"],   # Batch 3
    ["S15", "S16", "S17"       ],   # Batch 4 — only 3 subjects
]

# ── Set this to the batch index to START from (0-indexed) ────────────────────
# Batch 1 (S2-S5) is done → start from batch index 1
START_BATCH  = 2

# ── Checkpoint to resume from — your existing trained model ──────────────────
INITIAL_CHECKPOINT = "checkpoint_batch2.pth"

OUTPUT_MODEL = "final_model.pth"


def stream_server_output(proc, stop_event, run_finished_event):
    try:
        for line in proc.stdout:
            print(f"[SERVER] {line}", end="", flush=True)
            if "run finished" in line.lower():
                run_finished_event.set()
            if stop_event.is_set():
                break
    except Exception:
        pass


def wait_for_server(host="127.0.0.1", port=8080, timeout=90):
    print(f"[INFO] Waiting for server on {host}:{port} ...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection((host, port), timeout=2):
                print("[OK] Server ready")
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError("[ERROR] Server did not start in time")


def kill_process(proc, name="process"):
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    except Exception:
        pass


def run_batch(batch, checkpoint, min_clients):
    """
    Start a fresh server with the given checkpoint, launch all clients
    in the batch simultaneously, wait for 30 rounds to complete.
    Returns path to the saved best_model.pth on success, None on failure.
    """
    print(f"\n{'='*50}")
    print(f"  BATCH: {batch}")
    print(f"  Checkpoint in : {checkpoint}")
    print(f"  Min clients   : {min_clients}")
    print(f"{'='*50}\n")

    server       = None
    client_procs = []
    stop_reader      = threading.Event()
    run_finished_evt = threading.Event()
    reader_thread    = None

    try:
        # ── Build server command ──────────────────────────────────────────────
        server_cmd = [sys.executable, "final_server.py",
                      "--min-clients", str(min_clients)]
        if checkpoint and os.path.exists(checkpoint):
            server_cmd += ["--checkpoint", checkpoint]

        server = subprocess.Popen(
            server_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )

        # Drain stdout immediately to prevent pipe buffer deadlock
        reader_thread = threading.Thread(
            target=stream_server_output,
            args=(server, stop_reader, run_finished_evt),
            daemon=True
        )
        reader_thread.start()

        # Check server didn't crash immediately
        time.sleep(5)
        if server.poll() is not None:
            stop_reader.set()
            print("[ERROR] Server crashed on startup")
            return None

        wait_for_server()

        # ── Launch all clients in this batch simultaneously ───────────────────
        print(f"[INFO] Launching {len(batch)} clients simultaneously...")
        for s in batch:
            p = subprocess.Popen(
                [sys.executable, "client.py", s],
                encoding="utf-8",
                errors="replace"
            )
            client_procs.append(p)
            time.sleep(1)   # slight stagger to avoid RAM spike

        # Wait for all clients to finish
        for p in client_procs:
            p.wait()
        print(f"[INFO] All clients in batch done.")

        # Wait for server to finish final aggregation
        print("[INFO] Waiting for server to finish final aggregation...")
        run_finished_evt.wait(timeout=120)
        server.wait(timeout=60)

    except Exception as e:
        print(f"[ERROR] Batch failed: {e}")
        import traceback
        traceback.print_exc()
        return None

    finally:
        stop_reader.set()
        if reader_thread:
            reader_thread.join(timeout=5)
        for p in client_procs:
            kill_process(p, "client")
        kill_process(server, "server")
        time.sleep(3)  # let port 8080 fully release before next batch

    # ── Check output ──────────────────────────────────────────────────────────
    if os.path.exists("best_model.pth"):
        size_mb = os.path.getsize("best_model.pth") / 1e6
        if size_mb >= 1.0:
            print(f"[OK] Batch complete — best_model.pth is {size_mb:.1f} MB")
            return "best_model.pth"
        else:
            print(f"[ERROR] best_model.pth too small ({size_mb:.1f} MB) — batch may not have trained")
            return None
    else:
        print("[ERROR] best_model.pth not found after batch")
        return None


if __name__ == "__main__":

    # ── Verify model ──────────────────────────────────────────────────────────
    m     = FedBioXAI()
    total = sum(p.numel() for p in m.parameters())
    print(f"[CHECK] Model parameters: {total:,}")
    import torch.nn as nn

    if not any(isinstance(mod, nn.LSTM) for mod in m.modules()):
        print("[ERROR] LSTM missing — fix models2.py first")
        sys.exit(1)
    print("[CHECK] Model OK — LSTM detected")

    # ── Verify starting checkpoint exists ─────────────────────────────────────
    if not os.path.exists(INITIAL_CHECKPOINT):
        print(f"[ERROR] Starting checkpoint not found: {INITIAL_CHECKPOINT}")
        sys.exit(1)
    print(f"[INFO] Starting checkpoint: {INITIAL_CHECKPOINT} "
          f"({os.path.getsize(INITIAL_CHECKPOINT)/1e6:.1f} MB)")

    batches_to_run = ALL_BATCHES[START_BATCH:]
    print(f"\n[INFO] Skipping batches 0–{START_BATCH-1} (already done)")
    print(f"[INFO] Running {len(batches_to_run)} remaining batches\n")

    current_checkpoint = INITIAL_CHECKPOINT

    for i, batch in enumerate(batches_to_run):
        batch_num  = START_BATCH + i + 1
        min_clients = max(len(batch) - 1, 1)  # tolerate 1 failure

        print(f"\n[BATCH {batch_num}/{len(ALL_BATCHES)}] {batch}")

        result = run_batch(batch, current_checkpoint, min_clients)

        if result is None:
            print(f"[ERROR] Batch {batch_num} failed — stopping.")
            print(f"[TIP]   Set START_BATCH = {START_BATCH + i} and rerun to retry from here.")
            sys.exit(1)

        # Save batch checkpoint so we can resume if something goes wrong later
        batch_checkpoint = f"checkpoint_batch{batch_num}.pth"
        shutil.copy(result, batch_checkpoint)
        print(f"[INFO] Batch {batch_num} checkpoint saved: {batch_checkpoint}")

        # This batch's output becomes next batch's starting point
        current_checkpoint = result

    # ── Final save ────────────────────────────────────────────────────────────
    print("\n" + "="*50)
    shutil.copy(current_checkpoint, OUTPUT_MODEL)
    size_mb = os.path.getsize(OUTPUT_MODEL) / 1e6
    print(f"[DONE] Final model saved: {OUTPUT_MODEL} ({size_mb:.1f} MB)")

    model = FedBioXAI()
    model.load_state_dict(
        torch.load(OUTPUT_MODEL, map_location="cpu", weights_only=True)
    )
    params = sum(p.numel() for p in model.parameters())
    print(f"[DONE] Verified — {params:,} parameters loaded")
    print(f"[DONE] Trained on all subjects: {[s for b in ALL_BATCHES for s in b]}")
    print(f"[DONE] Ready for deployment")