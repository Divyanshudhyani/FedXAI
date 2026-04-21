import subprocess
import time
import os
import sys
import socket
import psutil

# ── Config ────────────────────────────────────────────────────────────────────

subjects = [
    "S2",  "S3",  "S4",  "S5",  "S6",
    "S7",  "S8",  "S9",  "S10", "S11",
    "S13", "S14", "S15", "S16", "S17"
]

results      = {}
MAX_CLIENTS  = 2
SERVER_PORT  = 8080
LOG_DIR      = "logs"
BATCH_WAIT   = 300   # seconds to wait for each batch of clients to finish
SERVER_WAIT  = 1200  # total server timeout (seconds) — raise if needed

os.makedirs(LOG_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def wait_for_server(host="127.0.0.1", port=SERVER_PORT, timeout=60):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection((host, port), timeout=2):
                print("[OK] Server is ready")
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError("[ERROR] Server did not start in time")


def wait_for_port_free(port=SERVER_PORT, timeout=30):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                print(f"[WAIT] Port {port} still in use, waiting...")
                time.sleep(2)
        except OSError:
            print(f"[OK] Port {port} is free")
            return
    print(f"[WARN] Port {port} still busy after {timeout}s — continuing anyway")


def kill_process_tree(proc, name="process"):
    """Kill a process AND all its children (prevents zombie Flower workers)."""
    if proc is None:
        return
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        for child in children:
            child.terminate()
        proc.terminate()
        gone, alive = psutil.wait_procs(children + [parent], timeout=10)
        for p in alive:
            p.kill()
    except psutil.NoSuchProcess:
        pass
    except Exception as e:
        print(f"[WARN] Could not stop {name}: {e}")


def run_clients_in_batches(train_subjects):
    """
    Launch all clients with a small delay between them to prevent 
    CPU/GPU spikes, but DO NOT wait for them to finish.
    """
    all_procs = []
    for s in train_subjects:
        print(f"[INFO] Launching client for Subject: {s}")
        p = subprocess.Popen(
            [sys.executable, "client.py", s],
            stdout=None,  # This lets you see the logs in the console
            stderr=None,
            text=True
        )
        all_procs.append(p)
        
        # Small stagger (2 seconds) so they don't all hit the RAM at once
        time.sleep(2) 
    
    return all_procs


def log_ram():
    mem = psutil.virtual_memory()
    print(f"[RAM] Used: {mem.used/1e9:.1f} GB / {mem.total/1e9:.1f} GB ({mem.percent}%)")


def already_done(subject):
    """Skip subjects that completed successfully in a previous run."""
    log_path   = os.path.join(LOG_DIR, f"log_{subject}.txt")
    model_path = f"best_model_{subject}.pth"

    if not os.path.exists(log_path):
        return None
    if not os.path.exists(model_path):
        return None

    # Check log isn't empty or a failed run
    with open(log_path, encoding="utf-8") as f:
        content = f.read().strip()

    if not content or content == "FAILED":
        print(f"[INFO] {subject} has incomplete log — rerunning")
        os.remove(log_path)   # delete bad log so it reruns cleanly
        return None

    print(f"[SKIP] {subject} already completed — loading saved result")
    return content


# ── Main LOSO loop ────────────────────────────────────────────────────────────

for test_subject in subjects:

    server = None

    saved = already_done(test_subject)
    if saved is not None:
        results[test_subject] = saved
        continue

    try:
        print("\n====================================")
        print(f"[LOSO] Testing Subject: {test_subject}")
        print("====================================")
        log_ram()

        train_subjects = [s for s in subjects if s != test_subject]

        # ── Start server ──────────────────────────────────────────────────────
        server = subprocess.Popen(
            [sys.executable, "server.py", test_subject],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        try:
            wait_for_server()
        except RuntimeError as e:
            try:
                out, err = server.communicate(timeout=5)
                print("STDOUT:\n", out)
                print("STDERR:\n", err)
            except subprocess.TimeoutExpired:
                pass
            raise e

        # ── Launch clients (batched, sequential) ──────────────────────────────
        run_clients_in_batches(train_subjects)

        # ── Wait for server to finish all rounds ──────────────────────────────
        try:
            server.wait(timeout=SERVER_WAIT)
        except subprocess.TimeoutExpired:
            print(f"[WARN] Server timed out after {SERVER_WAIT}s — killing...")
            server.kill()
            server.wait()

        if server.returncode not in (0, None):
            try:
                out, err = server.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                out, err = "", ""
            print(f"[WARN] Server exited with code {server.returncode}")
            print("STDERR:\n", err)

    except Exception as e:
        print(f"[ERROR] Subject {test_subject} failed: {e}")

    finally:
        kill_process_tree(server, name="server")
        wait_for_port_free()
        log_ram()

    # ── Evaluate using the subject-specific model name ────────────────────────
    model_path = f"best_model_{test_subject}.pth"

    # Server should save directly as best_model_{subject}.pth —
    # if your server.py still saves as best_model.pth, rename it here first.
    if os.path.exists("best_model.pth") and not os.path.exists(model_path):
        os.rename("best_model.pth", model_path)
        print(f"[SAVE] Model renamed to {model_path}")

    if not os.path.exists(model_path):
        print(f"[WARN] {model_path} not found — skipping evaluation for {test_subject}")
        results[test_subject] = "FAILED (no model)"
        continue

    try:
        result = subprocess.check_output(
            [sys.executable, "evaluate.py", model_path, test_subject],
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace"
        )
        print(result)
        results[test_subject] = result

    except subprocess.CalledProcessError as e:
        msg = e.output or "(no output)"
        print(f"[ERROR] Evaluation failed for {test_subject}\n{msg}")
        results[test_subject] = "FAILED"
        continue

    # ── Save log ──────────────────────────────────────────────────────────────
    log_path = os.path.join(LOG_DIR, f"log_{test_subject}.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(results[test_subject])
    print(f"[SAVE] Log saved to {log_path}")


# ── Final summary ─────────────────────────────────────────────────────────────

print("\n==============================")
print("FINAL LOSO RESULTS")
print("==============================\n")

for s, r in results.items():
    print(f"--- {s} ---")
    print(r)

summary_path = os.path.join(LOG_DIR, "summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    for s, r in results.items():
        f.write(f"--- {s} ---\n{r}\n\n")

print(f"\n[SAVE] Full summary saved to {summary_path}")