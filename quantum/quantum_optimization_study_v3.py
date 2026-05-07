"""
Quantum Optimization Study v3 - Properly Structured Ansatz
============================================================

Fix from v2:
- Restructure ansatz so each "layer" of variational gates contains only
  pairwise-commuting gates (e.g., all RX on different qubits).
- This ensures PennyLane's block-diag metric_tensor produces non-trivial
  within-block off-diagonals, so QNG-full ≠ QNG-blockdiag is testable.

Architecture:
  Macro-layer = (RX_all + RY_all + RZ_all + entanglement)
  PennyLane treats RX_all, RY_all, RZ_all as separate sub-layers
  (since RX_i and RY_i don't commute, they're in different blocks)
  → block-diag has 3 blocks per macro-layer, each NxN

Smaller scale to make full QGT tractable:
  N_QUBITS=6, N_MACRO_LAYERS=2 → 6*3*2 = 36 parameters, QGT is 36x36
"""

import pennylane as qml
from pennylane import numpy as pnp
import numpy as np
import json
import os
import time
import argparse

N_QUBITS = 6
N_MACRO_LAYERS = 2
ROTATIONS_PER_QUBIT = 3   # RX, RY, RZ as separate sub-layers
VOCAB_SIZE = 4
SEQ_LEN = 3
N_TRAIN = 64
N_TEST = 32
BATCH_SIZE = 16
SEED = 42

DEFAULT_STEPS = 100
LOG_EVERY = 5
EVAL_EVERY = 10

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════════════════════
# Datasets (same as v1)
# ═══════════════════════════════════════════════════════════════════════

def gen_cyclic(n, rng=None):
    if rng is None:
        rng = np.random.RandomState(SEED)
    contexts = rng.randint(0, VOCAB_SIZE, size=(n, 2))
    targets = (contexts[:, 0] + 2 * contexts[:, 1] + 1) % VOCAB_SIZE
    return contexts, targets


def gen_markov(n, seed=SEED):
    rng = np.random.RandomState(seed)
    T = np.zeros((VOCAB_SIZE, VOCAB_SIZE))
    for i in range(VOCAB_SIZE):
        T[i] = rng.dirichlet(np.ones(VOCAB_SIZE) * 0.3)
    contexts = rng.randint(0, VOCAB_SIZE, size=(n, 2))
    targets = np.array([rng.choice(VOCAB_SIZE, p=T[c[1]]) for c in contexts])
    return contexts, targets


# ═══════════════════════════════════════════════════════════════════════
# Quantum LM with sub-layered ansatz
# ═══════════════════════════════════════════════════════════════════════

# Need ancilla for full QGT (Hadamard test)
dev = qml.device("default.qubit", wires=N_QUBITS + 1)


def encode_token(token, base_wire):
    """Encode token into 2 qubits (vocab=4)."""
    bit0 = token & 1
    bit1 = (token >> 1) & 1
    qml.RY(bit0 * np.pi, wires=base_wire)
    qml.RY(bit1 * np.pi, wires=base_wire + 1)


def encode_context(context):
    encode_token(int(context[0]), 0)
    encode_token(int(context[1]), 2)


def macro_layer(params_macro):
    """One macro-layer: RX_all (sub-block 1) + RY_all (sub-block 2)
    + RZ_all (sub-block 3) + ring CNOT.

    params_macro shape: (N_QUBITS, 3) where columns are [RX, RY, RZ] params.
    """
    # Sub-layer 1: all RX (commute pairwise → one block)
    for i in range(N_QUBITS):
        qml.RX(params_macro[i, 0], wires=i)
    # Sub-layer 2: all RY (commute pairwise → another block)
    for i in range(N_QUBITS):
        qml.RY(params_macro[i, 1], wires=i)
    # Sub-layer 3: all RZ (commute pairwise → another block)
    for i in range(N_QUBITS):
        qml.RZ(params_macro[i, 2], wires=i)
    # Entanglement (no parameters)
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i, (i + 1) % N_QUBITS])


def ansatz(params, context):
    """params shape: (N_MACRO_LAYERS, N_QUBITS, 3)."""
    encode_context(context)
    for m in range(N_MACRO_LAYERS):
        macro_layer(params[m])


@qml.qnode(dev, interface="autograd")
def probs_circuit(params, context):
    ansatz(params, context)
    return qml.probs(wires=[N_QUBITS - 2, N_QUBITS - 1])


def nll_single(params, context, target):
    probs = probs_circuit(params, context)
    eps = 1e-7
    return -pnp.log(probs[int(target)] + eps)


def batch_nll(params, contexts, targets):
    total = 0.0
    for i in range(len(contexts)):
        total = total + nll_single(params, contexts[i], targets[i])
    return total / len(contexts)


def accuracy(params, contexts, targets):
    correct = 0
    for i in range(len(contexts)):
        probs = probs_circuit(params, contexts[i])
        pred = int(pnp.argmax(probs))
        if pred == int(targets[i]):
            correct += 1
    return correct / len(contexts)


def init_params():
    return pnp.array(
        np.random.uniform(-0.1, 0.1,
                          size=(N_MACRO_LAYERS, N_QUBITS, 3)),
        requires_grad=True,
    )


# ═══════════════════════════════════════════════════════════════════════
# QGT computation
# ═══════════════════════════════════════════════════════════════════════

def compute_qgt(params, contexts, mode="block-diag", verbose=False):
    if mode == "full":
        approx = None
    elif mode == "block-diag":
        approx = "block-diag"
    elif mode == "diag":
        approx = "diag"
    else:
        raise ValueError(mode)

    mt_sum = None
    for ctx in contexts:
        @qml.qnode(dev, interface="autograd")
        def scalar_circuit(p):
            ansatz(p, ctx)
            return qml.expval(qml.PauliZ(N_QUBITS - 1))
        try:
            mt = qml.metric_tensor(scalar_circuit, approx=approx)(params)
            if mt_sum is None:
                mt_sum = mt
            else:
                mt_sum = mt_sum + mt
        except Exception as e:
            if verbose:
                print(f"      QGT mode={mode} failed: {e}", flush=True)
            return None
    return mt_sum / len(contexts) if mt_sum is not None else None


# ═══════════════════════════════════════════════════════════════════════
# Training (same as v2)
# ═══════════════════════════════════════════════════════════════════════

BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8


def train_optimizer(opt_name, X_train, y_train, X_test, y_test, lr, n_steps):
    np.random.seed(SEED)
    pnp.random.seed(SEED)
    params = init_params()
    history = {
        "train_loss": [], "test_loss": [], "test_acc": [],
        "log_steps": [], "eval_steps": [], "time_per_step": [],
    }
    m = None
    v = None

    print(f"  --- {opt_name} (lr={lr:.0e}) ---", flush=True)
    t0 = time.time()
    diverged = False

    for step in range(1, n_steps + 1):
        idx = np.random.choice(len(X_train), BATCH_SIZE, replace=False)
        bx = [X_train[i] for i in idx]
        by = [y_train[i] for i in idx]
        def loss_fn(p):
            return batch_nll(p, bx, by)

        step_t0 = time.time()
        try:
            grad = qml.grad(loss_fn)(params)
        except Exception as e:
            print(f"    Grad failed: {e}", flush=True)
            break
        if not pnp.all(pnp.isfinite(grad)):
            diverged = True
            break

        if opt_name == "GD":
            params = params - lr * grad
        elif opt_name == "Adam":
            if m is None:
                m = (1 - BETA1) * grad
                v = (1 - BETA2) * grad ** 2
            else:
                m = BETA1 * m + (1 - BETA1) * grad
                v = BETA2 * v + (1 - BETA2) * grad ** 2
            m_hat = m / (1 - BETA1 ** step)
            v_hat = v / (1 - BETA2 ** step)
            params = params - lr * m_hat / (pnp.sqrt(v_hat) + EPS)
        elif opt_name in ("QNG-full", "QNG-blockdiag", "QNG-diag"):
            mode = {"QNG-full": "full", "QNG-blockdiag": "block-diag",
                    "QNG-diag": "diag"}[opt_name]
            mt = compute_qgt(params, bx, mode=mode)
            if mt is None:
                continue
            d = grad.size
            mt_flat = pnp.array(mt).reshape(d, d)
            grad_flat = pnp.array(grad).reshape(-1)
            damping = 1e-3
            mt_reg = mt_flat + damping * pnp.eye(d)
            try:
                delta_flat = pnp.linalg.solve(mt_reg, grad_flat)
                delta = delta_flat.reshape(grad.shape)
                params = params - lr * delta
            except Exception as e:
                continue

        step_time = time.time() - step_t0

        if step % LOG_EVERY == 0 or step == 1:
            tl = batch_nll(params, X_train[:32], y_train[:32])
            history["train_loss"].append(float(tl))
            history["log_steps"].append(step)
            history["time_per_step"].append(step_time)
        if step % EVAL_EVERY == 0 or step == 1:
            vl = batch_nll(params, X_test, y_test)
            va = accuracy(params, X_test, y_test)
            history["test_loss"].append(float(vl))
            history["test_acc"].append(va)
            history["eval_steps"].append(step)
            elapsed = time.time() - t0
            print(f"    step {step:>4}  train={float(tl):.4f}  "
                  f"test={float(vl):.4f}  acc={va:.2f}  t={elapsed:.0f}s",
                  flush=True)

    history["diverged"] = diverged
    return history


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def diagnostic_check():
    """Verify that block-diag != diag with the new ansatz."""
    print("=== Diagnostic: Verify block-diag != diag ===", flush=True)
    np.random.seed(42)
    params = init_params()
    X, y = gen_cyclic(8)

    qgt_full = compute_qgt(params, X[:4], mode="full", verbose=True)
    qgt_block = compute_qgt(params, X[:4], mode="block-diag", verbose=True)
    qgt_diag = compute_qgt(params, X[:4], mode="diag", verbose=True)

    if qgt_full is None or qgt_block is None or qgt_diag is None:
        print("  Could not compute one or more QGT modes", flush=True)
        return False

    d = params.size
    qgt_full_flat = pnp.array(qgt_full).reshape(d, d)
    qgt_block_flat = pnp.array(qgt_block).reshape(d, d)
    qgt_diag_flat = pnp.array(qgt_diag).reshape(d, d)

    full_norm = float(pnp.linalg.norm(qgt_full_flat))
    block_norm = float(pnp.linalg.norm(qgt_block_flat))
    diag_norm = float(pnp.linalg.norm(qgt_diag_flat))
    full_minus_block = float(pnp.linalg.norm(qgt_full_flat - qgt_block_flat))
    block_minus_diag = float(pnp.linalg.norm(qgt_block_flat - qgt_diag_flat))

    print(f"  ||QGT_full||  = {full_norm:.6f}", flush=True)
    print(f"  ||QGT_block|| = {block_norm:.6f}", flush=True)
    print(f"  ||QGT_diag||  = {diag_norm:.6f}", flush=True)
    print(f"  ||QGT_full - QGT_block|| = {full_minus_block:.6f}", flush=True)
    print(f"  ||QGT_block - QGT_diag|| = {block_minus_diag:.6f}", flush=True)

    if block_minus_diag < 1e-6:
        print("  WARNING: block-diag still equals diag", flush=True)
        return False
    print("  [OK] block-diag != diag (within-block off-diagonals are non-trivial)",
          flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--task", choices=["cyclic", "markov", "both"],
                        default="both")
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    n_params = N_MACRO_LAYERS * N_QUBITS * ROTATIONS_PER_QUBIT
    print(f"Quantum Optimization Study v3 (sub-layered ansatz)", flush=True)
    print(f"  {N_QUBITS} qubits, {N_MACRO_LAYERS} macro-layers "
          f"x 3 sub-layers (RX/RY/RZ), {n_params} params", flush=True)
    print(f"  Vocab: {VOCAB_SIZE}", flush=True)

    # Diagnostic first
    if not diagnostic_check():
        print("Diagnostic failed; aborting", flush=True)
        if args.diagnostic_only:
            return
        return

    if args.diagnostic_only:
        return

    if args.quick:
        configs = [
            ("GD",            [3e-2]),
            ("Adam",          [3e-2]),
            ("QNG-full",      [3e-2]),
            ("QNG-blockdiag", [3e-2]),
            ("QNG-diag",      [3e-2]),
        ]
    else:
        # Medium scale: 2 LRs per optimizer (chose based on smoke test results)
        configs = [
            ("GD",            [1e-1, 3e-1]),
            ("Adam",          [3e-2, 1e-1]),
            ("QNG-full",      [3e-2, 1e-1]),       # skip 3e-1 to save time
            ("QNG-blockdiag", [3e-2, 1e-1]),
            ("QNG-diag",      [3e-2, 1e-1]),
        ]

    tasks = {}
    if args.task in ("cyclic", "both"):
        tasks["cyclic"] = (gen_cyclic(N_TRAIN),
                          gen_cyclic(N_TEST, rng=np.random.RandomState(SEED+1)))
    if args.task in ("markov", "both"):
        tasks["markov"] = (gen_markov(N_TRAIN, SEED),
                          gen_markov(N_TEST, SEED+2))

    all_results = {}
    for task_name, ((X_train, y_train), (X_test, y_test)) in tasks.items():
        print(f"\n{'='*70}", flush=True)
        print(f"Task: {task_name}", flush=True)
        print(f"{'='*70}", flush=True)
        all_results[task_name] = {}
        for opt_name, lr_list in configs:
            all_results[task_name][opt_name] = {}
            for lr in lr_list:
                try:
                    hist = train_optimizer(opt_name, X_train, y_train,
                                            X_test, y_test, lr=lr,
                                            n_steps=args.n_steps)
                    all_results[task_name][opt_name][f"lr={lr:.0e}"] = {
                        "lr": lr, "history": hist,
                    }
                except Exception as e:
                    print(f"    FAILED: {e}", flush=True)

    out_path = os.path.join(OUTPUT_DIR, "quantum_optimization_study_v3_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 70, flush=True)
    for task_name, results in all_results.items():
        print(f"\nTask: {task_name}", flush=True)
        print(f"  {'Optimizer':<18} {'Best LR':>10} {'Best loss':>12} "
              f"{'Best acc':>10}", flush=True)
        for opt_name, runs in results.items():
            best_lr, best_loss, best_acc = None, float("inf"), 0.0
            for lr_key, run in runs.items():
                ls = run["history"]["test_loss"]
                accs = run["history"]["test_acc"]
                if ls and not run["history"].get("diverged"):
                    if min(ls) < best_loss:
                        best_loss = min(ls)
                        best_lr = run["lr"]
                if accs:
                    best_acc = max(best_acc, max(accs))
            if best_lr is not None:
                print(f"  {opt_name:<18} {best_lr:>10.0e} "
                      f"{best_loss:>12.4f} {best_acc:>10.2f}", flush=True)


if __name__ == "__main__":
    main()
