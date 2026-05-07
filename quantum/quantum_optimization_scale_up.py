"""
Quantum Optimization Scale-Up Study
====================================

Test whether the 13% off-block-diagonal QGT mass and the
optimization-equivalence finding from the 6-qubit v3 study
hold at larger scale.

We run at N_QUBITS in {6, 8, 10}. Full QGT becomes prohibitive
beyond 6 qubits (cost grows with both Hilbert space size and
parameter count squared), so we:
  - 6 qubits: confirm v3 result (full + block + diag)
  - 8 qubits: block + diag only (skip full QGT)
  - 10 qubits: block + diag only (skip full QGT)

This addresses the "toy scale" reviewer concern by showing the
asymmetry holds at multiple scales.
"""

import argparse
import json
import os
import time

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


VOCAB_SIZE = 4
N_TRAIN = 64
N_TEST = 32
BATCH_SIZE = 16
SEED = 42
DEFAULT_STEPS = 60
LOG_EVERY = 5
EVAL_EVERY = 10

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def make_circuit(n_qubits, n_macro_layers):
    """Build the sub-layered ansatz for given size."""

    dev = qml.device("default.qubit", wires=n_qubits + 1)

    def encode_token(token, base_wire):
        bit0 = token & 1
        bit1 = (token >> 1) & 1
        qml.RY(bit0 * np.pi, wires=base_wire)
        qml.RY(bit1 * np.pi, wires=base_wire + 1)

    def encode_context(context):
        encode_token(int(context[0]), 0)
        encode_token(int(context[1]), 2)

    def macro_layer(params_macro):
        for i in range(n_qubits):
            qml.RX(params_macro[i, 0], wires=i)
        for i in range(n_qubits):
            qml.RY(params_macro[i, 1], wires=i)
        for i in range(n_qubits):
            qml.RZ(params_macro[i, 2], wires=i)
        for i in range(n_qubits):
            qml.CNOT(wires=[i, (i + 1) % n_qubits])

    def ansatz(params, context):
        encode_context(context)
        for m in range(n_macro_layers):
            macro_layer(params[m])

    @qml.qnode(dev, interface="autograd")
    def probs_circuit(params, context):
        ansatz(params, context)
        return qml.probs(wires=[n_qubits - 2, n_qubits - 1])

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

    def compute_qgt(params, contexts, mode="block-diag"):
        approx_map = {"full": None, "block-diag": "block-diag", "diag": "diag"}
        approx = approx_map[mode]
        mt_sum = None
        for ctx in contexts:
            @qml.qnode(dev, interface="autograd")
            def scalar_circuit(p):
                ansatz(p, ctx)
                return qml.expval(qml.PauliZ(n_qubits - 1))
            try:
                mt = qml.metric_tensor(scalar_circuit, approx=approx)(params)
                mt_sum = mt if mt_sum is None else mt_sum + mt
            except Exception as e:
                print(f"      QGT mode={mode} failed: {e}", flush=True)
                return None
        return mt_sum / len(contexts) if mt_sum is not None else None

    return ansatz, probs_circuit, batch_nll, accuracy, compute_qgt


def gen_cyclic(n, rng=None):
    if rng is None:
        rng = np.random.RandomState(SEED)
    contexts = rng.randint(0, VOCAB_SIZE, size=(n, 2))
    targets = (contexts[:, 0] + 2 * contexts[:, 1] + 1) % VOCAB_SIZE
    return contexts, targets


def init_params(n_macro_layers, n_qubits):
    return pnp.array(
        np.random.uniform(-0.1, 0.1, size=(n_macro_layers, n_qubits, 3)),
        requires_grad=True,
    )


def diagnostic(n_qubits, n_macro_layers, do_full=True):
    """Compute ||F||_F differences for full/block/diag."""
    print(f"\n=== Diagnostic at n_qubits={n_qubits}, n_macro_layers={n_macro_layers} "
          f"({n_macro_layers*n_qubits*3} params) ===", flush=True)
    ansatz, probs_circuit, batch_nll, accuracy, compute_qgt = \
        make_circuit(n_qubits, n_macro_layers)
    np.random.seed(42)
    params = init_params(n_macro_layers, n_qubits)
    X, _ = gen_cyclic(8)

    out = {"n_qubits": n_qubits, "n_macro_layers": n_macro_layers,
           "n_params": int(params.size)}

    t0 = time.time()
    qgt_block = compute_qgt(params, X[:4], mode="block-diag")
    out["t_block"] = time.time() - t0
    t0 = time.time()
    qgt_diag = compute_qgt(params, X[:4], mode="diag")
    out["t_diag"] = time.time() - t0

    if qgt_block is None or qgt_diag is None:
        print("  Failed to compute block/diag QGT", flush=True)
        return None

    d = params.size
    qgt_block_flat = pnp.array(qgt_block).reshape(d, d)
    qgt_diag_flat = pnp.array(qgt_diag).reshape(d, d)
    out["norm_block"] = float(pnp.linalg.norm(qgt_block_flat))
    out["norm_diag"] = float(pnp.linalg.norm(qgt_diag_flat))
    out["norm_block_minus_diag"] = float(pnp.linalg.norm(qgt_block_flat - qgt_diag_flat))

    if do_full:
        t0 = time.time()
        qgt_full = compute_qgt(params, X[:4], mode="full")
        out["t_full"] = time.time() - t0
        if qgt_full is not None:
            qgt_full_flat = pnp.array(qgt_full).reshape(d, d)
            out["norm_full"] = float(pnp.linalg.norm(qgt_full_flat))
            out["norm_full_minus_block"] = \
                float(pnp.linalg.norm(qgt_full_flat - qgt_block_flat))
        else:
            out["norm_full"] = None
            out["norm_full_minus_block"] = None

    # Print summary
    print(f"  n_params={out['n_params']}", flush=True)
    print(f"  ||F_block|| = {out['norm_block']:.4f}  (cost {out['t_block']:.1f}s)",
          flush=True)
    print(f"  ||F_diag||  = {out['norm_diag']:.4f}  (cost {out['t_diag']:.1f}s)",
          flush=True)
    print(f"  ||F_block - F_diag|| = {out['norm_block_minus_diag']:.4f} "
          f"({100*out['norm_block_minus_diag']/out['norm_block']:.1f}%)",
          flush=True)
    if do_full and out.get("norm_full"):
        print(f"  ||F_full||  = {out['norm_full']:.4f}  (cost {out['t_full']:.1f}s)",
              flush=True)
        print(f"  ||F_full - F_block|| = {out['norm_full_minus_block']:.4f} "
              f"({100*out['norm_full_minus_block']/out['norm_full']:.1f}%)",
              flush=True)
    return out


def train_optimizer(n_qubits, n_macro_layers, opt_name, X_train, y_train,
                     X_test, y_test, lr, n_steps, ansatz, batch_nll, accuracy,
                     compute_qgt):
    np.random.seed(SEED)
    pnp.random.seed(SEED)
    params = init_params(n_macro_layers, n_qubits)
    history = {"train_loss": [], "test_loss": [], "test_acc": [],
               "log_steps": [], "eval_steps": [], "time_per_step": []}
    BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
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
        elif opt_name in ("QNG-blockdiag", "QNG-diag"):
            mode = {"QNG-blockdiag": "block-diag", "QNG-diag": "diag"}[opt_name]
            mt = compute_qgt(params, bx, mode=mode)
            if mt is None:
                continue
            d = grad.size
            mt_flat = pnp.array(mt).reshape(d, d)
            grad_flat = pnp.array(grad).reshape(-1)
            mt_reg = mt_flat + 1e-3 * pnp.eye(d)
            try:
                delta = pnp.linalg.solve(mt_reg, grad_flat).reshape(grad.shape)
                params = params - lr * delta
            except Exception:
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
    history["final_test_loss"] = history["test_loss"][-1] if history["test_loss"] else None
    history["best_test_loss"] = min(history["test_loss"]) if history["test_loss"] else None
    history["wall_time"] = time.time() - t0
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-qubits", type=int, default=8)
    p.add_argument("--n-macro-layers", type=int, default=2)
    p.add_argument("--n-steps", type=int, default=60)
    p.add_argument("--diagnostic-only", action="store_true")
    p.add_argument("--include-full", action="store_true",
                   help="Include QNG-full (expensive at >6 qubits)")
    p.add_argument("--lrs", nargs="+", type=float,
                   default=[3e-2, 1e-1])
    args = p.parse_args()

    print(f"Quantum scale-up: n_qubits={args.n_qubits}, "
          f"n_macro_layers={args.n_macro_layers}, "
          f"n_params={args.n_qubits*args.n_macro_layers*3}, "
          f"steps={args.n_steps}", flush=True)

    diag_result = diagnostic(args.n_qubits, args.n_macro_layers,
                              do_full=args.include_full)
    if diag_result is None:
        print("Diagnostic failed; aborting", flush=True)
        return

    if args.diagnostic_only:
        out_path = os.path.join(
            OUTPUT_DIR,
            f"quantum_scaleup_diagnostic_n{args.n_qubits}.json"
        )
        with open(out_path, "w") as f:
            json.dump(diag_result, f, indent=2)
        print(f"Saved diagnostic: {out_path}", flush=True)
        return

    # Generate data
    rng = np.random.RandomState(SEED)
    X_train, y_train = gen_cyclic(N_TRAIN, rng)
    X_test, y_test = gen_cyclic(N_TEST, np.random.RandomState(SEED + 1))

    ansatz, probs_circuit, batch_nll, accuracy, compute_qgt = \
        make_circuit(args.n_qubits, args.n_macro_layers)

    optimizers = ["GD", "Adam", "QNG-blockdiag", "QNG-diag"]
    if args.include_full:
        optimizers.append("QNG-full")

    all_results = {"diagnostic": diag_result, "runs": {}}
    for opt in optimizers:
        for lr in args.lrs:
            label = f"{opt}_lr{lr:.0e}"
            print(f"\n--- Running {label} ---", flush=True)
            h = train_optimizer(args.n_qubits, args.n_macro_layers,
                                opt, X_train, y_train, X_test, y_test,
                                lr, args.n_steps, ansatz, batch_nll,
                                accuracy, compute_qgt)
            all_results["runs"][label] = h

    out_path = os.path.join(
        OUTPUT_DIR,
        f"quantum_scaleup_n{args.n_qubits}_results.json"
    )
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nSaved: {out_path}", flush=True)

    # Print summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY (n_qubits={args.n_qubits})")
    print(f"{'='*60}")
    for opt in optimizers:
        best = min((all_results["runs"][f"{opt}_lr{lr:.0e}"].get("best_test_loss",
                    float('inf')) for lr in args.lrs))
        print(f"  {opt:<14}  best_test_loss={best:.4f}")


if __name__ == "__main__":
    main()
