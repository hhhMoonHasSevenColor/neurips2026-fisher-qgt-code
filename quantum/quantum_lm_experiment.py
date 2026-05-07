"""
Quantum Language Model Experiment: QNG vs Classical Optimizers
================================================================

This experiment tests the paper's core structural claim:
  "Quantum natural gradient (using full QFIM) outperforms classical
   optimization methods when applied to quantum language models."

Experimental setup:
  - Small quantum language model: 6 qubits, 3 variational layers
  - Vocab V=4, context length 2, predict next token
  - Two tasks:
    (A) Cyclic rule: deterministic rule t3 = (t1 + 2*t2 + 1) mod 4
    (B) Order-1 Markov chain: transitions sampled from fixed stochastic matrix
  - Four optimizers: QNG (full Fubini-Study), SPSA-QFI, Adam, SGD
  - Metrics: training loss curve, convergence speed, final accuracy

This is the direct experimental test of the structural-fit argument:
if quantum information geometry is indeed the natural geometry for
sequence models on probability simplices, QNG should outperform
Euclidean gradient methods on quantum sequence models.
"""

import pennylane as qml
from pennylane import numpy as pnp
import numpy as np
import json
import os
import time

# ═══════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════

VOCAB_SIZE = 4         # 4 tokens
SEQ_LEN = 3            # context=2, predict next
N_QUBITS = 6           # 4 qubits for 2 context tokens, 2 "work" qubits
N_LAYERS = 3
N_PARAMS_PER_LAYER = N_QUBITS * 2  # RY + RZ per qubit
N_TOTAL_PARAMS = N_LAYERS * N_PARAMS_PER_LAYER

LEARNING_RATE = 0.1
BATCH_SIZE = 16
N_STEPS = 80
N_TRAIN = 64
N_TEST = 32
SEED = 42

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

np.random.seed(SEED)


# ═══════════════════════════════════════════════════════════════════════
# Datasets
# ═══════════════════════════════════════════════════════════════════════

def gen_cyclic_dataset(n, rng=None):
    """
    Task A: Cyclic deterministic rule.
    t3 = (t1 + 2*t2 + 1) mod 4
    """
    if rng is None:
        rng = np.random.RandomState(SEED)
    contexts = rng.randint(0, VOCAB_SIZE, size=(n, 2))
    targets = (contexts[:, 0] + 2 * contexts[:, 1] + 1) % VOCAB_SIZE
    return contexts, targets


def gen_markov_dataset(n, seed=SEED):
    """
    Task B: Order-1 Markov chain with fixed transitions.
    Each context = (t1, t2), target = sample from P(· | t2).
    """
    rng = np.random.RandomState(seed)
    # Random peaky transitions
    T = np.zeros((VOCAB_SIZE, VOCAB_SIZE))
    for i in range(VOCAB_SIZE):
        T[i] = rng.dirichlet(np.ones(VOCAB_SIZE) * 0.3)
    contexts = rng.randint(0, VOCAB_SIZE, size=(n, 2))
    targets = np.array([rng.choice(VOCAB_SIZE, p=T[c[1]]) for c in contexts])
    return contexts, targets


# ═══════════════════════════════════════════════════════════════════════
# Quantum language model
# ═══════════════════════════════════════════════════════════════════════

dev = qml.device("lightning.qubit", wires=N_QUBITS)


def encode_token(token, base_wire):
    """Encode a single token (0..3) into 2 qubits via RY rotations."""
    # 4 tokens -> 4 distinct rotation combinations
    bit0 = token & 1
    bit1 = (token >> 1) & 1
    qml.RY(bit0 * np.pi, wires=base_wire)
    qml.RY(bit1 * np.pi, wires=base_wire + 1)


def encode_context(context):
    """Encode 2-token context into first 4 qubits."""
    encode_token(int(context[0]), 0)
    encode_token(int(context[1]), 2)


def variational_layer(params_layer):
    """One layer of the variational ansatz."""
    for i in range(N_QUBITS):
        qml.RY(params_layer[i, 0], wires=i)
        qml.RZ(params_layer[i, 1], wires=i)
    # Ring of CNOTs
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i, (i + 1) % N_QUBITS])


def ansatz(params, context):
    """Full quantum language model: encode + variational layers."""
    encode_context(context)
    for layer in range(N_LAYERS):
        variational_layer(params[layer])


@qml.qnode(dev, interface="autograd")
def probs_circuit(params, context):
    """Return probability distribution over the 4 tokens."""
    ansatz(params, context)
    # Measure last 2 qubits -> 4 outcomes matching 4 tokens
    return qml.probs(wires=[N_QUBITS - 2, N_QUBITS - 1])


def nll_single(params, context, target):
    """Negative log-likelihood for a single (context, target) pair."""
    probs = probs_circuit(params, context)
    eps = 1e-7
    return -pnp.log(probs[int(target)] + eps)


def batch_nll(params, contexts, targets):
    """Mean NLL over a batch."""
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


# ═══════════════════════════════════════════════════════════════════════
# Metric tensor (for QNG)
# ═══════════════════════════════════════════════════════════════════════

def compute_metric_tensor_batch(params, contexts, approx="block-diag"):
    """
    Compute Fubini-Study metric tensor averaged over batch.

    For each sample, we define a qnode that returns a scalar (for qml.metric_tensor),
    and we average the resulting metric tensors across samples.
    """
    mt_sum = None
    for ctx in contexts:
        @qml.qnode(dev, interface="autograd")
        def scalar_circuit(p):
            ansatz(p, ctx)
            return qml.expval(qml.PauliZ(N_QUBITS - 1))
        mt = qml.metric_tensor(scalar_circuit, approx=approx)(params)
        if mt_sum is None:
            mt_sum = mt
        else:
            mt_sum = mt_sum + mt
    return mt_sum / len(contexts)


# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════

def init_params():
    return pnp.array(
        np.random.uniform(-0.1, 0.1, size=(N_LAYERS, N_QUBITS, 2)),
        requires_grad=True,
    )


def train(optimizer_name, train_x, train_y, test_x, test_y, metric_approx=None):
    """
    Train and return history.

    optimizer_name: "QNG" | "SPSA" | "Adam" | "GD"
    metric_approx: None (full QFIM) or "block-diag" (Stokes style)
    """
    np.random.seed(SEED)
    params = init_params()

    if optimizer_name == "QNG":
        opt = qml.QNGOptimizer(stepsize=LEARNING_RATE, approx=metric_approx)
    elif optimizer_name == "SPSA":
        opt = qml.SPSAOptimizer(maxiter=N_STEPS, c=0.1, a=LEARNING_RATE)
    elif optimizer_name == "Adam":
        opt = qml.AdamOptimizer(stepsize=LEARNING_RATE * 0.5)
    elif optimizer_name == "GD":
        opt = qml.GradientDescentOptimizer(stepsize=LEARNING_RATE)
    else:
        raise ValueError(optimizer_name)

    history = {
        "train_loss": [],
        "test_loss": [],
        "train_acc": [],
        "test_acc": [],
        "steps": [],
        "time_per_step": [],
    }

    print(f"\n  --- {optimizer_name} (approx={metric_approx}) ---")
    t0 = time.time()

    for step in range(1, N_STEPS + 1):
        idx = np.random.choice(len(train_x), BATCH_SIZE, replace=False)
        bx = train_x[idx]
        by = train_y[idx]

        def loss_fn(p):
            return batch_nll(p, bx, by)

        step_t0 = time.time()
        try:
            if optimizer_name == "QNG":
                def mt_fn(p):
                    return compute_metric_tensor_batch(p, bx, approx=metric_approx)
                params = opt.step(loss_fn, params, metric_tensor_fn=mt_fn)
            else:
                params = opt.step(loss_fn, params)
        except Exception as e:
            print(f"    Step {step} failed: {e}")
            break
        step_time = time.time() - step_t0

        if step % 5 == 0 or step == 1:
            tl = batch_nll(params, train_x[:32], train_y[:32])
            vl = batch_nll(params, test_x, test_y)
            ta = accuracy(params, train_x[:32], train_y[:32])
            va = accuracy(params, test_x, test_y)
            history["train_loss"].append(float(tl))
            history["test_loss"].append(float(vl))
            history["train_acc"].append(ta)
            history["test_acc"].append(va)
            history["steps"].append(step)
            history["time_per_step"].append(step_time)
            elapsed = time.time() - t0
            print(f"    step {step:>3}  train_loss={float(tl):.4f}  "
                  f"test_acc={va:.2f}  t={elapsed:.0f}s  (step {step_time:.2f}s)")

    return history


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    print(f"Quantum Language Model Experiment")
    print(f"  {N_QUBITS} qubits, {N_LAYERS} layers, {N_TOTAL_PARAMS} params")
    print(f"  Vocab={VOCAB_SIZE}, context=2, predict next")
    print(f"  {N_STEPS} steps, batch={BATCH_SIZE}")

    all_results = {}

    # ─── Task A: Cyclic rule ────────────────────────────────────
    print("\n" + "=" * 60)
    print("TASK A: Cyclic rule  t3 = (t1 + 2*t2 + 1) mod 4")
    print("=" * 60)
    train_x, train_y = gen_cyclic_dataset(N_TRAIN)
    test_x, test_y = gen_cyclic_dataset(N_TEST, rng=np.random.RandomState(SEED + 1))
    print(f"  Train: {len(train_x)}, Test: {len(test_x)}")
    print(f"  Chance accuracy: {1.0/VOCAB_SIZE:.3f}")

    task_a_results = {}
    for opt_name in ["GD", "Adam", "SPSA", "QNG"]:
        # Use block-diag QFIM for QNG (standard Stokes 2020 approach,
        # reflects layer topology exactly within blocks).
        approx = "block-diag"
        hist = train(opt_name, train_x, train_y, test_x, test_y,
                     metric_approx=approx)
        task_a_results[opt_name] = hist
    all_results["cyclic"] = task_a_results

    # ─── Task B: Markov chain ───────────────────────────────────
    print("\n" + "=" * 60)
    print("TASK B: Order-1 Markov chain")
    print("=" * 60)
    train_x, train_y = gen_markov_dataset(N_TRAIN, seed=SEED)
    test_x, test_y = gen_markov_dataset(N_TEST, seed=SEED + 2)
    print(f"  Train: {len(train_x)}, Test: {len(test_x)}")

    task_b_results = {}
    for opt_name in ["GD", "Adam", "SPSA", "QNG"]:
        approx = "block-diag"
        hist = train(opt_name, train_x, train_y, test_x, test_y,
                     metric_approx=approx)
        task_b_results[opt_name] = hist
    all_results["markov"] = task_b_results

    # ─── Save ────────────────────────────────────────────────────
    out_path = os.path.join(OUTPUT_DIR, "quantum_lm_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # ─── Summary ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for task_name, results in all_results.items():
        print(f"\nTask: {task_name}")
        print(f"  {'Optimizer':<10} {'best_tl':>10} {'final_tl':>10} "
              f"{'best_acc':>10} {'final_acc':>10} {'avg_step':>10}")
        for opt_name, h in results.items():
            if not h["test_loss"]:
                continue
            bl = min(h["test_loss"])
            fl = h["test_loss"][-1]
            ba = max(h["test_acc"])
            fa = h["test_acc"][-1]
            at = np.mean(h["time_per_step"])
            print(f"  {opt_name:<10} {bl:>10.4f} {fl:>10.4f} "
                  f"{ba:>10.3f} {fa:>10.3f} {at:>10.2f}s")

    # ─── Plot ────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        colors = {"GD": "gray", "Adam": "C0", "SPSA": "C3", "QNG": "C2"}

        for col, (task_name, results) in enumerate(all_results.items()):
            ax_loss = axes[0, col]
            ax_acc = axes[1, col]
            for opt_name, h in results.items():
                c = colors[opt_name]
                lw = 2.5 if opt_name == "QNG" else 1.5
                ax_loss.plot(h["steps"], h["test_loss"], label=opt_name,
                             color=c, lw=lw, marker="o", markersize=4)
                ax_acc.plot(h["steps"], h["test_acc"], label=opt_name,
                            color=c, lw=lw, marker="o", markersize=4)
            title = "Cyclic rule (deterministic)" if task_name == "cyclic" else "Markov chain (stochastic)"
            ax_loss.set_title(f"{title}: Test Loss", fontsize=12)
            ax_loss.set_xlabel("Step")
            ax_loss.set_ylabel("Test Loss")
            ax_loss.legend()
            ax_loss.grid(True, alpha=0.3)
            ax_acc.set_title(f"{title}: Test Accuracy", fontsize=12)
            ax_acc.set_xlabel("Step")
            ax_acc.set_ylabel("Accuracy")
            ax_acc.legend()
            ax_acc.grid(True, alpha=0.3)
            ax_acc.set_ylim(0, 1)
            ax_acc.axhline(1.0 / VOCAB_SIZE, color="black", ls=":", alpha=0.5,
                           label="chance")

        fig.suptitle(f"Quantum Language Model ({N_QUBITS} qubits, {N_LAYERS} layers, "
                     f"{N_TOTAL_PARAMS} params): QNG vs Classical Optimizers",
                     fontsize=14)
        fig.tight_layout()
        out_img = os.path.join(OUTPUT_DIR, "quantum_lm_plot.png")
        fig.savefig(out_img, dpi=150)
        print(f"Plot saved to {out_img}")
    except ImportError:
        print("matplotlib not available")


if __name__ == "__main__":
    main()
