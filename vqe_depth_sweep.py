import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import qiskit
import scipy
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp
from scipy.optimize import minimize

NUM_QUBITS = 6
LAYERS_TO_TEST = [1, 2, 3, 4]
SEEDS = [42, 43, 44, 45, 46]
MAX_EVALUATIONS = 10000
TOLERANCE = 1e-6

EDGES = [
    (0, 1), (1, 2),
    (3, 4), (4, 5),
    (0, 3), (1, 4), (2, 5),
]

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
output_dir = Path(__file__).resolve().parent / f"vqe_results_{timestamp}"
output_dir.mkdir(parents=True, exist_ok=True)

terms = []

for i, j in EDGES:
    for pauli in ["X", "Y", "Z"]:
        label = ["I"] * NUM_QUBITS
        label[NUM_QUBITS - 1 - i] = pauli
        label[NUM_QUBITS - 1 - j] = pauli
        terms.append(("".join(label), 1.0))

H = SparsePauliOp.from_list(terms)
exact_energy = float(np.linalg.eigvalsh(H.to_matrix())[0])

metadata = {
    "num_qubits": NUM_QUBITS,
    "edges": EDGES,
    "coupling_J": 1.0,
    "layers": LAYERS_TO_TEST,
    "seeds": SEEDS,
    "optimizer": "COBYLA",
    "max_evaluations": MAX_EVALUATIONS,
    "tolerance": TOLERANCE,
    "exact_energy": exact_energy,
    "qiskit_version": qiskit.__version__,
    "scipy_version": scipy.__version__,
    "numpy_version": np.__version__,
}

with (output_dir / "settings.json").open("w") as f:
    json.dump(metadata, f, indent=2)

def make_circuit(parameters, layers):
    circuit = QuantumCircuit(NUM_QUBITS)
    angle_index = 0

    for _ in range(layers):
        for qubit in range(NUM_QUBITS):
            circuit.ry(parameters[angle_index], qubit)
            angle_index += 1

        for i, j in EDGES:
            circuit.cx(i, j)

    for qubit in range(NUM_QUBITS):
        circuit.ry(parameters[angle_index], qubit)
        angle_index += 1

    return circuit

def run_trial(layers, seed):
    num_parameters = NUM_QUBITS * (layers + 1)

    rng = np.random.default_rng(seed)
    starting_parameters = rng.uniform(
        -np.pi, np.pi, size=num_parameters
    )

    history = []

    def energy(parameters):
        circuit = make_circuit(parameters, layers)
        state = Statevector.from_instruction(circuit)
        value = float(state.expectation_value(H).real)
        history.append(value)
        return value

    start_time = perf_counter()

    result = minimize(
        energy,
        x0=starting_parameters,
        method="COBYLA",
        options={
            "maxiter": MAX_EVALUATIONS,
            "tol": TOLERANCE,
        },
    )

    elapsed = perf_counter() - start_time
    circuit = make_circuit(result.x, layers)

    history_path = output_dir / f"history_L{layers}_seed{seed}.csv"

    with history_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "evaluation", "energy", "best_energy_so_far"
        ])

        best_so_far = float("inf")

        for evaluation, value in enumerate(history, start=1):
            best_so_far = min(best_so_far, value)
            writer.writerow([evaluation, value, best_so_far])

    angles_path = output_dir / f"angles_L{layers}_seed{seed}.json"

    with angles_path.open("w") as f:
        json.dump({
            "starting_angles": starting_parameters.tolist(),
            "optimized_angles": result.x.tolist(),
        }, f, indent=2)

    return {
        "layers": layers,
        "seed": seed,
        "parameters": num_parameters,
        "gate_depth": circuit.depth(),
        "cnot_count": circuit.count_ops().get("cx", 0),
        "starting_energy": history[0],
        "vqe_energy": float(result.fun),
        "exact_energy": exact_energy,
        "energy_error": float(result.fun) - exact_energy,
        "evaluations": int(result.nfev),
        "optimizer_success": bool(result.success),
        "stopping_message": str(result.message),
        "seconds": elapsed,
    }

results = []
total_runs = len(LAYERS_TO_TEST) * len(SEEDS)

print(f"Exact ground-state energy: {exact_energy:.6f}")
print(f"Running {total_runs} trials")
print(f"Results folder: {output_dir}\n", flush=True)

results_path = output_dir / "all_results.csv"

with results_path.open("w", newline="") as f:
    writer = None

    for layers in LAYERS_TO_TEST:
        for seed in SEEDS:
            run_number = len(results) + 1

            print(
                f"[{run_number}/{total_runs}] "
                f"Layers={layers}, seed={seed}...",
                flush=True,
            )

            row = run_trial(layers, seed)
            results.append(row)

            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()

            writer.writerow(row)
            f.flush()

            print(
                f"  Energy={row['vqe_energy']:.6f}, "
                f"error={row['energy_error']:.6f}, "
                f"evaluations={row['evaluations']}, "
                f"success={row['optimizer_success']}",
                flush=True,
            )

summary = []

for layers in LAYERS_TO_TEST:
    trials = [row for row in results if row["layers"] == layers]
    errors = np.array([row["energy_error"] for row in trials])

    summary.append({
        "layers": layers,
        "runs": len(trials),
        "mean_error": float(np.mean(errors)),
        "std_error_across_seeds": float(np.std(errors, ddof=1)),
        "best_error": float(np.min(errors)),
        "worst_error": float(np.max(errors)),
        "mean_evaluations": float(np.mean([
            row["evaluations"] for row in trials
        ])),
        "successful_stops": sum(
            row["optimizer_success"] for row in trials
        ),
    })

with (output_dir / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    writer.writeheader()
    writer.writerows(summary)

print("\nSummary")

for row in summary:
    print(
        f"Layers {row['layers']}: "
        f"mean error={row['mean_error']:.6f}, "
        f"std={row['std_error_across_seeds']:.6f}, "
        f"best={row['best_error']:.6f}, "
        f"worst={row['worst_error']:.6f}, "
        f"successful stops={row['successful_stops']}/{row['runs']}"
    )

print(f"\nAll results saved to:\n{output_dir}")