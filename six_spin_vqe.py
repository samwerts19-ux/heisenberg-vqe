import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp
from scipy.optimize import minimize

num_qubits = 6

edges = [
    (0, 1), (1, 2),
    (3, 4), (4, 5),
    (0, 3), (1, 4), (2, 5),
]

terms = []

for i, j in edges:
    for pauli in ["X", "Y", "Z"]:
        label = ["I"] * num_qubits
        label[num_qubits - 1 - i] = pauli
        label[num_qubits - 1 - j] = pauli
        terms.append(("".join(label), 1.0))

H = SparsePauliOp.from_list(terms)

H_matrix = H.to_matrix()
eigenvalues = np.linalg.eigvalsh(H_matrix)
exact_energy = float(eigenvalues[0])

print("Number of qubits:", num_qubits)
print("Number of connections:", len(edges))
print("Number of Pauli terms:", len(terms))
print("Hamiltonian matrix shape:", H_matrix.shape)
print("Exact ground-state energy:", round(exact_energy, 6))

def make_circuit(parameters, layers):
    circuit = QuantumCircuit(num_qubits)
    angle_index = 0

    for layer in range(layers):
        for qubit in range(num_qubits):
            circuit.ry(parameters[angle_index], qubit)
            angle_index += 1

        for i, j in edges:
            circuit.cx(i, j)

    for qubit in range(num_qubits):
        circuit.ry(parameters[angle_index], qubit)
        angle_index += 1

    return circuit

layers = 4
seed = 42
max_evaluations = 2000
num_parameters = num_qubits * (layers + 1)
energy_history = []

def energy(parameters):
    circuit = make_circuit(parameters, layers)
    state = Statevector.from_instruction(circuit)
    value = float(state.expectation_value(H).real)
    energy_history.append(value)
    return value

rng = np.random.default_rng(seed)
starting_parameters = rng.uniform(
    -np.pi, np.pi, size=num_parameters
)

print("\nRunning VQE", flush=True)

result = minimize(
    energy,
    x0=starting_parameters,
    method="COBYLA",
    options={
        "maxiter": max_evaluations,
        "tol": 1e-6,
    },
)

optimized_circuit = make_circuit(result.x, layers)
energy_error = float(result.fun) - exact_energy

print("\nVQE results")
print("Ansatz layers:", layers)
print("Random seed:", seed)
print("Adjustable angles:", num_parameters)
print("Circuit gate depth:", optimized_circuit.depth())
print("CNOT count:", optimized_circuit.count_ops().get("cx", 0))
print("Starting energy:", round(energy_history[0], 6))
print("VQE energy:", round(float(result.fun), 6))
print("Exact energy:", round(exact_energy, 6))
print("Energy error:", round(energy_error, 6))
print("Energy evaluations:", result.nfev)
print("Optimizer success:", result.success)
print("Optimizer message:", result.message)