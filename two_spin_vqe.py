import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp
from scipy.optimize import minimize

H = SparsePauliOp.from_list([
    ("XX", 1.0),
    ("YY", 1.0),
    ("ZZ", 1.0),
])

def make_circuit(theta):
    circuit = QuantumCircuit(2)
    circuit.x(1)
    circuit.ry(theta, 0)
    circuit.cx(0, 1)
    return circuit

def energy(parameters):
    theta = parameters[0]
    circuit = make_circuit(theta)
    state = Statevector.from_instruction(circuit)
    return float(state.expectation_value(H).real)

starting_parameters = [0.3]

result = minimize(
    energy,
    x0=starting_parameters,
    method="COBYLA",
    options={"maxiter": 200, "tol": 1e-8},
)

exact_energy = np.linalg.eigvalsh(H.to_matrix())[0]

print("Starting energy:", round(energy(starting_parameters), 6))
print("Optimized angle:", round(result.x[0], 6))
print("VQE energy:", round(result.fun, 6))
print("Exact ground-state energy:", round(exact_energy, 6))
print("Energy evaluations:", result.nfev)
print(make_circuit(result.x[0]).draw(output="text"))