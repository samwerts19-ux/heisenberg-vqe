import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

# 2-qubit circuit
circuit = QuantumCircuit(2)
circuit.ry(np.pi / 2, 0)
circuit.cx(0, 1)

state = Statevector.from_instruction(circuit)

print(circuit.draw(output="text"))
print("State amplitudes:", np.round(state.data, 4))
print("Probabilities:", np.round(state.probabilities(), 4))

# Heisenberg Hamiltonian for two spins
H = SparsePauliOp.from_list([
    ("XX", 1.0),
    ("YY", 1.0),
    ("ZZ", 1.0),
])

energy = state.expectation_value(H).real
eigenvalues = np.linalg.eigvalsh(H.to_matrix())

print("Circuit energy:", round(energy, 6))
print("Energy eigenvalues:", np.round(eigenvalues, 6))
print("Ground-state energy:", round(eigenvalues[0], 6))