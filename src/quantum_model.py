import pennylane as qml
import numpy as np
from sklearn.metrics import accuracy_score

n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def quantum_circuit(inputs, weights):
    qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.templates.BasicEntanglerLayers(weights, wires=range(n_qubits))
    return qml.expval(qml.PauliZ(0))

def quantum_accuracy(X_test, y_test):
    X_test = X_test[:, :n_qubits]
    weights = np.random.randn(2, n_qubits)

    preds = []
    for x in X_test:
        output = quantum_circuit(x, weights)
        preds.append(1 if output > 0 else 0)

    return accuracy_score(y_test[:len(preds)], preds)
