import numpy as np


def numerical_gradient(f, x, epsilon=1e-6):
    grad = np.zeros_like(x)
    for idx in range(len(x)):
        x_plus = np.copy(x)
        x_minus = np.copy(x)
        x_plus[idx] += epsilon
        x_minus[idx] -= epsilon
        grad[idx] = (f(x_plus) - f(x_minus)) / (2 * epsilon)
    return grad
