import numpy as np


# Momentum GD use previous gradients to smooth out the updates, which can help accelerate convergence and reduce oscillations in the optimization process.  

def momentum_gradient_descent(
    X, y, learning_rate=0.01, momentum=0.9, max_iterations=1000
):
    m, n = X.shape
    w = np.zeros(n)
    b = 0
    v_w = np.zeros(n)
    v_b = 0

    for i in range(max_iterations):
        predictions = X @ w + b
        errors = predictions - y

        dj_dw = (1 / m) * (X.T @ errors)
        dj_db = (1 / m) * np.sum(errors)

        v_w = momentum * v_w + learning_rate * dj_dw
        v_b = momentum * v_b + learning_rate * dj_db

        w -= v_w
        b -= v_b

    return w, b
