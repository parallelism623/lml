import math
from cost_function import (
    cost_function,
)
import numpy as np


def gradient_descent(X, y, w, b, alpha, num_iters, e=1e-8):
    m = y.shape[0]
    old_cost_value = -1
    for i in range(num_iters):
        predictions = X @ w + b
        errors = predictions - y

        dj_dw = (1 / m) * (X.T @ errors)
        dj_db = (1 / m) * np.sum(errors)
        w -= alpha * dj_dw
        b -= alpha * dj_db
        new_cost_value = cost_function(X, y, w, b)
        if abs(new_cost_value - old_cost_value) < e:
            print(f"Converged after {i + 1} iterations.")
            break
        old_cost_value = new_cost_value
        if i == 0 or i % max(1, math.ceil(num_iters / 10)) == 0:
            print(f"Iteration {i:4}: Cost {cost_function(X, y, w, b):0.2e} | ")

    return w, b
