import numpy


def cost_function(X, y, w, b):
    return (1 / (2 * len(y))) * numpy.sum((X @ w + b - y) ** 2)
