import numpy as np

# x^i = x^i - mean(x^i) / (max(x^i) - min(x^i))
def mean_normalization(X):
    return (X - np.mean(X, axis=0)) / (np.max(X, axis=0) - np.min(X, axis=0))


def z_score_normalization(X):
    return (X - np.mean(X, axis=0)) / np.std(X, axis=0)
