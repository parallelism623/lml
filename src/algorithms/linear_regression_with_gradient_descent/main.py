import numpy as np
from gradient_descent import (
    gradient_descent,
)
from feature_scaling import (
    mean_normalization,
)
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

def load_house_data():
    data = np.loadtxt("../../../data/houses.txt", delimiter=",", skiprows=1)
    X = data[:, :4]
    y = data[:, 4]
    return X, y


x_train, y_train = load_house_data()
x_train = mean_normalization(x_train)
print(x_train)
b_init = 0
w_init = np.zeros(x_train.shape[1]).astype(float)
iterations = 100000
tmp_alpha = 5.0e-3
epsilon = 1e-5
print(x_train @ w_init + b_init)
w_final, b_final = gradient_descent(
    x_train, y_train, w_init, b_init, tmp_alpha, iterations, epsilon
)
print(np.dot(x_train[0], w_init))
print(w_final)
print(b_final)


# linear regression with Scikit-Learn


scaler = StandardScaler()
X_norm = scaler.fit_transform(x_train)
print(f"Peak to Peak range by column in Raw        X:{np.ptp(x_train,axis=0)}")   
print(f"Peak to Peak range by column in Normalized X:{np.ptp(X_norm,axis=0)}")


sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, y_train)
print(sgdr)
print(f"number of iterations completed: {sgdr.n_iter_}, number of weight updates: {sgdr.t_}")

b_norm = sgdr.intercept_
w_norm = sgdr.coef_
print(f"model parameters:                   w: {w_norm}, b:{b_norm}")
print( "model parameters from previous lab: w: [110.56 -21.27 -32.71 -37.97], b: 363.16")