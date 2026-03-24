import numpy as np
import matplotlib.pyplot as plt

x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])
print(f"x_train = {x_train}")
print(f"y_train = {y_train}")


plt.style.use("./utils/deeplearning.mplstyle")


plt.scatter(x_train, y_train, marker="x", c="green")
plt.title("Housing prices")
plt.xlabel("Price (in 1000s of dollars)")
plt.ylabel("Size (1000 sqft)")
plt.show()


w = np.full((1, 1), 200)
b = 100


def compute_model_output(x, w, b):
    return x @ w.T + b


tmp_f_wb = compute_model_output(
    x_train.reshape(2, 1),
    w,
    b,
)


plt.plot(x_train, tmp_f_wb.reshape(2), c="b", label="Our Prediction")

plt.scatter(x_train, y_train, marker="x", c="r", label="Actual Values")
plt.title("Housing Prices")
plt.ylabel("Price (in 1000s of dollars)")
plt.xlabel("Size (1000 sqft)")
plt.legend()
plt.show()
