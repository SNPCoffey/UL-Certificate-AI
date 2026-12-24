import numpy as np
import matplotlib.pyplot as plt


# Coefficients are stored from highest power to constant term, matching
# np.polyval. For example, [2, -1, 3] represents 2*x**2 - x + 3.
def poly_evaluation(x, coefficients):
    """Evaluate a polynomial of any degree at x."""
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim != 1 or coefficients.size == 0:
        raise ValueError("coefficients must be a non-empty one-dimensional sequence")
    return np.polyval(coefficients, x)


def jittery_polynomial(x, coefficients, j):
    """Evaluate a polynomial and add normal noise with standard deviation j."""
    if j < 0:
        raise ValueError("j must be non-negative")
    y = poly_evaluation(x, coefficients)
    return y + np.random.normal(0, j, size=np.shape(y))


def mean_squared_error(observed, predicted):
    return np.mean((observed - predicted) ** 2)


def calculate_gradients(x, observed, coefficients):
    """Return the MSE gradient for each coefficient, highest power first."""
    coefficients = np.asarray(coefficients, dtype=float)
    predicted = poly_evaluation(x, coefficients)
    error = predicted - observed
    degree = len(coefficients) - 1
    powers = np.arange(degree, -1, -1)
    # Each column is the derivative of the prediction with respect to one
    # coefficient. The factor 2 comes from differentiating squared error.
    basis = np.asarray(x)[..., np.newaxis] ** powers
    return np.mean(2 * error[..., np.newaxis] * basis, axis=0)


# Choose any degree by supplying the desired coefficient list.
np.random.seed(42)
x = np.linspace(-1, 1, 100)
noise_level = 0.1
true_coefficients = np.array([2.0, -1.0, 3.0])  # quadratic example; any length works
y_obs = jittery_polynomial(x, true_coefficients, noise_level)

plt.figure()
plt.plot(x, y_obs, "g+", label="Observed/training data")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data")
plt.legend()
plt.show()

# Start with one random coefficient per polynomial term.
coefficients = np.random.uniform(-2, 2, size=len(true_coefficients))
y_pred = poly_evaluation(x, coefficients)

plt.figure()
plt.plot(x, y_obs, "g+", label="Observed data")
plt.plot(x, y_pred, color="red", label="Initial prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Observed data and initial model")
plt.legend()
plt.show()

# Check the loss and update the coefficients once.
old_coefficients = coefficients.copy()
old_loss = mean_squared_error(y_obs, poly_evaluation(x, coefficients))
learning_rate = 0.01

gradients = calculate_gradients(x, y_obs, coefficients)
print("Gradients:", gradients)
coefficients -= learning_rate * gradients

new_loss = mean_squared_error(y_obs, poly_evaluation(x, coefficients))
print("Loss before one update:", old_loss)
print("Loss after one update:", new_loss)

plt.figure()
plt.plot(x, y_obs, "g+", label="Observed/training data")
plt.plot(x, poly_evaluation(x, old_coefficients), label="Original model")
plt.plot(x, poly_evaluation(x, coefficients), label="After one update")
plt.xlabel("x")
plt.ylabel("y")
plt.title("One gradient descent update")
plt.legend()
plt.show()

# Continue until the loss changes very little or the iteration limit is reached.
loss_history = []
epochs = 10000
tolerance = 1e-8

for epoch in range(epochs):
    current_loss = mean_squared_error(y_obs, poly_evaluation(x, coefficients))
    loss_history.append(current_loss)

    gradients = calculate_gradients(x, y_obs, coefficients)
    coefficients -= learning_rate * gradients

    new_loss = mean_squared_error(y_obs, poly_evaluation(x, coefficients))
    if abs(current_loss - new_loss) < tolerance:
        loss_history.append(new_loss)
        break

final_prediction = poly_evaluation(x, coefficients)

plt.figure()
plt.plot(x, y_obs, "g+", label="Observed/training data")
plt.plot(x, final_prediction, color="red", label="Final prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data and final model")
plt.legend()
plt.show()

plt.figure()
plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("Mean squared error")
plt.title("Loss during gradient descent")
plt.show()

fig, ax = plt.subplots()
ax.plot(loss_history)
ax.set_xlabel("Iteration")
ax.set_ylabel("Mean squared error")
ax.set_title("Loss during gradient descent (log scales)")
ax.set_xscale("log")
ax.set_yscale("log")
plt.show()

print("True coefficients (highest power first):", true_coefficients)
print("Initial coefficients:", old_coefficients)
print("Final coefficients:", coefficients)
print("Final loss:", mean_squared_error(y_obs, final_prediction))
print("Iterations:", epoch + 1)
