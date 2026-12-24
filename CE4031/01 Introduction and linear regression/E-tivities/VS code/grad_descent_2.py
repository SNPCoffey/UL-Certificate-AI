import numpy as np
import matplotlib.pyplot as plt


def poly_evaluation(x, a, b, c):
    """Return a*x^2 + b*x + c."""
    return a * x**2 + b * x + c


def jitter_poly(x, a, b, c, noise_level=10):
    """Generate clean polynomial values and noisy observations."""
    y_hat = poly_evaluation(x, a, b, c)
    noise = np.random.uniform(-noise_level, noise_level, size=x.shape)
    y_obs = y_hat + noise
    return y_hat, y_obs


# Make 100 test inputs and generate sample data.
np.random.seed(42)
X = np.linspace(-5, 5, 100)

#true_a, true_b, true_c = 2.0, -3.0, 5.0 # a, b ,c  = 6.5, -3, 2
true_a, true_b, true_c = 6.5, -3.0, 2.0 # a, b ,c  = 6.5, -3, 2
y_hat, y_obs = jitter_poly(X, true_a, true_b, true_c)

# Start the fit with initial coefficient guesses.
a, b, c = 0.0, 0.0, 0.0
learning_rate = 0.0001
epochs = 10_000
n = len(X)

# Manual gradient descent using mean squared error.
for _ in range(epochs):
    y_pred = poly_evaluation(X, a, b, c)
    error = y_pred - y_obs

    grad_a = (2 / n) * np.sum(error * X**2)
    grad_b = (2 / n) * np.sum(error * X)
    grad_c = (2 / n) * np.sum(error)

    a -= learning_rate * grad_a
    b -= learning_rate * grad_b
    c -= learning_rate * grad_c

y_fitted = poly_evaluation(X, a, b, c)

print(f"True coefficients:   a={true_a:.3f}, b={true_b:.3f}, c={true_c:.3f}")
print(f"Fitted coefficients: a={a:.3f}, b={b:.3f}, c={c:.3f}")

# Plot the clean values, noisy observations, and fitted polynomial.
plt.scatter(X, y_obs, s=20, alpha=0.6, label="Noisy observations (y_obs)")
plt.plot(X, y_hat, label="Original polynomial (y_hat)", linewidth=2)
plt.plot(X, y_fitted, "--", label="Gradient descent fit", linewidth=2)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Quadratic Fit with Manual Gradient Descent")
plt.legend()
plt.grid(True)
plt.show()








print("...................END ")