import numpy as np
import matplotlib.pyplot as plt

# Example data: y ≈ 1 + 2x + 3x²
x = np.array([-2, -1, 0, 1, 2], dtype=float)
y = 1 + 2*x + 3*x**2

# plt.plot(x, y, 'r')
# plt.show()

# Model: y_hat = a + b*x + c*x²
a, b, c = 0.0, 0.0, 0.0
learning_rate = 0.01

for _ in range(10_000):
    y_hat = a + b*x + c*x**2
    error = y_hat - y

    # Gradients of mean squared error with respect to a, b, and c
    da = 2 * np.mean(error)
    db = 2 * np.mean(error * x)
    dc = 2 * np.mean(error * x**2)

    a -= learning_rate * da
    b -= learning_rate * db
    c -= learning_rate * dc

print(a, b, c)  # Should be close to 1, 2, 3

plt.plot(x, y, 'r')
plt.plot(x, y_hat, 'bo')
plt.show()







print("....................................END GRAD_DESCENT_1")