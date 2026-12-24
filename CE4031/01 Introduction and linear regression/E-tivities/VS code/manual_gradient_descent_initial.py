import numpy as np
import matplotlib.pyplot as plt

# TASK 1.1: Evaluate a second degree polynomial: y = ax^2 + bx + c
def poly_evaluation(x, a, b, c):
    return a * x**2 + b * x + c


# TASK 1.2: Evaluate the polynomial and add random noise
def jittery_polynomial(x, a, b, c, noise_size=1.0):
    y = poly_evaluation(x, a, b, c)
    noise = np.random.normal(0, noise_size, size=len(x))
    return y + noise


# TASK 1.3: Generate training data and plot it
np.random.seed(42)
x = np.linspace(-10, 10, 100)
true_a, true_b, true_c = 2.0, -1.0, 3.0
y = jittery_polynomial(x, true_a, true_b, true_c, noise_size=2.0)

plt.figure()
plt.scatter(x, y, label="Training data", s=20)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data")
plt.legend()
plt.show()


# TASK 2.1: Start with random model coefficients
a = np.random.uniform(-2, 2)
b = np.random.uniform(-2, 2)
c = np.random.uniform(-2, 2)
print("Initial coefficients:", a, b, c)


# TASK 2.2: Use the model to predict y
# TASK 2.3: Plot observed and predicted values
y_pred = poly_evaluation(x, a, b, c)

plt.figure()
plt.scatter(x, y, label="Observed data", s=20)
plt.plot(x, y_pred, color="red", label="Initial prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Observed data and initial model")
plt.legend()
plt.show()


# TASK 2.4: Mean squared error loss
def mean_squared_error(observed, predicted):
    return np.mean((observed - predicted) ** 2)


# TASK 3.1: Calculate gradients for a, b, and c
def calculate_gradients(x, observed, a, b, c):
    predicted = poly_evaluation(x, a, b, c)
    error = predicted - observed

    gradient_a = np.mean(2 * error * x**2)
    gradient_b = np.mean(2 * error * x)
    gradient_c = np.mean(2 * error)
    return gradient_a, gradient_b, gradient_c


# TASK 3.2: Check loss and update the coefficients once
old_a, old_b, old_c = a, b, c
old_loss = mean_squared_error(y, poly_evaluation(x, a, b, c))
learning_rate = 0.01
grad_a, grad_b, grad_c = calculate_gradients(x, y, a, b, c)
a = a - learning_rate * grad_a
b = b - learning_rate * grad_b
c = c - learning_rate * grad_c
new_loss = mean_squared_error(y, poly_evaluation(x, a, b, c))
print("Loss before one update:", old_loss)
print("Loss after one update:", new_loss)


# TASK 3.3: Plot data, original model, and once-updated model
plt.figure()
plt.scatter(x, y, label="Training data", s=20)
plt.plot(x, poly_evaluation(x, old_a, old_b, old_c), label="Original model")
plt.plot(x, poly_evaluation(x, a, b, c), label="After one update")
plt.xlabel("x")
plt.ylabel("y")
plt.title("One gradient descent update")
plt.legend()
plt.show()


# TASK 4.1 and 4.2: Keep updating until loss changes very little,
# or the maximum number of iterations is reached.
loss_history = []
max_iterations = 10000
tolerance = 0.000001

for iteration in range(max_iterations):
    current_loss = mean_squared_error(y, poly_evaluation(x, a, b, c))
    loss_history.append(current_loss)

    grad_a, grad_b, grad_c = calculate_gradients(x, y, a, b, c)
    a = a - learning_rate * grad_a
    b = b - learning_rate * grad_b
    c = c - learning_rate * grad_c

    new_loss = mean_squared_error(y, poly_evaluation(x, a, b, c))
    if abs(current_loss - new_loss) < tolerance:
        loss_history.append(new_loss)
        break


# TASK 4.3: Plot the training data and final predictions, and print coefficients
final_prediction = poly_evaluation(x, a, b, c)
print("Final coefficients:")
print("a =", a)
print("b =", b)
print("c =", c)
print("Final loss:", mean_squared_error(y, final_prediction))
print("Iterations:", iteration + 1)

plt.figure()
plt.scatter(x, y, label="Training data", s=20)
plt.plot(x, final_prediction, color="red", label="Final prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data and final model")
plt.legend()
plt.show()


# TASK 4.4: Plot loss over iterations
plt.figure()
plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("Mean squared error")
plt.title("Loss during gradient descent")
plt.show()



print("................END")