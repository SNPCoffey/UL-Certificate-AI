import numpy as np
import matplotlib.pyplot as plt

# Choose the degree of the polynomial here.
# For example, degree = 4 fits: c0 + c1*x + c2*x^2 + c3*x^3 + c4*x^4
DEGREE = 3
true_coefficients = np.array([1.0, -2.0, 3.0, 1.5])
# DEGREE = 4; true_coefficients = np.array([1.0, -2.0, 3.0, 1.5, -2.0])

if len(true_coefficients) != DEGREE + 1:
    raise ValueError("true_coefficients must contain DEGREE + 1 values")

# TASK 1.1: Evaluate a polynomial of any degree.
# coefficients are ordered from the constant term upwards:
# [c0, c1, c2, ...] means c0 + c1*x + c2*x^2 + ...
def poly_evaluation(x, coefficients):
    y = np.zeros_like(x, dtype=float)
    for power in range(len(coefficients)):
        y = y + coefficients[power] * x**power
    return y


# TASK 1.2: Evaluate the polynomial and add random noise.
def jittery_polynomial(x, coefficients, noise_size=1.0):
    y = poly_evaluation(x, coefficients)
    noise = np.random.normal(0, noise_size, size=len(x))
    return y + noise


# TASK 1.3: Generate data and plot it.
np.random.seed(42)
x = np.linspace(-1, 1, 100)




y_obs = jittery_polynomial(x, true_coefficients, noise_size=0.3)

plt.figure()
plt.scatter(x, y_obs, label="Training data", s=20)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data")
plt.legend()
plt.show()


# TASK 2.1: Make random initial coefficients.
coefficients = np.random.uniform(-1, 1, size=DEGREE + 1)
print("Initial coefficients:", coefficients)


# TASK 2.2 and 2.3: Predict and plot observed and predicted values.
y_predicted = poly_evaluation(x, coefficients)

plt.figure()
plt.scatter(x, y_obs, label="Observed data", s=20)
plt.plot(x, y_predicted, color="red", label="Initial prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Observed data and initial model")
plt.legend()
plt.show()


# TASK 2.4: Mean squared error loss.
def mean_squared_error(observed, predicted):
    return np.mean((observed - predicted) ** 2)


# TASK 3.1: Calculate one gradient for each coefficient.
def calculate_gradients(x, observed, coefficients):
    predicted = poly_evaluation(x, coefficients)
    error = predicted - observed
    gradients = np.zeros_like(coefficients)

    for power in range(len(coefficients)):
        gradients[power] = np.mean(2 * error * x**power)

    return gradients


# TASK 3.2: Check loss and update the coefficients once.
original_coefficients = coefficients.copy()
old_loss = mean_squared_error(y_obs, poly_evaluation(x, coefficients))
learning_rate = 0.01
gradients = calculate_gradients(x, y_obs, coefficients)
coefficients = coefficients - learning_rate * gradients
new_loss = mean_squared_error(y_obs, poly_evaluation(x, coefficients))
print("Loss before one update:", old_loss)
print("Loss after one update:", new_loss)


# TASK 3.3: Plot the data, original model, and once-updated model.
plt.figure()
plt.scatter(x, y_obs, label="Training data", s=20)
plt.plot(x, poly_evaluation(x, original_coefficients), label="Original model")
plt.plot(x, poly_evaluation(x, coefficients), label="After one update")
plt.xlabel("x")
plt.ylabel("y")
plt.title("One gradient descent update")
plt.legend()
plt.show()


# TASK 4.1 and 4.2: Repeat gradient descent until the loss changes very
# little, or the maximum number of iterations is reached.
loss_history = []
max_iterations = 20000
tolerance = 0.000001

for iteration in range(max_iterations):
    current_loss = mean_squared_error(y_obs, poly_evaluation(x, coefficients))
    loss_history.append(current_loss)

    gradients = calculate_gradients(x, y_obs, coefficients)
    coefficients = coefficients - learning_rate * gradients

    new_loss = mean_squared_error(y_obs, poly_evaluation(x, coefficients))
    if abs(current_loss - new_loss) < tolerance:
        loss_history.append(new_loss)
        break


# TASK 4.3: Plot training data and final predictions, and print coefficients.
final_prediction = poly_evaluation(x, coefficients)
print("Final coefficients (constant term first):", coefficients)
print("Final loss:", mean_squared_error(y_obs, final_prediction))
print("Iterations:", iteration + 1)

plt.figure()
plt.scatter(x, y_obs, label="Training data", s=20)
plt.plot(x, final_prediction, color="red", label="Final prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data and final polynomial model")
plt.legend()
plt.show()


# TASK 4.4: Plot loss over iterations.
plt.figure()
plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("Mean squared error")
plt.title("Loss during gradient descent")
plt.show()



print("........END")