import numpy as np
import matplotlib.pyplot as plt

# 1.1   Implementation an evaluation function for any second degree polynomial,
#       which, given a set of coefficients and a given input 𝑥 returns the 
#       corresponding 𝑦
def poly_evaluation(x, a, b, c):
    """Return a*x^2 + b*x + c."""
    return a * x**2 + b * x + c

# 1.2   simulate an imperfect/noisy data, write a jittery evaluation function 
#       for any polynomial, which, for a given set of coefficients, a given 
#       input 𝑥 and an extra jitter/error parameter 𝑗 returns not the 
#       corresponding 𝑦 value but a random value in the interval: [𝑦−𝑗,𝑦+𝑗].
def jittery_polynomial(x, a, b, c, j):
    y = poly_evaluation(x, a, b, c)
    y_jitter = y + np.random.normal(-j, j, size=len(x))
    return y_jitter

# 1.3 Generate some data and plot the training data  
#       Make 100 test inputs and generate sample data.

# Generate the random input x
np.random.seed(42)
x = np.linspace(-10, 10, 100)
# set the adjustable noise level (j) for the jitter function
noise_level=10

# set the initial coefficients for the poly evaluation and generate y_obs
a, b, c = 2.0, -1.0, 3.0
#y_bare = poly_evaluation(x, a, b, c)
#print(y_bare)

y_obs = jittery_polynomial(x, a, b, c, noise_level)


#       plot the original data against the training data
plt.figure()
#plt.scatter(x, y_obs, label="Training data", s=20)
plt.plot(x, y_obs, 'g+', label='observed/ training data')
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data")
plt.legend()
plt.show()

# TASK 2.1: Start with random model coefficients
#a, b , c = np.random.uniform(-2, 2, size=3)
a, b, c = np.random.randint(-2, 3, size =3)
#print("Initial coefficients:", a, b, c)


# TASK 2.2: Use the model to predict y
y_pred = poly_evaluation(x, a, b, c)

# TASK 2.3: Plot observed and predicted values
plt.figure()
#plt.scatter(x, y_obs, label="Observed data", s=20)
plt.plot(x, y_obs, 'g+', label='observed data')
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
old_loss = mean_squared_error(y_obs, poly_evaluation(x, a, b, c))

# set an initial learning rate
learning_rate = 0.00001

#calculate the gradients for each coefficient
grad_a, grad_b, grad_c = calculate_gradients(x, y_obs, a, b, c)
print("Gradients:", grad_a, grad_b, grad_c)
a -=  learning_rate * grad_a
b -=  learning_rate * grad_b
c -=  learning_rate * grad_c


# calculate the now loss afetr updateing the coefficients and re-evaluating the y_hat
new_loss = mean_squared_error(y_obs, poly_evaluation(x, a, b, c))
print("Loss before one update:", old_loss)
print("Loss after one update:", new_loss)

# TASK 3.3: Plot data, original model, and once-updated model
plt.figure()
#plt.scatter(x, y_obs, label="Training data", s=20)
plt.plot(x, y_obs, 'g+', label='observed/ training data')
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
epochs = 10000
tolerance = 0.001

# perform gradient descent iterations
for epoch in range(epochs):
    # calculate the current loss and update its history
    current_loss = mean_squared_error(y_obs, poly_evaluation(x, a, b, c))
    loss_history.append(current_loss)
    
    # realculate the gradients and update the coefficients
    grad_a, grad_b, grad_c = calculate_gradients(x, y_obs, a, b, c)
    a = a - learning_rate * grad_a
    b = b - learning_rate * grad_b
    c = c - learning_rate * grad_c

    # calculate new loss and test for threshold to stop and make final prediction
    new_loss = mean_squared_error(y_obs, poly_evaluation(x, a, b, c))
    if abs(current_loss - new_loss) < tolerance:
        loss_history.append(new_loss)
        break
    
    # TASK 4.3: Plot the training data and final predictions, and print coefficients
final_prediction = poly_evaluation(x, a, b, c)

# plot the final results
plt.figure()
#plt.scatter(x, y_obs, label="Training data", s=20)
plt.plot(x, y_obs, 'g+', label='observed/training data')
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

# TASK 4.4: Plot loss over iterations
fig, ax = plt.subplots()
ax.plot(loss_history)
plt.xlabel("log(Iteration)")
plt.ylabel("Log(Mean squared error)")
plt.title("Loss during gradient descent")
ax.set_xscale("log")   # logarithmic x-axis
ax.set_yscale("log")   # logarithmic y-axis
plt.show()



# print the final coefficients in comparision to old
print("Final coefficients:")
print("old_a:", old_a)
print("a =", a)

print("old_b:", old_b)
print("b =", b)

print("old_c:", old_c)
print("c =", c)
print("Final loss:", mean_squared_error(y_obs, final_prediction))
print("Iterations:", epoch + 1)

print("........END")