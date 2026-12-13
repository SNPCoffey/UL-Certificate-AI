
#TASK 1
#     1.1 Implement an evaluation function for any second degree polynomial,
#     1.2 Write a jittery evaluation function for any polynomia
#     1.3 Generate some data and plot the training data

#TASK 2
#     2.1 Generate (initial model) random coefficients for a 2nd degree polynomial, 
#     2.2 Use Task 1 function s and X to predicted ý output 
#     2.3 plot both observed (𝑦𝑗𝑖𝑡𝑡𝑒𝑟) & predicted (ý ) 
#     2.4 Implement a loss function, which, given observed & predicted, returns mean squared error. 

#Task 3
#     3.1 Implement a gradient calculation function 
#     3.2 Check current model loss &  adjust model coeffs according to gradient calculation function
#     3.3 plotting training data, original model and updated model


#TASK 4
#     4.1 Iterate over the following steps:
#           evaluate current model loss
#           calculate gradients
#           adjust model coefficients
#           calculate new model loss
#           store the loss
#
#      4.2 implement a condition to stop iterating, and return final results.     
#      4.3 plot 𝑦 training data and your 𝑥 and ý predicted data,, print coeffs
#      4.4 Plot loss value over iterations


import numpy as np
import matplotlib.pyplot as plt



#  TASK 1 ========================================================================================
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
def jitter_poly(x, a, b, c, j):
    """Generate clean polynomial values and noisy observations."""
    y_hat = poly_evaluation(x, a, b, c)
    J = np.random.uniform(-j, j, size=x.shape)
    y_obs = y_hat + J
    return y_hat, y_obs

# 1.3 Generate some data and plot the training data  
#       Make 100 test inputs and generate sample data.
#np.random.seed(42)
X = np.linspace(-10, 10, 100)
len(X)

#       set experimental polynomial parameters
true_a, true_b, true_c = 2, -3.0, 2

#       Choose 𝑗 so that the noise is obvious but not so much that the original 
#       curve is lost
noise_level=10

#       generate y_hat - original polynomial output
#       y_obs - y_hat with added noise/jitter
y_hat, y_obs = jitter_poly(X, true_a, true_b, true_c, noise_level)

#       plot the original data against the training data
plt.plot(X, y_obs, 'r-') 
plt.scatter(X, y_obs, s=20, alpha=0.6, label="Noisy observations (y_obs)")
plt.plot(X, y_hat, label="Original polynomial (y_hat)", linewidth=2)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Genereted polynmial with Jitter ")
plt.legend()
plt.grid(True)
plt.show()
#------------------------------------------------------------------------------------------------





#  TASK 2 =====================================================================================
# 1. Generate random coefficients for an (initial) second degree polynomial,
# this will be your initial model, which you will aim to improve until it fits the data well enough
coeff_min, coeff_max = 1,11
true_a , true_b, true_c = np.random.randint(coeff_min,coeff_max, size=3)

# 2.2 Use Task 1 functions and X to predicted ý output 
y_hat, y_obs = jitter_poly(X, true_a, true_b, true_c, noise_level)

#     2.3 plot both observed (𝑦𝑗𝑖𝑡𝑡𝑒𝑟) & predicted (ý )
fig, ax_2 = plt.subplots()
ax_2.plot(X, y_obs, alpha=0.6, label="Noisy observations (y_obs)")
ax_2.plot(X, y_hat, label="Original polynomial (y_hat)", linewidth=2)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Genereted polynmial with Jitter ")
plt.legend()
plt.grid(True)
plt.show()

# 2.4  Loss function (mean squared error)
# y_obs observed y values
# y_hat predicted y values from model
def loss(y_obs, y_hat):
    mean_sq_error = np.mean((y_obs - y_hat)**2)
    return(mean_sq_error)

# test mean_squared_error function
MSE = loss(y_obs, y_hat)
print("MSE: ", MSE)
#------------------------------------------------------------------------------------------------




#Task 3
# 3.1 Implement a gradient calculation function which, 
# 3.2 Check current model loss &  adjust model coeffs according to gradient calculation function
# 3.3 plotting training data, original model and updated model



# Calculate the gradients for each paramemter a,b and c
def gradients(a,b,c,x,y):
    
    #ga = (2 / n) * np.sum(error * X**2)
    #gb = (2 / n) * np.sum(error * X)
    #gc = (2 / n) * np.sum(error)
    grad_a = (2 / n) * np.sum(error * X**2)
    grad_b = (2 / n) * np.sum(error * X)
    grad_c = (2 / n) * np.sum(error)
    
    return([ga,gb,gc])


# Update the parameters
# a,b,c old parameter values
# ga,gb,gc gradients wrt each parameter
# lr learning rate
def update_params(a,b,c,ga,gb,gc,lr):
    
    a -= learning_rate * ga
    b -= learning_rate * gb
    c -= learning_rate * gc
    
    return([a, b, c])



learning_rate = 0.0001
epochs = 10_000
n = len(X)

# Manual gradient descent using mean squared error.
for _ in range(epochs):

#           evaluate current model loss
#           calculate gradients
#           adjust model coefficients
#           calculate new model loss
#           store the loss


    # y_pred = poly_evaluation(X, a, b, c)
    # error = y_pred - y_obs



print("................END")