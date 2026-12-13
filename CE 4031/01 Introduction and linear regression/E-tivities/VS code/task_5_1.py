import numpy as np
import matplotlib.pyplot as plt

# TASK 5.1 ================================================================================
def poly_evaluation(poly, x):
    y = 0
    for power in poly:
        if power == 0:
            y = y + poly[power]
        else:
            y = y + poly[power] * x**power            
    return y
            
def jittery_polynomial(x, poly, j):
    y = poly_evaluation(poly, x)
    y_jitter = y + np.random.normal(-j, j, size=len(x))
    return y_jitter

degree = 2
poly = {2:2, 1:-1, 0:3} # poly_1 = '2x^2 - 1x + 3'

# degree = 3
# poly = {3:2, 2:2, 1:-1, 0:3} # poly_2 = 8x^3 + 6x^2 - 4x -5

# degree = 4
#poly = {4:1, 3:2, 2:2, 1:3, 0:5}  # poly_3 = x^4 + 2x^3 + 2x^2 + 3x + 5

np.random.seed(42)
x = np.linspace(-10, 10, 100)
#x = -2
#x = np.array([-2, 1, 0, 1, 2])


noise_level = 10

y_obs = jittery_polynomial(x, poly, noise_level)

plt.figure()
#plt.scatter(x, y_obs, label="Training data", s=20)
plt.plot(x, y_obs, 'g+', label='observed/ training data')
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data")
plt.legend()
plt.show()
# -----------------------------------------------------------------------------------


## TASK 5.2 ============================================================================================

poly = {}

for power in range(degree+1):
    poly[power] = np.random.randint(-2, 3) 

# a = -0.586719011172042    b = -0.9822667057818353 c = 1.783735697073832      
#poly = {2:-0.586719011172042, 1:-0.9822667057818353, 0:1.783735697073832 } # -0.33035598740488403 -1.111568758117079 -1.5205385306652688


print("poly_random: ", poly)


y_pred = poly_evaluation(poly, x)


plt.figure()
#plt.scatter(x, y_obs, label="Observed data", s=20)
plt.plot(x, y_obs, 'g+', label='observed/ training data')
plt.plot(x, y_pred, color="red", label="Initial prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Observed data and initial model")
plt.legend()
plt.show()

def mean_squared_error(observed, predicted):
    return np.mean((observed - predicted) ** 2)
#---------------------------------------------------------------------------------------------
#


# TASK 3 ================================================================================
#poly_gradients = {}
def calculate_gradients(x, observed, poly):
    predicted = poly_evaluation(poly, x)
    error = predicted - observed

    for power in poly:
        poly_gradients[power] = np.mean(2 * error * x**power)
        
    return poly_gradients




old_poly = poly
old_loss = mean_squared_error(y_obs, poly_evaluation(poly, x))
learning_rate = 0.00001

poly_gradients = {}
poly_gradients = calculate_gradients(x, y_obs, poly)
print("Gradients:", poly_gradients)

for power in poly_gradients:
    poly[power] = poly[power] - learning_rate * poly_gradients[power]
    # a = a - learning_rate * grad_a
    # b = b - learning_rate * grad_b
    # c = c - learning_rate * grad_c


new_loss = mean_squared_error(y_obs, poly_evaluation(poly, x))
print("Loss before one update:", old_loss)
print("Loss after one update:", new_loss)


# TASK 3.3: Plot data, original model, and once-updated model
plt.figure()
#plt.scatter(x, y_obs, label="Training data", s=20)
plt.plot(x, y_obs, 'g+', label='observed/ training data')
plt.plot(x, poly_evaluation(old_poly, x), label="Original model")
plt.plot(x, poly_evaluation(poly, x), label="After one update")
plt.xlabel("x")
plt.ylabel("y")
plt.title("One gradient descent update")
plt.legend()
plt.show()

#----------------------------------------------------------------------------------------




# TASK 4 ==========================================================================================
loss_history = []
max_iterations = 10000
tolerance = 0.001


for iteration in range(max_iterations):
    current_loss = mean_squared_error(y_obs, poly_evaluation(poly, x))
    loss_history.append(current_loss)

    poly_gradients = calculate_gradients(x, y_obs, poly)
  
    for power in poly_gradients:
        poly[power] = poly[power] - learning_rate * poly_gradients[power]
    
    
    new_loss = mean_squared_error(y_obs, poly_evaluation(poly, x))
    
    if abs(current_loss - new_loss) < tolerance:
        loss_history.append(new_loss)
        break

# TASK 4.3: Plot the training data and final predictions, and print coefficients
final_prediction = poly_evaluation(poly, x)

plt.figure()
plt.scatter(x, y_obs, label="Training data", s=20)
plt.plot(x, final_prediction, color="red", label="Final prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Training data and final model")
plt.legend()
plt.show()
#--------------------------------------------------------------------------------------------------------

# print("Final coefficients:")
# print("old_a:", old_a)
# print("a =", a)

# print("old_b:", old_b)
# print("b =", b)

# print("old_c:", old_c)
# print("c =", c)
# print("Final loss:", mean_squared_error(y_obs, final_prediction))
# print("Iterations:", epoch + 1)

print("........END")