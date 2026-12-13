

import numpy as np
import matplotlib.pyplot as plt

nsamples = 1000    # number of samples in data set
noiselevel = .01  # chance that a data point gets assigned with a reversed class than dictated by the model

x = np.random.rand(nsamples) * 1000 - 500
y = np.random.rand(nsamples) * 1000 - 500

Group = np.ones(nsamples)
for i in range(nsamples):
    if (4*x[i]-2*y[i]+.8 < 0):
        Group[i] = 1
    else:
        Group[i] = 2

# noisify the data
for i in range(nsamples):
    if np.random.rand() <= noiselevel:
        if Group[i] == 1:
            Group[i] = 2
        else:
            Group[i] = 1

y_obs = Group


Data = np.column_stack((x,y))
#Data  = np.array([[1, 2], [3 , 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20]])

# let's plot it to get a visual impression
plt.figure()
plt.scatter(x,y,c=Group)
plt.title("Figure 1. Scatter Plot 1")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()
          


## STEP 1: The Perceptron Class =============================================
# Task 1.1   Implement a perceptron:
class Perceptron:  
    def __init__(self, n_inputs, learning_rate=0.1, random=False):
        if random:
            self.weights = [np.random.uniform(-1, 1) for _ in range(n_inputs)]
            self.bias = np.random.uniform(-1, 1)
        else:
            self.weights = [1.0] * n_inputs
            self.bias = 1.0
        self.lr = learning_rate

    def sum(self, inputs):
        total = sum(w * x for w, x in zip(self.weights, inputs))
        #print(f"tottal: {total}")
        total += self.bias
        #return 1 if total >= 0 else 0
        #return self.activation(total)
        return total
    
    def activation(self, x):
        ''' Sigmoid activation function '''
        return 1 / (1 + np.exp(-x))
    
    def train(self, training_data, epochs=100):
        pass   
    
def evaluation_function(inputs):
    Outputs = []
    for input in inputs:
        total = p.sum(input)
        Outputs.append(total)
        
    
    activations = [p.activation(output) for output in Outputs]
    return activations


# Tsk 1.2 =
#   - write a group prediction function accepts perceptron's output and 
#     returns readable group prediction: 
def group_prediction(Outputs):
    predictions = []   
    for i in Outputs:
        if i < 0.5:
            predictions.append(1)
        elif i > 0.5:
            predictions.append(2)
        else:
            predictions.append(0)
    return predictions
        
 
# Task 1.3 =======================================================================================================
#   - Initialise your perceptron with random weights and a random bias term, 
#   - run the source data through it. 
#   - Use your group prediction function to compare predicted vs actual 
#   - evaluate how accurate is it.

p = Perceptron(2, random=True)

activations = evaluation_function(Data)
#activations = [p.activation(output) for output in Outputs]

y_pred = group_prediction(activations)
#print(f"Predictions: {y_pred}")

# Task 1.4 ======================================================================================================
# Plot your model's group predictions in similar fashion to the plot shown in the data 
# generation in order to get a visual impression of your model.

# plt.figure()
# plt.scatter(x,y,c=y_pred)
# plt.title("Figure 2. Scatter Plot")
# plt.xlabel("X")
# plt.ylabel("Y")
# plt.show()



## Task 2: Perceptron and Gradient Descent
# 1.	Implement a loss function using the sum of squared errors.

# 2.	Implement a model update function: 
#           - calculate gradients for perceptron's weights/bias 
#           - return a new set of weights/bias that reduces loss
#               (use a numerical approach to calculate the gradients,
#                see the notebook)

# 3.	Verify that the new model has indeed reduced loss.

# 4.	Proceed to fit your model until you're happy with it. Do so by 
#       repeating the model update over a number of iterations until it 
#       hits your choice of stop condition.

# 5.	Evaluate your final model's accuracy and plot its predictions.
def plot_points(X, y):
    admitted = X[np.argwhere(y == 1)]
    rejected = X[np.argwhere(y == 0)]
    plt.scatter(
        [s[0][0] for s in rejected],
        [s[0][1] for s in rejected],
        s=25,
        color="blue",
        edgecolor="k",
    )
    plt.scatter(
        [s[0][0] for s in admitted],
        [s[0][1] for s in admitted],
        s=25,
        color="red",
        edgecolor="k",
    )

def display(m, b, color="g--"):
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 1.05)
    x = np.arange(-10, 10, 0.1)
    plt.plot(x, m * x + b, color)


# X = np.array(Data[[0, 1]])
# Group = np.array(Data[2])

# plot_points(Data, Group)
# plt.show()

Data  = np.array([[1, 2], [3 , 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20]])
Group = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
  


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def output_formula(features, weights, bias):
    return sigmoid(np.dot(features, weights) + bias)

# TASK 2.4: Mean squared error loss
def mean_squared_error(observed, predicted):
    return np.mean((observed - predicted) ** 2)

def update_weights(x, y, weights, bias, learnrate):
    output = output_formula(x, weights, bias)
    d_error = y - output
    weights += learnrate * d_error * x
    bias += learnrate * d_error
    return weights, bias




old_weights = p.weights
old_bias = p.bias
print(f"Old weights: {old_weights} : old boias: {old_bias}")

y_pred = evaluation_function(Data)
old_loss = mean_squared_error(Group, y_pred)
print(f"Old loss: {old_loss}")

d_error = Group - y_pred
p.weights += p.lr * d_error * Data
p.bias += p.lr * d_error

y_pred = evaluation_function(Data)
new_loss = mean_squared_error(Group, y_pred)
print(f"New loss: {new_loss}")







weights, bias = update_weights(Data, Group, old_weights, old_bias, 0.01)
print(f"New weights: {weights} : new boias: {bias}")

## ## Training function
np.random.seed(44)

epochs = 100
learnrate = 0.01

y_obs = Group

def train(perceptron:p, features, targets, epochs, learnrate, graph_lines=False):
    
    errors = []
    n_records, n_features = features.shape
    last_loss = None
    weights = p.weights
    bias = p.bias
    
    
    
    return

 
 


## Time to train the algorithm!
train(p, Data, Group, epochs, learnrate, True)

































print(" --------- END OF DATA GENERATION --------- ")