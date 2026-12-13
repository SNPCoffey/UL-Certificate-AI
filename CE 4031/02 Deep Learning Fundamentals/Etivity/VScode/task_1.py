
# Task 1: Perceptron
# 1.1   Implement a perceptron:
#                           - a set of weights equal to the number of inputs
#                           - a bias term.
#                           - a sum function.
#                           - evaluation function that takes a numpy array of input features and returns a single output value between 0 and 1,                         
#                               When given anumpy arrays of input features, an evaluation function 
#                               should be able to calculate a numpy array of outputs between 0 and 1, 
#                               which we will later fit (in Task 2) to the probability that the input(s) are from Group 2.
#                               The activation function doesn't have to be a modular part of the definition 
#                               of the perceptron: it can simply be hard coded as part of the evaluation 
#                               function if you want


# Tsk 1.2 -------------------------------------------------------------------------------------
# write a group prediction function that takes your perceptron's output value and 
# converts it to a more readable group prediction: 
# it should 
#           return 1 
#                   if 𝑜𝑢𝑡𝑝𝑢𝑡<.5, 
#           return 2 
#                   if 𝑜𝑢𝑡𝑝𝑢𝑡>.5 
#           return 0
#                   if 𝑜𝑢𝑡𝑝𝑢𝑡=.5 
# (if it's a 50/50, it effectively has no idea).


# Task 1.3
# Initialise your perceptron with random weights and a random bias term, run 
# the source data through it. Use your group prediction function to compare predicted vs 
# actual and evaluate how accurate i
# s it.


# Task 1.4
# Plot your model's group predictions in similar fashion to the plot shown in the data 
# generation in order to get a visual impression of your model.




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

# let's plot it to get a visual impression
plt.figure()
plt.scatter(x,y,c=Group)
plt.title("Figure 1. Scatter Plot 1")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()
          

## STEP 1: The Perceptron Class =============================================
# Task 1.1   Implement a perceptron:
#                           - a set of weights equal to the number of inputs
#                           - a bias term.
#                           - a sum function.
#                           - evaluation function that takes a numpy array of input features and returns a single output value between 0 and 1,                         
#                           - activation function that takes a single input value and returns a single output value between 0 and 1, 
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
    
    
def evaluate(inputs):
    Outputs = []
    for input in inputs:
        total = p.sum(input)
        Outputs.append(total)
        
    
    activations = [p.activation(output) for output in Outputs]
    return activations

# TESTS
# Check the output shape and range. Evaluate a few inputs and confirm you get one probability per observation, all between 0 and 1:
perceptron = Perceptron(2, random=True)
outputs = perceptron.evaluate(Data)
print(outputs.shape)  # expect (nsamples,)
print(outputs.min(), outputs.max())  # both should be between 0 and 1






# Tsk 1.2 ======================================================================================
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
# 

p = Perceptron(2, random=True)


activations = evaluation_function(Data)
#activations = [p.activation(output) for output in Outputs]


y_pred = group_prediction(activations)
print(f"Predictions: {y_pred}")





# Task 1.4 ======================================================================================================
# Plot your model's group predictions in similar fashion to the plot shown in the data 
# generation in order to get a visual impression of your model.

plt.figure()
plt.scatter(x,y,c=y_pred)
plt.title("Figure 2. Scatter Plot")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()




print(" --------- END OF DATA GENERATION --------- ")