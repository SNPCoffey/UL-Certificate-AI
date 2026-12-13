# Generate the source data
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


# let's plot it to get a visual impression
plt.scatter(x,y,c=Group)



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


## Tsskk 1.1
# Define a perceptron class which accepts 
#   - number of inputs/features
#   - array of perceptron weights and a bias term - defaults to random values between 0 and 1 for the weights
#   - a bias value - defaults to random value between 0 and 1
#   - a learning rate - defaults to 0.01
#   - a randome term which decides if the perceptron inititaes with supplied weights, or random variables by default   
class Perceptron:
    def __init__(self, number_of_inputs, weights=None, bias=0, learning_rate=0.1, random=True):
        # define radnom weights as per number of inputs
        if random:
            self.weights = np.random.randn(number_of_inputs) * 0.01
            self.bias = np.random.randn() * 0.01
        else:
        # else use assigned values for weights and bias
            self.weights = np.asarray(
                weights if weights is not None else np.zeros(number_of_inputs),
                dtype=float,
            )
            self.bias = bias

        self.lr = learning_rate

    # summation function which returns the sum of all dot products of weights and inputs, plus the bias
    def sum(self, inputs):
        return np.dot(inputs, self.weights) + self.bias

    # evalute the final perceptron output, using a sigmoid activation function
    def evaluate(self, inputs):
        total = self.sum(inputs)
        return 1 / (1 + np.exp(-total))


# Test the Perceptron class with known parameters
weights = np.array([2.0, -1.0])
inputs = np.array([
    [1.0, 2.0],
    [3.0, 1.0]
])

# instantiate a peerceptron with 2 inputs and  kown weights and bias terms
perceptron = Perceptron(
    number_of_inputs=2,
    weights=weights,
    bias=0.5,
    random=False,
)

# Expected weighted sums:
# [1*2 + 2*(-1) + 0.5, 3*2 + 1*(-1) + 0.5] = [0.5, 5.5]
expected_sums = np.array([0.5, 5.5])
actual_sums = perceptron.sum(inputs)

# Expected sigmoid outputs
expected_outputs = 1 / (1 + np.exp(-expected_sums))
actual_outputs = perceptron.evaluate(inputs)

# assertions to check that the values the perceptron class produced are close to the expected value
assert np.allclose(actual_sums, expected_sums), "Sums did not match"
assert np.allclose(actual_outputs, expected_outputs), "Activation outputs did not match"
# check the perceptron outputs has exactly one dimension and contains two elements:
assert actual_outputs.shape == (2,), "unexpetd output shape"
# check that the sigmoid outputs are between 0 and 1
assert np.all((actual_outputs >= 0) & (actual_outputs <= 1)), " outputs not within 0 and 1"

print("Perceptron class tests passed")


# =---------------------------------------------






def predict_group(output):
    output = np.asarray(output)
    return np.where(output < 0.5, 1, np.where(output > 0.5, 2, 0))

print(predict_group(np.array([0.2, 0.5, 0.8])))  # [1 0 2]


# Put x and y together as two input features for each observation.
X = np.column_stack((x, y))

# Create a perceptron with one weight for x and one for y.
perceptron = Perceptron(number_of_inputs=X.shape[1])

# Evaluate the source data and turn probabilities into group predictions.
outputs = perceptron.evaluate(X)
predicted_groups = predict_group(outputs)

# Compare predictions with the actual groups.
accuracy = np.mean(predicted_groups == Group)
print("Random weights:", perceptron.weights)
print("Random bias:", perceptron.bias)
print("Accuracy:", accuracy)

# Plot the groups predicted by this initial, untrained perceptron.
plt.scatter(x, y, c=predicted_groups)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Perceptron group predictions (random initial weights)")
plt.show()


print(".......... END OF FILE work_Gradient.py ..........")








