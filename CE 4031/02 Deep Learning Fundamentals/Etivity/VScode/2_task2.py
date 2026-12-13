import matplotlib.pyplot as plt
import numpy as np

nsamples = 1000
noiselevel = 0.01

x = np.random.rand(nsamples) * 1000 - 500
y = np.random.rand(nsamples) * 1000 - 500

Group = np.ones(nsamples)

for i in range(nsamples):
    if (4*x[i] -2*x[i]+0.8 < 0):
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


def predict_group(output):
    output = np.asarray(output)
    return np.where(output < 0.5, 1, np.where(output > 0.5, 2, 0))

## =======================================================================================
## =======================================================================================
def loss_function(perceptron, inputs, targets):
    errors = targets - perceptron.evaluate(inputs)
    return np.sum(errors ** 2)


def update_model(perceptron, inputs, targets, learning_rate=0.001, epsilon=0.01):
    # Estimate the gradient for each weight by changing it slightly in both directions.
    weight_gradients = np.zeros(len(perceptron.weights))
    for i in range(len(perceptron.weights)):
        old_weight = perceptron.weights[i]

        perceptron.weights[i] = old_weight + epsilon
        loss_plus = loss_function(perceptron, inputs, targets)

        perceptron.weights[i] = old_weight - epsilon
        loss_minus = loss_function(perceptron, inputs, targets)

        weight_gradients[i] = (loss_plus - loss_minus) / (2 * epsilon)
        perceptron.weights[i] = old_weight

    # Estimate the gradient for the bias in the same way.
    old_bias = perceptron.bias
    perceptron.bias = old_bias + epsilon
    loss_plus = loss_function(perceptron, inputs, targets)

    perceptron.bias = old_bias - epsilon
    loss_minus = loss_function(perceptron, inputs, targets)

    bias_gradient = (loss_plus - loss_minus) / (2 * epsilon)
    perceptron.bias = old_bias

    # Return updated parameters using gradient descent.
    new_weights = perceptron.weights - learning_rate * weight_gradients
    new_bias = perceptron.bias - learning_rate * bias_gradient
    return new_weights, new_bias




epsilon = 0.01
learning_rate = 0.01
epochs = 10000
loss_threshold = 0.000001

# Use x and y as the two input features.
# Dividing by 500 keeps the values small and makes training more stable.
X = np.column_stack((x, y)) / 500

# Group 2 is the positive class, so its target probability is 1.
actual_outputs = (Group == 2).astype(float)

# Start with random weights and bias.
perceptron = Perceptron(number_of_inputs=X.shape[1])
initial_loss = loss_function(perceptron, X, actual_outputs)
print("Loss before update:", initial_loss)

# Make one update and check that it lowered the loss.
perceptron.weights, perceptron.bias = update_model(perceptron, X, actual_outputs)
updated_loss = loss_function(perceptron, X, actual_outputs)
print("Loss after one update:", updated_loss)

# Continue updating until the loss changes very little, or 3000 updates have run.
previous_loss = updated_loss

# Gradient Descent loop
for epoch in range(epochs):
    # update the current model
    perceptron.weights, perceptron.bias = update_model(perceptron, X, actual_outputs)
    # caculate the current loss
    current_loss = loss_function(perceptron, X, actual_outputs)

    if abs(previous_loss - current_loss) < loss_threshold:
        break
    previous_loss = current_loss

print("Training updates:", epoch + 1)
print("Final loss:", current_loss)
print("Final weights:", perceptron.weights)
print("Final bias:", perceptron.bias)

# Evaluate the final predictions and accuracy.
outputs = perceptron.evaluate(X)
predicted_groups = predict_group(outputs)
accuracy = np.mean(predicted_groups == Group)
print("Final accuracy:", accuracy)

# Plot the groups predicted by the trained perceptron.
plt.scatter(x, y, c=predicted_groups)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Trained perceptron group predictions")
plt.show()





print(" ................ END .........")