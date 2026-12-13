
# Coding tasks¶
# The code below imports the required modules and defines the input data in the required shape.
# Complete it with additional code doing the following:

# - Split X and Y into training and testing partitions, with 20% of the data for testing.
# - Define a multi-layer perceptron with:
#   one hidden layer containing 2 nodes, 
#   a logistic sigmoid activation function, 
#   a stochastic gradient descent solver, 
#   a starting learning rate of 0.0001 and 
#   a batch size of 1.
#  - Fit the model to your training data
# Print out the mean accuracy of your model on the testing data.
# Plot the model's predictions on the testing data.

# we define our input features as a single multi-dimensional array by 'stacking' them into columns
# we also define our output feature, simply for the sake of convenience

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



from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

X = np.column_stack((x,y))
Y = Group

# Task 3.1 -------------------------------------------------------------------------------------
# split data into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# #X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.33, random_state=42)

print(f"X_train: {len(X_train)}")
print(f"X_test: {len(X_test)}")
print(f"y_train: {len(list(y_train))}")
print(f"y_test: {len(list(y_test))}")   


# Task 3.1 -------------------------------------------------------------------------------------
# define a new MLPClassifier
model = MLPClassifier(
    hidden_layer_sizes=(2,),
    activation="logistic",
    solver="sgd",
    learning_rate_init=0.0001,
    batch_size=1,
)

# fit the classifier to the training data
model.fit(X_train, y_train)

# print out mean accuracy of that trained model on the testing data
accuracy = model.score(X_test, y_test)
print(f"Mean Accuracy: {accuracy}")

# plot the model's predictions on the testing data
y_pred = model.predict(X_test)

plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap="coolwarm")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("MLPClassifier predictions on test data")
plt.colorbar(label="Predicted class")
plt.show()

print("................END................")