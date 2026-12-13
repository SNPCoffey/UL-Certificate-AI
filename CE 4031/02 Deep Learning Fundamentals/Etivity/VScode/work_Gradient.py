import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Some helper functions for plotting and drawing lines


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




## IMPORT/GENERATEE DATA ============================================================
# Reading and plotting the data -
data = pd.read_csv("data.csv", header=None)
print(f"Data shape: {data.shape}")  # (rows, columns)
print(f"data.ndim: {data.ndim}")  # number of dimensions (usually 2 for a DataFrame)
print(f"len(data): {len(data)}")  # number of rows

X = np.array(data[[0, 1]])
y = np.array(data[2])

X  = np.array([[1, 2], [3 , 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20]])
y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])


nsamples = 1000    # number of samples in data set
noiselevel = .01  # chance that a data point gets assigned with a reversed class than dictated by the model

x = np.random.rand(nsamples) * 1000 - 500
y = np.random.rand(nsamples) * 1000 - 500
## ---------------------------------------------------------------------------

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


X = np.column_stack((x,y))
y = Group
# ------------------------------------------------------------------------------------





## TODO: Implementing the basic functions
# Activation (sigmoid) function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def output_formula(features, weights, bias):
    return sigmoid(np.dot(features, weights) + bias)


# def loss_function(y, output):
#     return -y * np.log(output) - (1 - y) * np.log(1 - output)
# TASK 2.4: Mean squared error loss
def loss_function(observed, predicted):
    return (observed - predicted) ** 2


def update_weights(x, y, weights, bias, learnrate):
    output = output_formula(x, weights, bias)
    d_error = y - output
    weights += learnrate * d_error * x
    bias += learnrate * d_error
    return weights, bias


## ## Training function
np.random.seed(44)

epochs = 100
learnrate = 0.01


def train(features, targets, epochs, learnrate, graph_lines=False):

    errors = []
    n_records, n_features = features.shape
    last_loss = None
    weights = np.random.normal(scale=1 / n_features**0.5, size=n_features)
    bias = 0
    for e in range(epochs):
        del_w = np.zeros(weights.shape)
        for x, y in zip(features, targets):
            weights, bias = update_weights(x, y, weights, bias, learnrate)

        # Printing out the log-loss error on the training set
        out = output_formula(features, weights, bias)
        loss = np.mean(loss_function(targets, out))
        errors.append(loss)
        if e % (epochs / 10) == 0:
            print("\n========== Epoch", e, "==========")
            if last_loss and last_loss < loss:
                print("Train loss: ", loss, "  WARNING - Loss Increasing")
            else:
                print("Train loss: ", loss)
            last_loss = loss

            # Converting the output (float) to boolean as it is a binary classification
            # e.g. 0.95 --> True (= 1), 0.31 --> False (= 0)
            predictions = out > 0.5

            accuracy = np.mean(predictions == targets)
            print("Accuracy: ", accuracy)
        if graph_lines and e % (epochs / 100) == 0:
            display(-weights[0] / weights[1], -bias / weights[1])


        # Plotting the solution boundary
        plt.title("Solution boundary")
        display(-weights[0] / weights[1], -bias / weights[1], "black")

        # Plotting the data
        plot_points(features, targets)
        plt.show()

        # Plotting the error
        plt.title("Error Plot")
        plt.xlabel("Number of epochs")
        plt.ylabel("Error")
        plt.plot(errors)
        plt.show()



## Time to train the algorithm!
train(X, y, epochs, learnrate, True)


print("..........END OF TRAINING..........")