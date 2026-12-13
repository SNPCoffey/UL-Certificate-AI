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


#Data = np.column_stack((x,y))

# let's plot it to get a visual impression
plt.scatter(x,y,c=Group)
## -------------------------------------------------------------------------------


# functions for implementing perceptron
def sumFunction(data, weights):
    """
    Use matrix multiplication to sum up the values.
    data includes a bias term
    """
    Z = weights @ data.T
    return(Z)

def activation(x):
    """
    returns the sigmoid function
    """
    sigmoid = 1/(1 + np.exp(-x))
    return(sigmoid)

def evaluation(data, weights):
    """
    calls the sum function and activation function to return the predicted probability based on the data and weights. 
    """
    prob = activation(sumFunction(data, weights))
    return(prob)

def group(output):
    """
    group prediction function that take output value and converts it to a more readable group prediction
    if the prob is 0.5, group is assigned to NaN
    """
    group = np.ones(output.size)
    for i in range(output.size):
        if output[i] < 0.5:
            group[i] = 1
        elif output[i] > 0.5:
            group[i] = 2
        else:
            group[i] = np.nan
    return(group)

# include bias term as a column of ones
bias =  np.ones(x.size)

# stack x, y and bias to allow for matrix multiplication
data = np.column_stack((x,y, bias))


# Initialise perceptron with random weights and a random bias term
w_x = np.random.uniform(-0.1,0.1)
w_y = np.random.uniform(-0.1,0.1)
w_b = np.random.uniform(-0.1,0.1)

weights = np.array([w_x,w_y,w_b])

print("Initial weights: ", weights)


# run the source data through it
output_pred = evaluation(data, weights)



def accuracy(predicted, observed):
    """
    compare the predicted values to the observed. 
    returns the proportion of values that were correctly predicted. 
    """
    correct_pred = np.zeros(predicted.size)
    for i in range(predicted.size):
        if predicted[i] == observed[i]:
            correct_pred[i] = 1

    accuracy = np.mean(correct_pred)
    return(accuracy)



# Use your group prediction function to compare predicted vs actual and evaluate how accurate is it
group_pred = group(output_pred)
print("Proportion of correct predictions: " , accuracy(group_pred, Group))




# Plot your model's group predictions in similar fashion to the plot shown in the data generation in order to get a visual impression of your model
plt.scatter(x,y,c=group_pred)
plt.title("Model's Group Predictions")
plt.show()


## === TASK 2 === ## === TASK 2 === ## === TASK 2 === ## === TASK 2 === ## === TASK 2 
# Implement a loss function using the sum of squared errors defined above.
def Loss(output_actual, output_pred):
    """
    Loss function using the sum of squared errors
    """
    SSE = np.sum((output_actual - output_pred)**2)
    return(SSE)



# calculate gradients for your perceptron's weights/bias
def gradients(data, weights,epsilon):


    grad = np.zeros(weights.size)
    for i in range(weights.size):

        
        w_plus_e = weights.copy()
        w_plus_e[i] = weights[i] + epsilon

        output_w_plus_epsilon = evaluation(data, w_plus_e)

        w_minus_e = weights.copy()
        w_minus_e[i] = weights[i] - epsilon

        output_w_minus_epsilon = evaluation(data, w_minus_e) 

        Loss_w_plus_epsilon = Loss(prob_Group, output_w_plus_epsilon)
        Loss_w_minus_epsilon = Loss(prob_Group, output_w_minus_epsilon)

        grad[i] = (Loss_w_plus_epsilon - Loss_w_minus_epsilon)/(2*epsilon)
 
   
    return(grad)



# Implement a model update function

def modelUpdate(data, weights, epsilon, lr):
    """
    Function calculates gradients for weights/bias and returns a new set of weights/bias that reduces loss.
    """

    grad = gradients(data, weights, epsilon)

    w_new = weights - lr * grad

    return(w_new)



# For group 1, prob  = 0, 
# For group 2, prob = 1

prob_Group = Group - 1 


print("Initial Loss: " , Loss(prob_Group , output_pred))


lr = 0.001
epsilon = 0.01


# update weights for new model
updated_weights = modelUpdate(data, weights,epsilon, lr)


# get updated predictions based on the new model
output_updated_pred = evaluation(data, updated_weights)
group_updated_pred = group(output_updated_pred)


print("Updated Model Loss: " , Loss(prob_Group , output_updated_pred))


# Proceed to fit your model until you're happy with it. 
# Do so by repeating the model update over a number of iterations until it hits your choice of stop condition.

n = 0 # loop counter
tol = 0.00000001 # tolerance for stopping condition
maxIterations = 100000 # max number of iterations allowed
modelLoss = [] # list to store loss values


# loop stops if n reaches the max number of iterations allowed or the change in loss is less than the tolerance value
while n < maxIterations:
    # calculate predicted values of y, loss and gradients based on the coeffient values
    output_pred = evaluation(data,weights)
    currentLoss = Loss(prob_Group , output_pred)
    modelLoss.append(currentLoss)

    orig_weights = weights.copy()
    weights = modelUpdate(data, weights,epsilon, lr)

    # calculate predicted values of y, loss and gradients based on the updated coeffient values
    new_output_pred = evaluation(data,weights)
    newLoss = Loss(prob_Group , new_output_pred)

    # if the change in loss is less than the tolerance then exit loop
    # if loss increases then exit loop

    change = currentLoss - newLoss

    if change < 0:
        # model got worse, use orig_weights
        weights = orig_weights
        break  
    if change < tol:
        break  

    #update loop counter
    n = n+1

# final models predictions and loss

output_pred = evaluation(data,weights)
modelLoss.append(Loss(prob_Group , output_pred))
group_pred = group(output_pred)



# Evaluate your final model's accuracy and plot its predictions.
print("Final Model's Proportion of correct predictions: " , accuracy(group_pred, Group))



plt.scatter(x,y,c=group_pred)
plt.title("Final Model's Group Predictions")
plt.show()

plt.plot(modelLoss)
plt.title("Model Loss over Iterations \n Total number of iterations = " + str(n))
plt.show()



## ===- TASK 3 === ===- TASK 3 === ===- TASK 3 === ===- TASK 3 === ===- TASK 3 ======- TASK 3 === ===- TASK 3 ===
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# we define our input features as a single multi-dimensional array by 'stacking' them into columns
X = np.column_stack((x,y))
# we also define our output feature, simply for the sake of convenience
Y = Group

# split data into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2)

# define a new MLPClassifier
clf = MLPClassifier( hidden_layer_sizes=[2], activation='logistic',solver='sgd',learning_rate_init=0.0001, batch_size=1)

# fit the classifier to the training data
clf.fit(X_train, y_train)

# print out mean accuracy of that trained model on the testing data
print("Mean Accuracy: " , clf.score(X_test, y_test))

# plot the model's predictions on the testing data

output_pred = clf.predict(X_test)


plt.scatter(X_test[:,0], X_test[:,1], c=output_pred)
plt.title("Model's predictions on the testing data")
plt.show()


feateng_nsamples = 1000

feateng_x = np.random.rand(feateng_nsamples) * 20 - 10
feateng_y = np.random.rand(feateng_nsamples) * 20 - 10

feateng_group = np.ones(feateng_nsamples)

for i in range(feateng_nsamples):
    if ( 0.6*np.cos(feateng_x[i]) - 0.4*np.cos(feateng_y[i]) - .3 < 0):
        feateng_group[i] = 1
    else:
        feateng_group[i] = 2
        
feateng_data = np.column_stack((feateng_x, feateng_y, feateng_group))
plt.scatter(feateng_x, feateng_y, c=feateng_group)


feateng_cosx = np.cos(feateng_x)
feateng_cosy = np.cos(feateng_y)
feateng_data = np.column_stack((feateng_x, feateng_y, feateng_cosx, feateng_cosy, feateng_group))



mydata = np.genfromtxt('t4_data.csv', delimiter=',')
plt.scatter(mydata[:,0], mydata[:,1], c=mydata[:,2])



print(" .................... END ................")