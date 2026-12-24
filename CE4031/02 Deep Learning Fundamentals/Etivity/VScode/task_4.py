
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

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


## Coding task
# Your job is to use the sklearn MLPClassifier and train a model that can predict the class as accurately as possible.

# You can play with the various options available in MLPClassifier (hidden layers, solver...).

# It is recommended that you split your data into training/testing to avoid the risk of 
# designing an overly complex model that overfits.

# You only have two initial features, let's call them 'x' and 'y'.
# These are unlikely to easily generate a good fitting model due to how the data was generated 
# in the first place. 
# You will need to either design a complex model, or do some clever feature engineering and create 
# extra features out of these two. Think of what values based on x or y or both wouldn't be naturally 
# represented through a weighted sum, enrich your source data with these extra columns, and see if 
# you can improve your classification. 
# 
# Print out your final accuracy on training/testing data and plot your model's predictions also both on training/testing data.

# Target is >95% accuracy over both sets, and in order to get the max grade of 20, you'll need to reach this with a single hidden layer.
mydata = np.genfromtxt('t4_data.csv', delimiter=',')
#plt.scatter(mydata[:,0], mydata[:,1], c=mydata[:,2])


X = mydata[:, :2]
Y = mydata[:, 2]

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)


model = MLPClassifier(
    hidden_layer_sizes=(2,),
    activation="logistic",
    solver="sgd",
    learning_rate_init=0.0001,
    batch_size=1,
)

model.fit(X_train, y_train)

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



print("............ END Task_4 ..............")