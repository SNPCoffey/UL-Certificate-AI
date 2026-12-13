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


# Data = np.column_stack((x,y))

# let's plot it to get a visual impression
plt.scatter(x,y,c=Group)
plt.show()
################################################################################################


class Perceptron:
    def __init__(self, Data, weight, bias):
        """Class for Perceptron

        Args:
            Data (np Array): Input for features in simple words, x & y values
            weight (np Array): Weights based on features
            bias (in/float): Bias to be applied to the perceptron
        """
        self.counts, self.features = Data.shape #The number of features is derived from the dataset.
        self.Data = Data
        self.bias = bias
        #Instead of creating a summation function I've included that as a property of the class below
        self.weight = weight #Need to use this in the class for gradient
        

        self.sum = np.dot(Data, weight) + bias #using a dot product
        #Overflow error:
        #Solution picked up from Forum post by Ipsita & response from Adam concluding with a suggestion to use np.clip

        clipped_sum = np.clip(self.sum, -500, 500) 

        self.activation = 1 / (1 + np.exp(-clipped_sum))
        
         
    def predict(self):
        prediction = [None] * self.counts
        for i in range(self.counts):
                if self.activation[i] == 0.5:
                    prediction[i] = 0
                elif self.activation[i] > 0.5:
                    prediction[i] = 2
                else:
                    prediction[i] = 1
        return prediction


#Calculation of Accuracy
#Accuracy = No. of correct predictions / no. of predictions
    def Calculate_Accuracy(self,actual_predictions):
        """Calculates Accuracy of the model
            Accuracy = No. of correct predictions / no. of predictions

        Args:
            actual_predictions (np Array): Example - Group Predictions

        Returns:
            int/float: value
        """
        return np.mean(self.predict() == actual_predictions)
    
        
    def calculate_loss(self,original_output):
        """Calculates loss of output at the Perceptron Activation

        Args:
            original_output (NP Array): An array  of Original Values to compare

        Returns:
            int/float: Squared loss
        """
        
        #loss = self.predict() - original_output
        #This program was failing as the self.predict was returning 1 or 2 as an discrete int and the loss when adding/deducting epsilon was coming out as 0.
        continuous_pred  = self.activation + 1 #we'll call 0 as group 1 and 1 as group 2
        loss = np.sum((continuous_pred-original_output)**2)
        #loss = np.sum(loss**2)
        return loss
############################################################################################

#Checking Output of class
Data = np.column_stack((x,y)) #make the original dataset as a data input
counts, features = Data.shape #get the shape to create list of random weights

#Based on the iterations and recommendations from the book Deep learning, setting the initial random variables to a very small
#number to avoid overflow warnings.

weight = np.random.rand(features)*.01 #list of random weights to multiply x & y values in data
bias = np.random.rand()*0.01 #random bais value

p = Perceptron(Data,weight,bias) #This is the perceptron generated with random variables.
#######################################################################################################


#Printing outputs for Task 1
print(f"Random Weights are: {weight}")
print(f"Random bias is: {bias}")
print("-"*80)
print("Plot for Predicted Values of the Perceptron is as follows:")
plt.scatter(x,y,c=p.predict())
plt.title("Predictions of Perceptron with Random Weights & Biases")
plt.show()

print("-"*80)
print(f"Accuracy of the model is: {p.Calculate_Accuracy(Group):.2%}")

print("\n","*"*10, "This completes task 1", "*"*10)
############################################################################################

p.calculate_loss(Group)

'''It'll be better to create a class of gradient as we have to calculate 2 different losses, we can use the same
values from the perceptron class and define a function to create updated weight'''
class Gradient:
    def __init__(self, perceptron, epsilon,lr, actual_output):
        #actual_output = Group
        self.perceptron = perceptron
        self.weight_ep_add = self.perceptron.weight+epsilon
        self.weight_ep_sub = self.perceptron.weight-epsilon
        self.actual_output = actual_output
        self.epsilon = epsilon
        self.lr = lr

    
    
    def calculate_weight_gradient(self):
         #We'll use the same technique as done for Etivity1 in CE4031 only adapt it for current use and implement class
         #find the number of coefficients of the variables i.e the weights
        count_weights = self.perceptron.features
         #create an array equal to the counts and fill them up
        grad_w = np.zeros(count_weights)
        for j in range(count_weights):

            #create copies of perceptron weight for weight + epsilon and weight -epsilon
            w_plus = self.perceptron.weight.copy()
            w_minus = self.perceptron.weight.copy()

            #add epsilon to the array, change only 0 or 1 indexed value in the above created weight copies
            w_plus[j] += self.epsilon 
            w_minus[j] -= self.epsilon

            #Create temporary perceptrons to calculate the losses needed to calculate the gradient
            p_plus = Perceptron(self.perceptron.Data,w_plus,self.perceptron.bias) # This perceptron is created with only the jth term in the weight array modified rest all the items are same.
            p_minus = Perceptron(self.perceptron.Data,w_minus,self.perceptron.bias) # This perceptron is created with only the jth term in the weight array modified rest all the items are same.

            #calculate Loss
            loss_plus = p_plus.calculate_loss(self.actual_output)
            loss_minus = p_minus.calculate_loss(self.actual_output)

            #Implement the gradient equation for jth index in the weight array
            grad_w[j] = (loss_plus - loss_minus) / (2* self.epsilon)

        return grad_w

    def calculate_bias_gradient(self): #same as above.
        b_plus = self.perceptron.bias + self.epsilon
        b_minus = self.perceptron.bias - self.epsilon

        #Create temporary change perpetron where only the bias changes keeping others the same.
        p_plus = Perceptron(self.perceptron.Data,self.perceptron.weight,b_plus) 
        p_minus = Perceptron(self.perceptron.Data,self.perceptron.weight,b_minus) 

        #Compute loss
        loss_plus = p_plus.calculate_loss(self.actual_output)
        loss_minus = p_minus.calculate_loss(self.actual_output)

        grad_b = (loss_plus - loss_minus) / (2* self.epsilon)

        return grad_b
              

        #To calculate losses we'll create a dummy perceptron that'll take all inputs from the original
    def updated_weight_perceptron(self, weight):
        p_weight_updated = Perceptron(self.perceptron.Data,weight,self.perceptron.bias)
        return p_weight_updated


    def calculate_updated_weights(self):
        w_new = self.perceptron.weight - self.lr * self.calculate_weight_gradient()
        return w_new
    def calculate_updated_bias(self):
        b_new = self.perceptron.bias - self.lr * self.calculate_bias_gradient()
        return b_new
################################################################################################

g = Gradient(p, epsilon=0.001, lr=0.0001, actual_output=Group)

print("Weight gradients:", g.calculate_weight_gradient())
print("Bias gradient   :", g.calculate_bias_gradient())

w_new = g.calculate_updated_weights()
b_new = g.calculate_updated_bias()

print("New weights     :", w_new)
print("New bias        :", b_new)

p_new = Perceptron(Data,w_new,b_new)
#Printing outputs for Task 1
print(f"Updated Weights are: {w_new}")
print(f"Updated bias is: {b_new}")
print("-"*80)
print("Plot for Predicted Values of the Perceptron is as follows:")
plt.scatter(x,y,c=p_new.predict())
plt.title("Predictions of Perceptron with Updated Weights & Biases")
plt.show()

print("-"*80)
print(f"Accuracy of the model is: {p_new.Calculate_Accuracy(Group):.2%}")

print("\n","*"*10, "This completes task 2.1", "*"*10)
########################################################################################

#Loop the Data
#This is almost similar to what was done in Etivity1 CE4031

iterations = 1000
loss_list = []
p_current = p
prev_loss = p_current.calculate_loss(Group)
change_in_loss = 0.0009
reached_target = False #boolean switch to toggle off the printing threshold change_in_loss is achieved

for i in range(iterations):
    g = Gradient(p_current,0.001,0.0001,Group)
    w_new = g.calculate_updated_weights()
    b_new = g.calculate_updated_bias()        
    p_current = Perceptron(Data,w_new,b_new)
    current_loss = p_current.calculate_loss(Group)
    loss_list.append(current_loss)
    if not reached_target:
        if abs(prev_loss - current_loss) <change_in_loss:
            print(f"Target achieved at iteration : {i}, {prev_loss - current_loss}")
            reached_target = True #boolean switch toggle to print cancel off the if branching.
    prev_loss = current_loss
p_new = p_current


#Printing outputs for Task 1
print(f"Random Weights are: {p_new.weight}")
print(f"Random bias is: {p_new.bias}")
print("-"*80)
print("Plot for Predicted Values of the Perceptron is as follows:")
plt.scatter(x,y,c=p_new.predict())
plt.title("Predictions of Perceptron with Updated Weights & Biases")
plt.show()

print("-"*80)
print(f"Accuracy of the model is: {p_new.Calculate_Accuracy(Group):.2%}")

#Plotting the drop in difference of Loss
plt.plot(loss_list)
plt.title("Loss vs. Iterations")
plt.xlabel("Iteration")
plt.ylabel("Loss (Sum of Squared Errors)")
plt.grid(True)
plt.show()

print("\n","*"*10, "This completes task 2.2 (fully)", "*"*10)












print(" ....................... END")























