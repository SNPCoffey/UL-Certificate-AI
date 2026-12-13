#!/usr/bin/env python
# coding: utf-8

# # Example of Filter operation

# In[ ]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras import backend as K
import numpy as np


# ### Model
# Here we are creating a simple network with one convolutional layer. 
# The bias has been removed so there are only 9 weights corresponding to the single filter.
# We are setting a optimizer and loss but the refinement is unimportant, what we are looking 
# for is the oprtation of the filter on the image.

# In[ ]:


model = Sequential()
model.add(Conv2D(1,(3,3),input_shape=(5,5,1),strides=(1,1),activation='linear',use_bias=False))
model.compile(optimizer='adam',loss='mse')
model.summary()


# ### Data
# Here we are creating a single observation image with a single target.

# In[ ]:


img = np.ones((1,5,5,1))
y = np.ones((1,3,3,1))
print(img)


# In[ ]:


model.fit(img,y,epochs=1,batch_size=1)
y_pred = model.predict(img)


# ### Results 
# Here we are printing the prediction from the model. Since the model is a single layer 
# with a single filter, the output is the feature map.
# Next we are printing the filter weights, all 9 of them.
# You can see that the feature map has the same value in each pixel. Since the input 
# image had 1 for all its pixels, the feature map should have the sum of the filter weights. 
# The final number is the sum of the filter weights.
# So you can see that the filter operates like a cross-correlation.

# In[ ]:


print(y_pred)
print(model.layers[0].get_weights())
print(np.sum(model.layers[0].get_weights()))


# ### Even filter
# This example uses an even filter (2x2). Despite not having a central pixel in the filter, 
# the feature map is calculated in the same way as the odd filter above. 

# In[ ]:


model1 = Sequential()
model1.add(Conv2D(1,(2,2),input_shape=(5,5,1),strides=(1,1),activation='linear',use_bias=False))
model1.compile(optimizer='adam',loss='mse')
model1.summary()


# In[ ]:


y1 = np.ones((1,4,4,1))
model1.fit(img,y1,batch_size=1,epochs=1)
y_pred1 = model1.predict(img)


# In[ ]:


print(y_pred1)
print(model1.layers[0].get_weights())
print(np.sum(model1.layers[0].get_weights()))


# In[ ]:



print(".......END ................")
finish = True
