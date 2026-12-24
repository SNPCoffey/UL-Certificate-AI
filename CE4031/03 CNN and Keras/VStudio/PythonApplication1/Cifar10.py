#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from tensorflow.keras.datasets import cifar10
import numpy as np

# Load the CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()


# In[ ]:


print(x_train.shape)
print(y_train.shape)
print(y_train[0:10,])
print(x_train[0,:,:,0])

test = x_train[0,:,:,0]
print(test.shape)
# In[ ]:


from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder(sparse_output=False)
xx = encoder.fit_transform(y_train)
train_labels_onehot = xx.astype(np.int64)
xx = encoder.transform(y_test)
test_labels_onehot =xx.astype(np.int64)
print(train_labels_onehot.shape)
test_labels_onehot


# In[ ]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Dropout, Flatten, Rescaling

model = Sequential()
model.add(Rescaling(1.0/255.0,input_shape=(32,32,3)))
model.add(Conv2D(32,(3,3), padding='same', activation='relu'))
model.add(Conv2D(32,(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))

model.add(Conv2D(64,(3,3), padding='same', activation='relu'))
model.add(Conv2D(64,(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))

model.add(Conv2D(64,(3,3), padding='same', activation='relu'))
model.add(Conv2D(64,(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dense(512,activation='relu', input_shape=(None,256)))
model.add(Dropout(0.5))
model.add(Dense(10,activation='softmax'))

model.summary()


# In[ ]:


batch_size = 256
epochs = 10 ##100
model.compile(optimizer='rmsprop',loss='CategoricalCrossentropy',metrics=['accuracy'])


# In[ ]:


history = model.fit(x_train,train_labels_onehot,batch_size=batch_size,verbose=1,
          epochs=epochs,validation_data=(x_test,test_labels_onehot))


# In[ ]:


model.evaluate(x_test, test_labels_onehot)


# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=[8,6])
plt.plot(history.history['loss'],'r',linewidth=3.0)
plt.plot(history.history['val_loss'],'b',linewidth=3.0)
plt.legend(['Training Loss','Validation Loss'],fontsize=14)
plt.xlabel('Epochs',fontsize=16)
plt.ylabel('Loss',fontsize=16)
plt.title('Loss Curves',fontsize=16)
plt.savefig('cifar_loss.png')

plt.figure(figsize=[8,6])
plt.plot(history.history['accuracy'],'r',linewidth=3.0)
plt.plot(history.history['val_accuracy'],'b',linewidth=3.0)
plt.legend(['Training Accuracy','Validation Accuracy'],fontsize=14)
plt.xlabel('Epochs',fontsize=16)
plt.ylabel('Accuracy',fontsize=16)
plt.title('Accuracy Curves',fontsize=16)
plt.savefig('cifar_acc.png')


# In[ ]:


from tensorflow.keras.layers import RandomRotation, RandomFlip, RandomZoom, RandomTranslation

model1 = Sequential()

model1.add(Rescaling(1.0/255.0,input_shape=(32,32,3)))
model1.add(RandomRotation(0.03))
model1.add(RandomFlip(mode="horizontal"))
model1.add(RandomZoom(0.1,0.1,fill_mode="nearest"))
model1.add(RandomTranslation(0.1,0.1,fill_mode="nearest"))
model1.add(Conv2D(32,(3,3), padding='same', activation='relu'))
model1.add(Conv2D(32,(3,3), activation='relu'))
model1.add(MaxPooling2D(pool_size=(2,2)))
model1.add(Dropout(0.25))

model1.add(Conv2D(64,(3,3), padding='same', activation='relu'))
model1.add(Conv2D(64,(3,3), activation='relu'))
model1.add(MaxPooling2D(pool_size=(2,2)))
model1.add(Dropout(0.25))

model1.add(Conv2D(64,(3,3), padding='same', activation='relu'))
model1.add(Conv2D(64,(3,3), activation='relu'))
model1.add(MaxPooling2D(pool_size=(2,2)))
model1.add(Dropout(0.25))

model1.add(Flatten())
model1.add(Dense(512,activation='relu', input_shape=(None,256)))
model1.add(Dropout(0.5))
model1.add(Dense(10,activation='softmax'))

model1.summary()


# In[ ]:


batch_size = 256
epochs = 10 #100
model1.compile(optimizer='rmsprop',loss='CategoricalCrossentropy',metrics=['accuracy'])


# In[ ]:


history2 = model1.fit(x_train,train_labels_onehot,batch_size=batch_size,verbose=1,
          epochs=epochs,validation_data=(x_test,test_labels_onehot))


# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=[8,6])
plt.plot(history2.history['loss'],'r',linewidth=3.0)
plt.plot(history2.history['val_loss'],'b',linewidth=3.0)
plt.legend(['Training Loss','Validation Loss'],fontsize=14)
plt.xlabel('Epochs',fontsize=16)
plt.ylabel('Loss',fontsize=16)
plt.title('Loss Curves',fontsize=16)
plt.savefig('cifar_loss_aug.png')

plt.figure(figsize=[8,6])
plt.plot(history2.history['accuracy'],'r',linewidth=3.0)
plt.plot(history2.history['val_accuracy'],'b',linewidth=3.0)
plt.legend(['Training Accuracy','Validation Accuracy'],fontsize=14)
plt.xlabel('Epochs',fontsize=16)
plt.ylabel('Accuracy',fontsize=16)
plt.title('Accuracy Curves',fontsize=16)
plt.savefig('cifar_acc_aug.png')


# In[ ]:



print(".........END >>>>>>>>>>>>>>>>>")
finish = True
