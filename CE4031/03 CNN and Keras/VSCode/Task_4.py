import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import imageio
#import imageio.v2 as imageio
import PIL  # actually from the 'pillow' package

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Rescaling

from tensorflow.keras.utils import image_dataset_from_directory, load_img

import tensorflow as tf
print(tf.__version__)

# ### Coding Tasks

# The following cells contain incomplete Keras code where you will need to complete the 
# '???' sections to get your model defined and trained. Follow the instructions above 
# each cell and complete the code. You will need to consult the Keras documentation. 
# A good starting point would be the [Sequential model guide](https://www.tensorflow.org/api_docs/python/tf/keras/Sequential), 
# nd the [Image classification page](https://www.tensorflow.org/tutorials/images/classification).


 # define network topology
net = Sequential()

net.add(Input(shape=(64, 64, 3)))
net.add(Rescaling(1.0 / 255))
net.add(Conv2D(32, kernel_size=(3, 3), activation='relu'))
net.add(MaxPooling2D(pool_size=(2, 2), strides=2))
net.add(Flatten())
net.add(Dense(128, activation='relu'))
net.add(Dense(1, activation='sigmoid'))

net.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']) 

net.summary()

training_set = image_dataset_from_directory('data/catdog/training_set',
                                                 image_size=(64, 64),
                                                 batch_size=32)

test_set = image_dataset_from_directory('data/catdog/test_set',
                                            image_size=(64, 64),
                                            batch_size=32)

hist = net.fit(training_set, epochs=50, validation_data=test_set)






plt.plot(hist.history['loss'],c='r')
plt.plot(hist.history['val_loss'],c='b')
plt.show()

plt.plot(hist.history['accuracy'],c='r')
plt.plot(hist.history['val_accuracy'],c='b')
plt.show()



print(".....END .............")

finsh = True