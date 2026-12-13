import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import imageio
#import imageio.v2 as imageio
import PIL  # actually from the 'pillow' package

from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import BatchNormalization, Input
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Rescaling

from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom, RandomTranslation
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import Activation

from tensorflow.keras.utils import image_dataset_from_directory, load_img

import tensorflow as tf
print(tf.__version__)

# ### Coding Tasks

# The following cells contain incomplete Keras code where you will need to complete the 
# '???' sections to get your model defined and trained. Follow the instructions above 
# each cell and complete the code. You will need to consult the Keras documentation. 
# A good starting point would be the [Sequential model guide](https://www.tensorflow.org/api_docs/python/tf/keras/Sequential), 
# nd the [Image classification page](https://www.tensorflow.org/tutorials/images/classification).


 # define network topology for NET_1 - added DATA AUGMENTATION ONLY -----------------------------------------
net_1 = Sequential()
# Data Preprocessing and input
net_1.add(Input(shape=(64, 64, 3)))
net_1.add(Rescaling(1.0 / 255))
# Data Augmentation
net_1.add(RandomRotation(0.03))
net_1.add(RandomFlip(mode="horizontal"))
net_1.add(RandomZoom(0.1,0.1,fill_mode="nearest"))
net_1.add(RandomTranslation(0.1,0.1,fill_mode="nearest"))
# Data layers
net_1.add(Conv2D(32, kernel_size=(3, 3), activation='relu')) 
net_1.add(MaxPooling2D(pool_size=(2, 2), strides=2))
# Output layers
net_1.add(Flatten())
net_1.add(Dense(128, activation='relu'))
net_1.add(Dense(1, activation='sigmoid'))
#--------------------------------------------------------------------------------------------------------------

 # define network topology for NET_1 - DROPOUT LAYER ADDED -----------------------------------------
net_2 = Sequential()
# Data Preprocessing and input
net_2.add(Input(shape=(64, 64, 3)))
net_2.add(Rescaling(1.0 / 255))
# Data Augmentation
net_2.add(RandomRotation(0.03)) #RandomRotation layer added to augment the data by randomly rotating the images by 3%
net_2.add(RandomFlip(mode="horizontal")) # RandomFlip layer added to augment the data by randomly flipping the images horizontally
net_2.add(RandomZoom(0.1,0.1,fill_mode="nearest")) #RandomZoom layer added to augment the data by randomly zooming the images by 10%
net_2.add(RandomTranslation(0.1,0.1,fill_mode="nearest")) #RandomTranslation layer added to augment the data by randomly translating the images by 10%

# Data layers
net_2.add(Conv2D(32, kernel_size=(3, 3), activation='relu')) 
net_2.add(MaxPooling2D(pool_size=(2, 2), strides=2))
net_2.add(Dropout(0.3))  # Dropout layer added to reduce overfitting

net_2.add(Conv2D(64, kernel_size=(3, 3), activation="relu"))
net_2.add(MaxPooling2D(pool_size=(2, 2), strides=2))
net_2.add(Dropout(0.3))

net_2.add(Conv2D(128, kernel_size=(3, 3), activation="relu"))
net_2.add(MaxPooling2D(pool_size=(2, 2), strides=2))
net_2.add(Dropout(0.3))

# Output layers
net_2.add(Flatten())
net_2.add(Dense(128, activation='relu'))
net_2.add(Dense(1, activation='sigmoid'))
#--------------------------------------------------------------------------------------------------------------

# complete net
net = net_1

net.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']) 



# Genete training and test sets from the images in the data/catdog directory
training_set = image_dataset_from_directory('data/catdog/training_set',
                                                 image_size=(64, 64),
                                                 batch_size=32)

test_set = image_dataset_from_directory('data/catdog/test_set',
                                            image_size=(64, 64),
                                            batch_size=32)

hist = net.fit(training_set, epochs=5, validation_data=test_set)



# Ploit the training and validation loss and accuracy curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(hist.history["loss"], c="r", label="Training loss")
axes[0].plot(hist.history["val_loss"], c="b", label="Validation loss")
axes[0].set_title("Training and Validation Loss")
axes[0].legend()

axes[1].plot(hist.history["accuracy"], c="r", label="Training accuracy")
axes[1].plot(hist.history["val_accuracy"], c="b", label="Validation accuracy")
axes[1].set_title("Training and Validation Accuracy")
axes[1].legend()

plt.tight_layout()
plt.show()

# =================================================================================================
# ===============================================================================================

training_set = image_dataset_from_directory("data/catdog/training_set",
                                            image_size=(64, 64),
                                            batch_size=32,
                                            validation_split=0.2,
                                            subset="training",
                                            seed=123)

validation_set = image_dataset_from_directory("data/catdog/training_set",
                                              image_size=(64, 64),
                                              batch_size=32,
                                              validation_split=0.2,
                                              subset="validation",
                                              seed=123)


test_set = image_dataset_from_directory("data/catdog/test_set",
                                        image_size=(64, 64),
                                        batch_size=32,
                                        shuffle=False)

hist = net.fit(training_set, epochs=50,validation_data=validation_set)

test_loss, test_accuracy = net.evaluate(test_set)
print(f"Test accuracy: {test_accuracy:.1%}")

















# def classifyimage(imagepath,model):
#     test_image = load_img(imagepath, target_size = (64, 64))
#     test_image = np.expand_dims(test_image, axis = 0)
#     result = model.predict(test_image)          
#     if result[0][0] > 0.5:
#         prediction = 'dog'
#     else:
#         prediction = 'cat'
    
#     img = mpimg.imread(imagepath)
#     plt.imshow(img)
#     plt.show()
#     print(prediction)

# classifyimage('data/catdog/cat_or_dog_1.jpg',net)
# classifyimage('data/catdog/cat_or_dog_2.jpg',net)
# classifyimage('data/catdog/cat_or_dog_3.jpg',net)
# classifyimage('data/catdog/cat_or_dog_4.jpg',net)











print(".....END .............")

finsh = True