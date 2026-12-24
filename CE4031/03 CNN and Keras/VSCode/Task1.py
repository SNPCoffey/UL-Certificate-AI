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



# let's define that simple figure as a matrix and plot it
# This is an empty white square on a black background.
plt.imshow(

    np.array(
    [[ 0,   0,   0,   0,   0,   0, 0 ],
     [ 0, 255, 255, 255, 255, 255, 0 ],
     [ 0, 255,   0,   0,   0, 255, 0 ],
     [ 0, 255,   0,   0,   0, 255, 0 ],
     [ 0, 255,   0,   0,   0, 255, 0 ],
     [ 0, 255, 255, 255, 255, 255, 0 ],
     [ 0,   0,   0,   0,   0,   0, 0 ]], dtype='uint8'),
    
    cmap='gray')

plt.show()


### Coding tasks

# - Complete the first two code cells below (replace the '???' blocks) by defining the 'red', 'green' and 'blue' 
#   variables so that executing the code produces the respective images:
#       - an empty red square on a blue background
#       - an empty yellow square on a pink/purple background (read up on the concept of [additive colour]
#       (https://en.wikipedia.org/wiki/Additive_color) if you are unfamiliar with it)

# - Then plot the sum and difference of these images.

# - Can you explain why the sum and difference you just plotted look like they do? 
#       Consider the fact that images are composed of unsigned integers (positive only).



### Drawing an empty red square on a blue background
# define our R/G/B channels, combine them into a 3d array and plot them

red = np.array(
    [[ 0,   0,   0,   0,   0,   0, 0 ],
     [ 0, 255, 255, 255, 255, 255, 0 ],
     [ 0, 255,   0,   0,   0, 255, 0 ],
     [ 0, 255,   0,   0,   0, 255, 0 ],
     [ 0, 255,   0,   0,   0, 255, 0 ],
     [ 0, 255, 255, 255, 255, 255, 0 ],
     [ 0,   0,   0,   0,   0,   0, 0 ]], dtype='uint8')

green = np.array(
    [[ 0,   0,   0,   0,   0,   0, 0 ],
     [ 0,   0,   0,   0,   0,   0, 0 ],
     [ 0,   0,   0,   0,   0,   0, 0 ],
     [ 0,   0,   0,   0,   0,   0, 0 ],
     [ 0,   0,   0,   0,   0,   0, 0 ],
     [ 0,   0,   0,   0,   0,   0, 0 ],
     [ 0,   0,   0,   0,   0,   0, 0 ]], dtype='uint8')

blue = np.array(
    [[ 255, 255, 255, 255, 255, 255, 255 ],
     [ 255,   0,   0,   0,   0,   0, 255 ],
     [ 255,   0, 255, 255, 255,   0, 255 ],
     [ 255,   0, 255, 255, 255,   0, 255 ],
     [ 255,   0, 255, 255, 255,   0, 255 ],
     [ 255,   0,   0,   0,   0,   0, 255 ],
     [ 255, 255, 255, 255, 255, 255, 255 ]], dtype='uint8')



rsq_blue = np.dstack([red, green, blue])

print("Empty red square on blue background:")
plt.imshow( rsq_blue )
plt.show()




### Drawing an empty yellow square on a pink/purple background
# define our R/G/B channels, combine them into a 3d array and plot them

# red = ???

# green = ???

# blue = ???


ysq_pink = np.dstack([red, green, blue])

print("Empty yellow square on pink background:")
plt.imshow( ysq_pink )
plt.show()


### Plotting the sum and difference of the images

print("Sum of the two images:")
plt.imshow( rsq_blue + ysq_pink )
plt.show()
print(rsq_blue + ysq_pink)

print("Difference of the two images:")
plt.imshow( rsq_blue - ysq_pink )
plt.show()

print(rsq_blue - ysq_pink)






white = np.full_like(figure, 255)
black = np.zeros_like(figure)

# Red outline on a blue background
red   = figure
green = black
blue  = 255 - figure
red_on_blue = np.stack([red, green, blue], axis=-1)

# Yellow outline on a pink/purple (magenta) background
red   = white
green = figure
blue  = 255 - figure
yellow_on_purple = np.stack([red, green, blue], axis=-1)

plt.figure()
plt.imshow(red_on_blue)
plt.title("Red square on blue")

plt.figure()
plt.imshow(yellow_on_purple)
plt.title("Yellow square on pink/purple")

# Add and subtract corresponding RGB values
summed = red_on_blue + yellow_on_purple
difference = red_on_blue - yellow_on_purple

plt.figure()
plt.imshow(summed)
plt.title("Sum (uint8)")

plt.figure()
plt.imshow(difference)
plt.title("Difference (uint8)")

plt.show()
















print("......END.........")
