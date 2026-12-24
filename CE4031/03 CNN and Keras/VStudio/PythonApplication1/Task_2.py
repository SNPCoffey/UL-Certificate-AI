import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import imageio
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



### Coding tasks

# The test below loads a RGB image (3 channels, each one a 2d array of pixel intensities) 
# as a [numpy n-dimensional array](https://docs.scipy.org/doc/numpy/reference/generated/numpy.ndarray.html) 
# and extracts a single channel. It then calls a convolution function a few times with different kernels 
# before displaying the resulting activation map. 

# You must:
# - Implement a generic *Convolve(image,kernel,padding,pad_value)* function that will take any square nxn 
#   kernel with a stride of 1. 
#   Be able to add multiple padding columns and rows with a custom value.

# - If this is to hard then the functionality can be reduced.

# - The minimum functionality should be to implement a 3x3 kernel with a stride of 1 and no padding.

# - Demonstrate its use with different kernels and padding (if applicable).

# convolution function for source 2d array with nxn kernel, 
# with a number of padding rows/columns (can be 0)
# padding pixels = pad_value
def Convolve(image, kernel, padding=False, pad_value=0):
    """Apply a square kernel to a 2D image and return a NumPy feature map.

    padding=True  adds padding so the output matches the image dimensions.
    padding=False uses only positions where the kernel fully overlaps.
    pad_value is used for the added border when padding=True.
    """
    image = np.asarray(image)
    kernel = np.asarray(kernel)
    # These checks make sure image and kernel have the shapes the function expects
    if image.ndim != 2: # If the image has a third dimension, such as color channels, this check raises an error.
        raise ValueError("image must be 2D")
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]: # This requires the kernel to be a 2D square array:
        raise ValueError("kernel must be a square 2D array")

    height, width = image.shape
    kernel_size = kernel.shape[0]

    if kernel_size == 0: # his check rejects a kernel with zero rows or columns
        raise ValueError("kernel cannot be empty")
    if not isinstance(padding, (bool, np.bool_)):  # This checks that padding is a Boolean value: either Python’s True/`False`
        raise ValueError("padding must be True or False")

    if height == 0 or width == 0:
        return np.empty((0, 0))

    if padding:
        # For even-sized kernels, this puts the extra padding on the
        # bottom and right sides.
        pad_before = (kernel_size - 1) // 2 # These lines divide the padding needed for the kernel between the top/left and bottom/right sides
        pad_after = kernel_size - 1 - pad_before #A kernel of size n × n needs n - 1 extra rows and columns in total to keep the output the same size as the image
        # For a 3×3 kernel, there are 2 extra cells: 1 before and 1 after. For a 4×4 kernel, there are 3: 1 before and 2 after. That extra cell goes on the bottom and right
        padded = np.pad( # np.pad creates a larger array by adding a border around image:
            image,
            ((pad_before, pad_after), (pad_before, pad_after)), #The tuple ((pad_before, pad_after), (pad_before, pad_after)) specifies padding for each dimension. The first pair adds rows at the top and bottom; the second adds columns at the left and right.
            mode="constant", 
            constant_values=pad_value,# sets that value.
        )
        out_height, out_width = height, width
    else:
        padded = image
        out_height = max(height - kernel_size + 1, 0) # These lines calculate the output dimensions when padding is off, so the kernel must fit completely inside the image:
        out_width = max(width - kernel_size + 1, 0)

    feature_map = np.zeros((out_height, out_width), dtype=np.result_type(image, kernel))

    for r in range(out_height):
        for c in range(out_width):
            total = 0
            for kr in range(kernel_size):
                for kc in range(kernel_size):
                    total += padded[r + kr, c + kc] * kernel[kr, kc]
            feature_map[r, c] = total

    return feature_map



### Test code

def showimage(im):
    plt.imshow(im, cmap='gray')
    plt.colorbar()
    plt.show()
    
    
# read source RGB image as 3 channel image and strip out a single channel
img = imageio.imread('images/ulcrest_small.png')[:,:,1] # strip out one channel: 0=red, 1=green, 2=blue

#print("Source image:")
#print(img.shape)
#plt.imshow(img, cmap='gray')
#plt.colorbar()
#plt.show()


# define various 2d convolution kernels
kernel_1 = np.array(
    [[ .1, .1, .1 ],
     [ .1, .2, .1 ],
     [ .1, .1, .1 ]], dtype='float32')

kernel_2 = np.array(
    [[ -1,  0,  1 ],
     [ -1,  0,  1 ],
     [ -1,  0,  1 ]], dtype='float32')

kernel_3 = np.array(
    [[ -1, -1, -1 ],
     [  0,  0,  0 ],
     [  1,  1,  1 ]], dtype='float32')

kernel_4 = np.array(
    [[  0, -1,  0 ],
     [ -1,  4, -1 ],
     [  0, -1,  0 ]], dtype='float32')



# convolve and display
activationmap_1 = Convolve(img, kernel_1, padding=True, pad_value=1)
print("Activation map #1 (kernel 1):")
print(activationmap_1.shape)
showimage(activationmap_1)

activationmap_2 = Convolve(img, kernel_2, False, 0)
print("Activation map #2 (kernel 2):")
print(activationmap_2.shape)
showimage(activationmap_2)

activationmap_3 = Convolve(img, kernel_3,padding=True, pad_value=1)
print("Activation map #3 (kernel 3):")
print(activationmap_3.shape)
showimage(activationmap_3)

activationmap_4 = Convolve(img, kernel_4, padding=True, pad_value=1)
print("Activation map #4 (kernel 4):")
print(activationmap_4.shape)
showimage(activationmap_4)

activationmap_5 = Convolve(activationmap_2, kernel_3, padding=True, pad_value=1)
print("Activation map #5 (kernel 2 then kernel 3):")
print(activationmap_5.shape)
showimage(activationmap_5)





print(" ....... END .........")

finish = True















