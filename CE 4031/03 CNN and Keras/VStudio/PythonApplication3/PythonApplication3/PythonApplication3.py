import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import imageio
import PIL  # actually from the 'pillow' package
from pathlib import Path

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

# ### Coding tasks

# The test below calls a pooling function a few times, displaying the resulting pooled 
# image each time. You can use the same original images as previously. You must:

# - Implement a generic maxpooling function *Maxpooling(image, h, w, sx, sy)* that with 
#   take a kernel of any size wxh and with independent strides $s_x$ and $s_y$.

# - If this is too difficult then the functionality can be reduced. 

# - The minimum functionality is a maxpooling layer with 2x2 kernel with a stride of 2 in both directions.

# - Demonstrate it with different kernels and strides (if applicable).

# Max-pooling function for a hxw window size with a stride of sx,sy

def Maxpooling(image, h, w, sx, sy):
    """Return valid max-pooling of a 2D image. sx is horizontal; sy is vertical."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("image must be a 2D array (one image channel)")
    if not all(isinstance(v, (int, np.integer)) for v in (h, w, sx, sy)):
        raise TypeError("h, w, sx, and sy must be integers")
    if h <= 0 or w <= 0 or sx <= 0 or sy <= 0:
        raise ValueError("window dimensions and strides must be positive")
    if h > image.shape[0] or w > image.shape[1]:
        raise ValueError("pooling window must fit inside the image")

    out_h = (image.shape[0] - h) // sy + 1
    out_w = (image.shape[1] - w) // sx + 1
    feature_map = np.empty((out_h, out_w), dtype=image.dtype)

    for row in range(out_h):
        for col in range(out_w):
            y0, x0 = row * sy, col * sx
            window = image[y0:y0 + h, x0:x0 + w]
            feature_map[row, col] = np.max(window)

    return feature_map


### Test code

# read source RGB image and take a single channel
image_path = Path(__file__).resolve().parent.parent / "images" / "ulcrest_small.png"
img = imageio.imread(image_path)[:,:,1] # 0=red, 1=green, 2=blue
# print(img.shape)
# print("Source image:")
# print(img.shape)
# plt.imshow(img, cmap='gray')
# plt.colorbar()
# plt.show()

# run a few pooling operations and display the result

# max pool and display
pooled_1 = Maxpooling(img, 2, 2, 2, 2)
print(pooled_1.shape)
print("Pooling #1:")
plt.imshow(pooled_1, cmap='gray')
plt.colorbar()
plt.show()

pooled_2 = Maxpooling(pooled_1, 2, 2, 2, 2)
print(pooled_2.shape)
print("Pooling #2:")
plt.imshow(pooled_2, cmap='gray')
plt.colorbar()
plt.show()

pooled_3 = Maxpooling(pooled_2, 2, 2, 2, 2)
print(pooled_3.shape)
print("Pooling #3:")
plt.imshow(pooled_3, cmap='gray')
plt.colorbar()
plt.show()

pooled_4 = Maxpooling(pooled_3, 2, 2, 2, 2)
print(pooled_4.shape)
print("Pooling #4:")
plt.imshow(pooled_4, cmap='gray')
plt.colorbar()
plt.show()




# max pool and display
pooled_1 = Maxpooling(img, 4, 4, 2, 2)
print("Pooling #1:")
print(pooled_1.shape)
plt.imshow(pooled_1, cmap='gray')
plt.colorbar()
plt.show()

pooled_2 = Maxpooling(pooled_1, 4, 4, 2, 2)
print("Pooling #2:")
print(pooled_2.shape)
plt.imshow(pooled_2, cmap='gray')
plt.colorbar()
plt.show()

pooled_3 = Maxpooling(img, 2, 3, 2, 3)
print("Pooling #3:")
print(pooled_3.shape)
plt.imshow(pooled_3, cmap='gray')
plt.colorbar()
plt.show()

pooled_4 = Maxpooling(pooled_3, 2, 3, 3, 2)
print("Pooling #4:")
print(pooled_4.shape)
plt.imshow(pooled_4, cmap='gray')
plt.colorbar()
plt.show()










print(".............END .....")

finish = True
