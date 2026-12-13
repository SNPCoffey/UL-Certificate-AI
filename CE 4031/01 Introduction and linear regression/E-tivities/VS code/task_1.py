# https://www.w3schools.com/python/python_ml_polynomial_regression.asp

## The purpose of this e-tivity is to familiarise yourself with linear regression
# and the mechanism to refine the model
# The whole e-tivity is based around constructing a curve-fitting algorithm from scratch.


# In this E-tivity, we will be looking at FITTING DATA TO A POLYNOMIAL, USING A MANUAL GRADIENT DESCENT APPROACH
#
# The purpose of this E-tivity is to become familiar with linear regression through implementing it from scratch.

# Evaluate quadratic at x, with coefficients a,b,c

import numpy as np
import matplotlib.pyplot as plt


def poly_evaluation(a, b, c, x):

    return a*x**2 + b*x + c


a, b ,c  = 6.5, -3, 2
range_min, range_max = -10, 10


x = np.arange(range_min / 10, range_max / 10, 0.1)
y = poly_evaluation(a, b, c, x)

  

def jitter_poly(a,b,c,x,j):
    y = poly_evaluation(a,b,c,x)
    y_jitter = y + j
    return(y_jitter)

    
jitter = np.random.randint(-1, 2, size=x.shape)
y_noisey = jitter_poly(a, b, c, x, jitter)
    
  
plt.plot(x, y_noisey, 'r-') 
plt.plot(x, y, 'b-')
plt.show()
    

# y_noisey = []

# for value in x:
#     y_noisey.append(jitter_poly(a, b, c, value, np.random.randint(-1, 1))) 






















print('\n')
print("................................END TASK1 WOTK")