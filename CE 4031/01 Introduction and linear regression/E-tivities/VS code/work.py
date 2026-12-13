import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import  numpy as np

def poly_evaluation(x, a, b, c, d):
    
    y = a * x**3 + b * x**2 + c * x + d
    return y


def poly_evaluation_X(poly, x):
    y = 0
    for power in poly:
        if power == 0:
            y = y + poly[power]
        else:
            y = y + poly[power] * x**power            
    return y

# Generate the random input x
np.random.seed(42)
x = np.asarray([1, 2, 3, 4, 5])
x = np.linspace(-5, 5, 5)
print("x : ", x)





## 3rd order polynomial ------------------------------------------------------------------
def poly_evaluation_3(x, a, b, c, d):
    
    y = a * x**3 + b * x**2 + c * x + d
    return y

poly = {3:8, 2:6, 1:-4, 0:-5} # 8x^3 + 6x^2 - 4x -5
a, b, c, d  = 8, 6, -4, -5

y_3 = poly_evaluation_3(x, a, b, c, d)
print("y_3 : ", y_3)

y_X_3 = poly_evaluation_X(poly, x)
print("y_X_3 : ", y_X_3)



## 4th order polynomial ------------------------------------------------------------------
def poly_evaluation_4(x, a, b, c, d, e):
    y = a * x**4 + b * x**3 + c * x**2 + d * x + e
    return y

poly = {4:1, 3:2, 2:2, 1:3, 0:5}  # x^4 + 2x^3 + 2x^2 + 3x + 5
a, b, c, d, e  = 1, 2, 2, 3, 5

y_4 = poly_evaluation_4(x, a, b, c, d, e)
print("y_4 : ", y_4)

y_X_4 = poly_evaluation_X(poly, x)
print("y_X_4 : ", y_X_4)



print("..............END OF TASK 1..................")
