## TASK 1.1
# symbolically calculate the derivative of a polynomial with one variable.
# The input should be a polynomial and the output should also be a polynomial
def derivate(poly):
      # Check that the input is a list
    if not isinstance(poly, list):
        raise TypeError("Polynomial must be a list.")

    # Check that every coefficient is an integer
    for coefficient in poly:
        if not isinstance(coefficient, int):
            raise TypeError("All polynomial coefficients must be integers.")

    # A constant polynomial has derivative 0
    if len(poly) == 1:
        return [0]

    result = []
    for power in range(1, len(poly)):
        coefficient = poly[power]
        result.append(coefficient * power)

    return result

# 3x^3 - 2x^2 + 5x - 7
p = [-7, 5, -2, 3]
dp = derivate(p)
print(dp)




## TASK 1.2 
# The second one to evaluate the polynomial (i.e. get the numerical value of the polynomial) 
# for a given value of its variable. The input should be a polynomial and a value (point at 
# which to evaluate the # polynomial). The output should be a scalar. Note that you will be 
# re-using this function in Task 2 (with the function name 'eval')
def eval(poly, x):  
    result = 0
    for power in range(len(poly)):
        coefficient = poly[power]
        result += coefficient * (x ** power)

    return result

x = int(input("Enter a value for x: "))
value = eval(p, x)
print(value)

# Numerically integrate the passed polynomial (poly) through approximation of the surface under 
# the polynomial with rectangular areas. The width of each rectangle is equal to step. 
# The height of each rectangle is equal to the value of the polynomial at the left hand side of 
# the interval. Each interval is 'step' wide. The integral is calculated starting at 'start' and 
# ending at the highest N for which 'start'+N*'step' < 'stop'.
#   This function calls a function 'eval' with parameters: 
#       1) a polynomial and 
#       2) a value 'x' at 
#    which to evaluate the passed polynomial and should return the result of this evaluation.

def integrate(poly,step,start,stop):
   
    out = 0;
    x = start
    while x+step<=stop:
        out = out+eval(poly,x)*step;
        x=x+step;
    return out;




import matplotlib.pyplot as plt

x = []
for i in range(-500, 501):
    x.append(i / 10)

y = []
for value in x:
    y.append(eval(p, value))

plt.plot(x, y)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Polynomial")
plt.grid()
plt.show()
