import numpy as np

def invert(input):
# function to perofm the inversion of a 2x2 matrix#
# If A = ([a, b],      then A_inverse  =    (1/ ad - bc)([d, -b])
#          [c, d])                                       [-c, a])  
#
    # test for non integer or float values
    if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for row in input
            for value in row
            ):
        raise ValueError("Matrix elements  must be integers or floats")
    
    # ensure all rows are of equl length (rectangular matrix) and 
    
    # that input matrix is not an empty matrix
    if not input or any(len(row) != len(input[0]) for row in input):
            raise ValueError("input must  be non-empty and square ")
     
    # enusre input is a 2x2x matrix 
    if len(input[0]) != 2 or len(input) != 2:
                raise ValueError("input must  be 2x2 matrix")
        
    # test for singular matrix, i.e. inverse does not extist
    a, b, c, d = input[0][0], input[0][1], input[1][0], input[1][1]
    if (a*d - b*c) == 0:
        raise ValueError(" Matrix is singular and has no inverse ")
  
    #  calculate the determinant
    DET = 1/(a*d - b*c)
    
    #caculate the inverse matrix
    output = [[(DET*d), (DET*-1*b)],
                [(DET*-1*c), (DET*a)]] 

    return output
   
#######################################################################################
A = [[2, 3],
    [1, 4]]
    


B = [[2, 3, 4],
     [3, 5, 7],
     [4, 7, 10]]

output = invert(A)
print(output)




 

