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
        raise ValueError("Matrix elements must be integers or floats")
    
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

###############################################################################
def multiply(A_matrix, B_matrix):
    
    # test for non integer or float values
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for row in A_matrix
        for value in row
        ):
            raise ValueError("Matrix elements in matrix A must be integers or floats")
    if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for row in B_matrix
            for value in row
            ):
                raise ValueError("Matrix elements in matrix B must be integers or floats")
        
    # ensure all rows are of equl length (rectangular matrix) and 
    # that input matrices is not  empty matrices
    if not input or any(len(row) != len(A_matrix[0]) for row in A_matrix):
        raise ValueError("input A must  be non-empt and rectangular")
    
    if not input or any(len(row) != len(B_matrix[0]) for row in B_matrix):
            raise ValueError("input B must  be non-empt and rectangular")
    
    
    # test to ensure matrices are compatible for multiplication
    # i.e. the number of columns of A equals the number of rows of B
    num_rows_B = len(B_matrix)
    num_cols_A = len(A_matrix[0])
    if num_cols_A != num_rows_B:
        raise ValueError("number of columns of A must equal number of rows B")
    
     
    
    # if A is a p x q matrix and B is a q x s matrix, then the produuct 
    # C = AB is a p x s matrix.
    # creat an empty output matrix of dimensions p x s
    output = []
    p = len(A_matrix)
    q = len(A_matrix[0])
    s = len(B_matrix[0])
    for r in range(p):
        row = []
        for c in range(s):
            row.append(0)
        output.append(row)

    # perofm matrix multiplaction to populate new output matrix
    for r in range(p):
        for c in range(s):
            for rr in range(q):
                output[r][c] += A_matrix[r][rr] * B_matrix[rr][c]
 
    return output
#################################################################################
def transpose(input):
# Performs a matrix transpose operation by iterating thorugh each row 
# of an input matrix and assign it  to a column within the output matirx. 
# Input is tested to ensure it is a valid, non-empty, rectangular matrix
    # testfor non int or float values
    if not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for row in input
        for value in row
    ):
        raise ValueError("Matrix elements must be integers or floats")
    
    # ensure all rows are of equl length (rectangular matrix) and 
    # that input matrix is not an empty matrix
    if not input or any(len(row) != len(input[0]) for row in input):
        raise ValueError("input must  be non-empty")
    
  
    # creat an null matrix with number of columns equal to number
    # of rows in input matrix
    output = [] 
    columns = len(input[0])
    rows = len(input)
    for s in range(columns):
        new_column = []
        for r in range(rows):
            new_column.append(0)
        
        output.append(new_column)
          
    # perform the transpose operation 
    for s in range (columns):
        for r in range(rows):
            output[s][r] = input[r][s]   

    return output
#############################################################################
def fit(X, y):
    
    
    XT = transpose(X)
    
    XT_X = multiply(XT, X)
     
    XT_X_Inverse = invert(XT_X)
    
    XT_X_Inverse_by_XT = multiply(XT_X_Inverse, XT)
    
    fit = multiply(XT_X_Inverse_by_XT, y)
   
    return fit

#########################################################################

def predict(value, weights):
# y = mX + c

    print("value: ", value)
    print("weights", weights)

    
    intercept = weights[0][0]
    gradient = weights[1][0]

    print("Intercept = ", intercept)
    print("gradient= ", gradient)

    
    prediction  = intercept + (gradient*value)

  
    return prediction

#########################################################################



# Fit test 2:
data = np.loadtxt('lr_data.csv', delimiter=',')
X = data[:,0:2]
y= [[data[i,2]] for i in range(0,len(data[:,2]))]

X = X.tolist()


weights = fit(X,y)
print("weights = ", weights)

value = 1
#weights = weights.tolist()
print("Prection for ntest value  = 1:", predict(value, weights))