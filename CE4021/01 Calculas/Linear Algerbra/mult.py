import numpy as np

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

#######################################################################################

# A = ([1, 2, 3],
#      [4, 5, 6])
# B = ([1],
#      [2],
#      [4])


# A = ([1, 1],
#      [1, 2],
#      [1, 3])

# B = ([1, 1, 1],
#      [1, 2, 3],  
#      )

A = [[1, 1],
     [1, 2],
     [1, 3]]

B = [[1, 1, 1],
     [1, 2, 3]]


#X.Xt
A = [[2, 3, 4],
     [3, 5, 7],
     [4, 7, 10]]


print("matrix_A = ", A)
print("matrix_B = ", B)



out = multiply( A, B)
print("output =",out )