import numpy as np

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

###############################################################################################
# matrix = [
#         [1, 2],
#         [3, 4],
#         [5, 6]
#         ]
# output = transpose(matrix)
# print(output)

matrix = [
        [1, 2],
        [3, 4]
        ]

X = [[1, 1],
     [1, 2],
     [1, 3]]

output = transpose(X)

print(output)

# data = np.loadtxt('lr_data.csv', delimiter=',')
# matrix = data[:,0:2]
# X = matrix.tolist()

# y = [[data[i,2]] for i in range(0,len(data[:,2]))]
# y = np.asarray(y).tolist()

# print(y[0])
# print(X[0][0], X[0][1])

# columns = len(X[0])
# rows = len(X)
# print("columns: ", columns)
# print("rows: ", rows)

 
# output = transpose(X)

