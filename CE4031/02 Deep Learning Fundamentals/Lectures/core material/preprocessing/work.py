import numpy as np
import pandas as pd

df = pd.read_csv('adult.csv', na_values=['#NAME?'])

print(df.head(5))

# take a look at the outcome variable: 'income'
print(df['income'].value_counts())

# assign outcomes as 0 if income <=50k and as 1 if income >50k
df['income'] = [0 if x == '<=50k' else 1 for x in df['income']]

#assign X as a Dataframe of features and y as a series of te outcome variable
X = df.drop(columns=["income"])
y = df.income


print(X.head(5))

# assign outcomes as 0 if income <=50k and as 1 if income >50k
df['income'] = [0 if x == '<=50k' else 1 for x in df['income']]

#assign X as a Dataframe of features and y as a series of te outcome variable
X = df.drop(columns=["income"])
y = df.income


print(X.head(5))

print(y.head(5))

######################################################################################################
def find_outliers_tukey(x):
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    iqr = q3-q1
    floor = q1 - 1.5*iqr
    ceiling = q3 + 1.5*iqr
    outlier_indices = list(x.index[(x<floor)| (x> ceiling)])
    outlier_values = list(x[outlier_indices])

    return outlier_indices, outlier_values

tukey_indices, tukey_values = find_outliers_tukey(X['age'])
print(np.sort(tukey_values))

####################################################################################################################

# from sklearn.preprocessing import scale
# from statsmodels.nonparametric.kde import KDEUnivariate

# def find_outliers_kde(x):
#     x_scaled = scale(list(map(float, x)))
#     kde = KDEUnivariate(x_scaled)
#     kde.fit(bw="scott", fft=True)
#     pred = kde.evaluate(x_scaled)

#     n = sum(pred < 0.05)
#     outlier_ind = np.asarray(pred).argsort()[:n]
#     outlier_value = np.asarray(x)[outlier_ind]

#     return outlier_ind, outlier_value

# kde_indices, kde_values = find_outliers_kde(X['age'])
# print(np.sort(kde_values))