import numpy as np
import pandas as pd

df = pd.read_csv("adult.csv", na_values=["#NAME?"])

print(df.head(5))

# take a look at the outcome variable: 'income'
print(df["income"].value_counts())

# assign outcomes as 0 if income <=50k and as 1 if income >50k
df["income"] = [0 if x == "<=50k" else 1 for x in df["income"]]

# assign X as a Dataframe of features and y as a series of te outcome variable
X = df.drop(columns=["income"])
y = df.income

print(X.head(5))
print(y.head(5))


## ## Part 3: Basic Data Cleaning =======================================================================================================
# Education is a categorical feature
print(X['education'].head(5))

# use get_dummies in pandas
# Another option: OneHotEncoder in sci-kit learn
print(pd.get_dummies(X['education']).head(5))


for col_name in X.columns:
    if X[col_name].dtypes == 'object':
        unique_cat = len(X[col_name].unique())
        print("Feature '{col_name}' has {unique_cat} unique categories".format(
        col_name=col_name, unique_cat=unique_cat))



# Although, 'native_country' has a lot of unique categories, most categories only have a few observations
print(X['native.country'].value_counts().sort_values(ascending=False).head(10))


# in this case, bucket low frequency categories as "Other"
X['native.country'] = ['United-States ' if x == 'United-States' else 'Other' for x in X['native.country']]

print(X['native.country'].value_counts().sort_values(ascending=False))


todummy_list = ['workclass', 'education', 'marital.status', 'occupation', 'relationship', 'race', 'sex', 'native.country',
               'capital.gain','capital.loss', 'hours.per.week']



def dummy_df(df, todummy_list):
    for x in todummy_list:
        dummies = pd.get_dummies(df[x], prefix=x, dummy_na=False)
        df = df.drop(columns=[x])
        df = pd.concat([df, dummies], axis=1)
    return df

X = dummy_df(X, todummy_list)
print(X.head(5))

## ### B. Handling Missing Data - Models cannot handle missing data
X.isnull().sum().sort_values(ascending=False).head()


from sklearn.impute import SimpleImputer

imp = SimpleImputer(strategy='median')
X = pd.DataFrame(data=imp.fit_transform(X), columns=X.columns)

X.isnull().sum().sort_values(ascending=False).head()



# from IPython.display import display, Image
# display(Image(filename='interactions.jpg'))




from itertools import combinations
from sklearn.preprocessing import PolynomialFeatures

def add_interactions(df):
    # Get feature names
    combos = list(combinations(list(df.columns), 2))
    colnames = list(df.columns) + ['_'.join(x) for x in combos]

    # find interactions
    poly = PolynomialFeatures(interaction_only=True, include_bias=False)
    df = poly.fit_transform(df)
    df = pd.DataFrame(df, columns=colnames)

    # Remove interaction terms with all 0 values
    noint_indices = [i for i, x in enumerate(list((df == 0).all())) if x]
    df = df.drop(columns=df.columns[noint_indices])

    return df

X = add_interactions(X)
print(X.head(5))











print(" ................... END .................")
