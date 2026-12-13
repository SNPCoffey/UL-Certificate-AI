# Here’s a simple example using stratified cross-validation to compare solvers and 
# select the one with the best average accuracy. GridSearchCV fits each model on 
# part of the training data and scores it on held-out folds.

#GridSearchCV is a scikit-learn tool for tuning a model’s hyperparameters.

# You give it:
# - A model, such as a decision tree
# - Candidate values for settings, such as tree depth
# - A cross-validation strategy
# It trains and scores the model across every combination of settings and cross-validation folds, 
# then identifies the best-performing combination. By default, it selects the best settings using 
# accuracy, but you can choose another scoring metric


# 2. Can we use imports from sklearn.metrics (accuracy_score, confusion_matrix, classification_report)?
# sklearn.metrics sklearn.metrics sklearn.metrics sklearn.metrics sklearn.metrics 
# sklearn.metrics sklearn.metrics sklearn.metrics sklearn.metrics 

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


X, y = load_breast_cancer(return_X_y=True)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(max_iter=1000, random_state=42)
)

search = GridSearchCV(
    model,
    param_grid={
        "mlpclassifier__solver": ["adam", "lbfgs"],
        "mlpclassifier__hidden_layer_sizes": [(50,), (100,)],
        "mlpclassifier__alpha": [0.0001, 0.01],
    },
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)

search.fit(X_train, y_train)

print("\n")
print("\n")
print("Best settings:", search.best_params_)
print("\n")
print("Mean validation accuracy:", search.best_score_)
print("\n")
print("Final test accuracy:", search.score(X_test, y_test))


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

best_mlp_params = {
    name.replace("mlpclassifier__", ""): value
    for name, value in search.best_params_.items()
}

final_model = MLPClassifier(
    max_iter=1000,
    random_state=42,
    **best_mlp_params
)

final_model.fit(X_train_scaled, y_train)

print("Training accuracy:", final_model.score(X_train_scaled, y_train))
print("Test accuracy:", final_model.score(X_test_scaled, y_test))