
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

mydata = np.genfromtxt('t4_data.csv', delimiter=',')

plt.scatter(mydata[:,0], mydata[:,1], c=mydata[:,2])

X = mydata[:, :2]
target = mydata[:, 2].astype(int)

# Split before tuning to keep the test set unseen during cross-validation.
X_train, X_test, target_train, target_test = train_test_split(
    X, target, test_size=0.25, stratify=target, random_state=42
)

# Tune using only the original x and y features.
# Each hidden_layer_sizes tuple specifies one hidden layer.
raw_model = make_pipeline(
    StandardScaler(),
    MLPClassifier(max_iter=2000, random_state=42)
)

search = GridSearchCV(
    raw_model,
    param_grid={
        "mlpclassifier__solver": ["adam", "lbfgs"],
        "mlpclassifier__hidden_layer_sizes": [(8,), (16,), (32,), (50,)],
        "mlpclassifier__alpha": [0.0001, 0.001, 0.01],
    },
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
search.fit(X_train, target_train)

print("Best raw-feature settings:", search.best_params_)
print(f"Best raw-feature CV accuracy: {search.best_score_:.4f}")
print(f"Raw-feature train accuracy: {search.score(X_train, target_train):.4f}")
print(f"Raw-feature test accuracy:  {search.score(X_test, target_test):.4f}")

# Add sine/cosine features of x+y and x-y.
def add_features(values):
    x = values[:, 0]
    y = values[:, 1]
    return np.column_stack((
        x, y,
        np.sin(x + y), np.cos(x + y),
        np.sin(x - y), np.cos(x - y)
    ))

X_train_features = add_features(X_train)
X_test_features = add_features(X_test)

# Remove the pipeline prefix from the selected parameter names.
best_mlp_params = {
    name.replace("mlpclassifier__", ""): value
    for name, value in search.best_params_.items()
}

# Scale using training data only, then train a new MLP with the selected settings.
feature_scaler = StandardScaler()
X_train_scaled = feature_scaler.fit_transform(X_train_features)
X_test_scaled = feature_scaler.transform(X_test_features)

feature_model = MLPClassifier(
    max_iter=2000,
    random_state=42,
    **best_mlp_params
)
feature_model.fit(X_train_scaled, target_train)

print(f"Engineered-feature train accuracy: "
      f"{feature_model.score(X_train_scaled, target_train):.4f}")
print(f"Engineered-feature test accuracy:  "
      f"{feature_model.score(X_test_scaled, target_test):.4f}")



# Predict using the scaled, engineered features.
train_predictions = feature_model.predict(X_train_scaled)
test_predictions = feature_model.predict(X_test_scaled)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

plots = [
    (axes[0], X_train, target_train, train_predictions, "Training"),
    (axes[1], X_test, target_test, test_predictions, "Testing"),
]

for ax, points, actual, predicted, title in plots:
    ax.scatter(
        points[:, 0], points[:, 1],
        c=predicted, cmap="viridis", vmin=1, vmax=2, s=28
    )

    incorrect = predicted != actual
    ax.scatter(
        points[incorrect, 0], points[incorrect, 1],
        marker="x", color="red", s=55
    )

    accuracy = np.mean(predicted == actual)
    ax.set_title(f"{title} predictions (accuracy: {accuracy:.1%})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.2)

legend_items = [
    Line2D([], [], marker="o", linestyle="", color=plt.cm.viridis(0),
           label="Predicted class 1"),
    Line2D([], [], marker="o", linestyle="", color=plt.cm.viridis(1),
           label="Predicted class 2"),
    Line2D([], [], marker="x", linestyle="", color="red",
           label="Incorrect prediction"),
]

fig.legend(handles=legend_items, loc="lower center", ncol=3)
fig.suptitle("MLP predictions with sine/cosine features")
fig.tight_layout(rect=[0, 0.1, 1, 0.93])
plt.show()



print(".........END 4............")

