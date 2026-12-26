
# Week 04 - Evaluation and Decision Tree
# Dataset: Built-in Wine dataset from scikit-learn

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    cross_val_predict,
    GridSearchCV
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Create outputs folder automatically
os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("WEEK 04 - DECISION TREE EVALUATION")
print("=" * 60)

# 1. Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

print("\nDataset Information")
print("Dataset: Wine")
print("Total Samples:", len(X))
print("Features:", X.shape[1])
print("Classes:", wine.target_names)

# 2. Stratified Train, Development and Test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_dev, X_test, y_dev, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset Split")
print("Training samples:", len(X_train))
print("Development samples:", len(X_dev))
print("Test samples:", len(X_test))

# 3. Compare depths 1, 3 and 5 using training folds
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nDepth Comparison using 5-Fold Cross Validation")

for depth in [1, 3, 5]:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro"
    )

    print(
        f"Depth {depth}: "
        f"Fold Scores = {np.round(scores, 4)}, "
        f"Mean Macro F1 = {scores.mean():.4f}"
    )
# 3A. Cross-Validation Classification Error Analysis
print("\nCross-Validation Error Analysis")

cv_predictions = cross_val_predict(
    DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    ),
    X_train,
    y_train,
    cv=cv
)

wrong_cv_indices = np.where(y_train != cv_predictions)[0]

if len(wrong_cv_indices) == 0:
    print("No classification errors found in cross-validation.")
else:
    index = wrong_cv_indices[0]

    actual = wine.target_names[y_train[index]]
    predicted = wine.target_names[cv_predictions[index]]

    print("Example CV Error:")
    print("Sample Index:", index)
    print("Actual Class:", actual)
    print("Predicted Class:", predicted)
    print("Total CV Errors:", len(wrong_cv_indices))
# 4. Compare shallow and unrestricted trees
print("\nShallow vs Unrestricted Tree")

for depth in [1, None]:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    dev_pred = model.predict(X_dev)

    print("\nTree Depth:", depth)
    print(
        "Training Accuracy:",
        round(accuracy_score(y_train, train_pred), 4)
    )
    print(
        "Development Accuracy:",
        round(accuracy_score(y_dev, dev_pred), 4)
    )

# 5. Hyperparameter tuning using development folds
print("\nHyperparameter Grid Search")

param_grid = {
    "max_depth": [1, 3, 5, None],
    "min_samples_leaf": [1, 2, 4]
}

cv_dev = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=cv_dev,
    scoring="f1_macro",
    n_jobs=-1,
    refit=True
)

grid.fit(X_dev, y_dev)

print("\nCandidate Results:")

for params, score in zip(
    grid.cv_results_["params"],
    grid.cv_results_["mean_test_score"]
):
    print(
        params,
        "Macro F1:",
        round(score, 4)
    )

print("\nBest Configuration:", grid.best_params_)
print(
    "Best Development CV Macro F1:",
    round(grid.best_score_, 4)
)

# 6. Refit selected model on training + development data
print("\nRefitting Selected Model")

X_train_dev = np.concatenate((X_train, X_dev), axis=0)
y_train_dev = np.concatenate((y_train, y_dev), axis=0)

best_model = DecisionTreeClassifier(
    **grid.best_params_,
    random_state=42
)

best_model.fit(X_train_dev, y_train_dev)

print("Training + Development samples:", len(X_train_dev))
print("Selected Configuration:", grid.best_params_)

# 7. Final evaluation on untouched test data
print("\nFINAL TEST RESULTS")

y_pred = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, y_pred)
test_f1 = f1_score(y_test, y_pred, average="macro")

print("Test Accuracy:", round(test_accuracy, 4))
print("Test Macro F1:", round(test_f1, 4))

# 8. Labeled confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2]
)

print("\nConfusion Matrix")
print("Class labels:", list(wine.target_names))
print(cm)

print("\nPer-Class Classification Report")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=wine.target_names,
        zero_division=0
    )
)

# Save confusion matrix image
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=wine.target_names
)

display.plot(cmap="Blues", values_format="d")
plt.title("Week 04 - Decision Tree Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

print("Confusion matrix image saved successfully.")

# 9. Classification error analysis
print("\nClassification Error Analysis")

wrong_indices = np.where(y_test != y_pred)[0]

if len(wrong_indices) == 0:
    print("No classification errors found in the test dataset.")
else:
    for index in wrong_indices:
        actual = wine.target_names[y_test[index]]
        predicted = wine.target_names[y_pred[index]]

        print("Actual Class:", actual)
        print("Predicted Class:", predicted)

    print("Total incorrect predictions:", len(wrong_indices))

# 10. Regression metrics on a small numeric example
print("\nREGRESSION METRICS")

actual_values = np.array([10, 20, 30, 40, 50])
predicted_values = np.array([12, 18, 29, 42, 48])

print("Actual Values:", actual_values)
print("Predicted Values:", predicted_values)

print(
    "MAE:",
    round(
        mean_absolute_error(actual_values, predicted_values), 4
    )
)

print(
    "MSE:",
    round(
        mean_squared_error(actual_values, predicted_values), 4
    )
)

print(
    "R2 Score:",
    round(
        r2_score(actual_values, predicted_values), 4
    )
)

# 11. Boundary and regression testing
print("\nBOUNDARY TESTING")

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.size == 0 or predicted.size == 0:
        raise ValueError("Input cannot be empty.")

    if actual.shape != predicted.shape:
        raise ValueError("Input lengths must match.")

    return (
        mean_absolute_error(actual, predicted),
        mean_squared_error(actual, predicted)
    )


test_cases = [
    ("Single item", [5], [5]),
    ("Zero values", [0, 0], [0, 0]),
    ("Negative values", [-5, -2], [-4, -3]),
    ("Duplicate values", [3, 3, 5], [3, 4, 5])
]

for name, actual, predicted in test_cases:

    mae, mse = calculate_metrics(actual, predicted)

    print(
        name,
        "- MAE:", round(mae, 4),
        "MSE:", round(mse, 4)
    )

# Empty input test
try:
    calculate_metrics([], [])
except ValueError as error:
    print("Empty input test passed:", error)

print("\nAll boundary tests completed.")

print("\n" + "=" * 60)
print("WEEK 04 TASK COMPLETED")
print("=" * 60)
