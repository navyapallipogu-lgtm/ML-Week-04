# Week 04 - Evaluation and Decision Tree

## 1. Project Overview
This project evaluates Decision Tree Classification using the built-in Wine dataset from Scikit-learn. It compares different tree depths, performs hyperparameter tuning, evaluates the selected model, and calculates regression metrics.

## 2. Requirements
- Python 3
- NumPy
- Matplotlib
- Scikit-learn

Install dependencies:

```bash
python -m pip install numpy matplotlib scikit-learn
```

## 3. Dataset
- Dataset: Wine Dataset
- Source: Built-in Scikit-learn dataset (`load_wine`)
- Total samples: 178
- Features: 13
- Classes: 3

## 4. Data Splitting
Stratified splitting was used to maintain class proportions.

- Training samples: 124
- Development samples: 27
- Testing samples: 27

The test dataset was kept separate from model tuning.

## 5. Model Evaluation

### Decision Tree Depth Comparison

| Maximum Depth | Mean CV Macro F1 |
|---|---:|
| 1 | 0.5026 |
| 3 | 0.8931 |
| 5 | 0.8771 |

Depth 3 achieved the highest mean cross-validation Macro F1 score.

### Shallow vs Unrestricted Tree

| Model | Training Accuracy | Development Accuracy |
|---|---:|---:|
| Shallow Tree (Depth 1) | 0.6613 | 0.5556 |
| Unrestricted Tree | 1.0000 | 0.9630 |

The shallow tree showed underfitting. The unrestricted tree achieved perfect training accuracy, indicating a possibility of overfitting.

## 6. Hyperparameter Tuning
GridSearchCV with StratifiedKFold was used on the development dataset.

Selected parameters:
- Maximum depth: 3
- Minimum samples per leaf: 1
- Best development CV Macro F1: 0.7304

The selected model was refitted using the combined training and development datasets.

## 7. Final Test Results
- Test Accuracy: 1.0000
- Macro F1 Score: 1.0000

### Confusion Matrix

```text
[[ 9  0  0]
 [ 0 11  0]
 [ 0  0  7]]
```

### Classification Report

All three classes achieved:
- Precision: 1.00
- Recall: 1.00
- F1-score: 1.00

The test set contained 27 samples. These results describe this particular split and do not guarantee perfect performance on future data.

## 8. Regression Metrics

A small numerical example was used to calculate regression metrics.

- MAE: 1.8
- MSE: 3.4
- R² Score: 0.983

## 9. Boundary Testing
The following cases were tested:
- Single item
- Zero values
- Negative values
- Duplicate values
- Empty input

All boundary tests completed successfully. Empty input was handled using a ValueError.

## 10. Observation

The shallow Decision Tree performed poorly because it was too simple. The unrestricted tree fitted the training data perfectly. Depth 3 achieved the best cross-validation Macro F1 among the tested depths.

### Classification Error Analysis

During 5-fold cross-validation, 13 incorrect predictions were identified.

One example:
- Sample Index: 16
- Actual Class: class_0
- Predicted Class: class_1

**Explanation:** The Decision Tree incorrectly classified one class_0 sample as class_1. This may happen because the features of the two classes have similar values, making them difficult to distinguish.

No classification errors were found in the final test dataset.

## 11. How to Run

Open the terminal in the project folder and execute:

```bash
python decision_tree.py
```

The program generates the output file and saves the confusion matrix image in the outputs folder.

## 12. Project Files

```text
week-04/
│
├── decision_tree.py
├── README.md
├── output.txt
│
└── outputs/
    └── confusion_matrix.png
```

## 13. Conclusion
This project demonstrates model evaluation, cross-validation, hyperparameter tuning, confusion matrix analysis, classification metrics, regression metrics, and boundary testing using Python and Scikit-learn.
