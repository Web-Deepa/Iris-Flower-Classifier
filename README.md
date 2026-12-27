## Project Overview

The Iris dataset is a standard benchmark in machine learning. The goal of this project is to build a classification model in Python that predicts the species of an iris flower (setosa, versicolor or virginica) from its sepal and petal measurements.


## Features

-Explore the data and plots petal measurements
- Compares four models: KNN, Logistic Regression, SVM and Decision Tree
- Tunes each model with GridSearchCV  and 5-fold stratified cross-validation
- Evaluates the best model on unseen data
- Saves results as CSV files and the charts as PNG images
- Predicts the species from measurements you type


## Dataset

The dataset contains **150 samples**, 50 of each species, each with four numerical features:
 
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

It is built into scikit-learn .


## Requirements
 
Python 3 and these libraries:
 
```bash
python -m pip install numpy pandas scikit-learn matplotlib joblib
```
 
## How to Run
 
```bash
python iris_classifier.py
```
 
Close each chart window to let the program continue. At the end, type `y` to predict a flower or `n` to exit.


## How it Works

1. Load and explore the data.
2. Split it into 80% training and 20% testing, keeping the species balanced.
3. Scale the features and tune each model on the training data.
4. Pick the model with the highest cross-validation accuracy.
5. Test it, save it and use it for predictions.

## Results

The best model in the original run was SVM.
 
| Measure | Score |
|---|---|
| Cross-validation accuracy | 97.5% |
| Test accuracy | 93.3% (28 of 30 correct) |
 
One versicolor was predicted as virginica, and one virginica as versicolor. Scores may differ slightly with other library versions.


## Output Files
 
| File | Contents |
|---|---|
| `iris_scatter_plot.png` | Scatter plot of the flowers |
| `confusion_matrix.png` | Confusion matrix chart |
| `model_comparison.csv` | Best score and settings of each model |
| `predictions.csv` | Test samples with actual and predicted species |
| `classification_report.csv` | Precision, recall and F1-score |
| `iris_model.joblib` | The trained model |
 
## Limitations
 
The dataset is small, and the model only knows three species. Any other flower will still be labelled as one of them.
 
## Author
 
Deepa Paneru, Computer Engineering student, NAST, Dhangadhi  
[Linkedin]: [Web-Deepa](https://linkedin.com/in/Web-Deepa)
 
