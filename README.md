# NumPy ML Library

A machine learning library built from scratch using **NumPy**, implementing fundamental machine learning algorithms and evaluation metrics without relying on machine learning frameworks such as Scikit-learn.

## Project Overview

This project implements core supervised and unsupervised machine learning algorithms to understand their mathematical foundations, internal workings, and practical applications.

The library also includes a demonstration notebook with visualizations and examples of each implemented algorithm.

## Implemented Algorithms

### Supervised Learning

| Algorithm | Description |
|---|---|
| Linear Regression | Predicts continuous values using a linear relationship. |
| Polynomial Regression | Models nonlinear relationships using polynomial features. |
| Logistic Regression | Performs binary classification using the sigmoid function. |
| Decision Tree Classifier | Classifies data using feature-based decision rules. |
| K-Nearest Neighbors (KNN) | Classifies samples using the nearest training examples. |
| Dynamic Neural Network | Supports configurable hidden layers and neurons. |

### Unsupervised Learning

| Algorithm | Description |
|---|---|
| K-Means Clustering | Groups data into clusters using centroid-based optimization. |

## Evaluation Metrics

### Regression Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

### Classification Metrics
- Accuracy
- Balanced Accuracy
- F1 Score

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook
- Git and GitHub

## Project Structure

```text
numpy-ml-library/
│
├── numpyml/
│   ├── linear_model/
│   ├── neural_network/
│   ├── tree/
│   ├── neighbors/
│   ├── cluster/
│   └── metrics/
│
├── tests/
│   ├── test_linear_regression.py
│   ├── test_polynomial_regression.py
│   ├── test_logistic_regression.py
│   ├── test_neural_network.py
│   ├── test_decision_tree.py
│   ├── test_knn.py
│   ├── test_kmeans.py
│   └── test_metrics.py
│
├── notebooks/
│   └── ML_Library_Demonstration.ipynb
│
├── reports/
│   └── Algorithm_Implementation_Report.md
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Nithan-002/numpy-ml-library.git
cd numpy-ml-library
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Tests

Run all test files from the project root:

```bash
for file in tests/test_*.py; do
    echo "Running $file"
    PYTHONPATH=. python "$file" || break
done
```

## Demonstration Notebook

The Jupyter notebook demonstrates:

- Linear and polynomial regression
- Logistic regression
- Decision tree classification
- KNN classification
- K-Means clustering
- Dynamic neural network training
- Regression and classification evaluation metrics

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

`notebooks/ML_Library_Demonstration.ipynb`

## Documentation

The detailed algorithm implementation report is available at:

`reports/Algorithm_Implementation_Report.md`

It explains the mathematical foundations, implementation approaches, testing, limitations, and possible improvements.

## Current Limitations

- Decision Tree currently focuses on classification.
- Logistic Regression currently supports binary classification.
- The neural network uses a sigmoid activation function and binary classification output.
- Polynomial feature generation currently uses powers of individual input features.

## Future Improvements

Potential extensions include:

- Additional optimization algorithms such as Momentum, RMSProp, and Adam.
- Batch Normalization and Dropout.
- More activation functions.
- Additional model evaluation metrics.
- Support for multiclass classification.

## Author

**Nithan**  

IIT (ISM) Dhanbad  

Chemical Engineering

26JE0532

 26je0532@iitism.ac.in

 8072698640

 GitHub: https://github.com/Nithan-002