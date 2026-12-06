# NumPy ML Library

A machine learning library built from scratch using **Python and NumPy**, implementing fundamental machine learning algorithms and evaluation metrics without relying on high-level machine learning frameworks such as Scikit-learn or TensorFlow.

## Project Overview

This project implements core supervised and unsupervised machine learning algorithms to understand their mathematical foundations, internal workings and practical applications.

The library includes regression, classification, clustering and neural network implementations, along with evaluation metrics and a demonstration notebook containing experiments and visualizations.

The neural network module also supports multiple optimization algorithms and regularization techniques.

## Implemented Algorithms

### Supervised Learning

| Algorithm | Description |
|---|---|
| Linear Regression | Predicts continuous values using a linear relationship. |
| Polynomial Regression | Models nonlinear relationships using polynomial features. |
| Logistic Regression | Performs binary classification using the sigmoid function. |
| Decision Tree Classifier | Classifies data using feature-based decision rules. |
| K-Nearest Neighbors (KNN) | Classifies samples using the nearest training examples. |
| Dynamic Neural Network | Supports configurable layers and neurons with forward propagation and backpropagation. |

### Unsupervised Learning

| Algorithm | Description |
|---|---|
| K-Means Clustering | Groups data into clusters using centroid-based optimization. |

## Neural Network Enhancements

The neural network module supports multiple optimization algorithms and regularization techniques.

### Optimization Algorithms

- **SGD:** Standard Stochastic Gradient Descent.
- **Momentum:** Uses previous gradients to accelerate optimization.
- **RMSProp:** Adapts learning rates using moving averages of squared gradients.
- **Adam:** Combines momentum and adaptive learning rates.

### Regularization and Training Improvements

- **Dropout:** Randomly disables a fraction of hidden neurons during training to help reduce overfitting.
- **Batch Normalization:** Normalizes hidden-layer activations using batch statistics to improve training stability.

### Example

```python
from numpyml.neural_network import NeuralNetwork

model = NeuralNetwork(
    layer_sizes=[2, 8, 1],
    learning_rate=0.01,
    n_iters=10000,
    optimizer="adam",
    dropout_rate=0.2,
    batch_normalization=True
)
```

### Supported Optimizers

`sgd`, `momentum`, `rmsprop`, `adam`

## Evaluation Metrics

The library includes the following evaluation metrics.

### Regression Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

### Classification Metrics

- Accuracy
- Balanced Accuracy
- F1 Score

## Experimental Demonstrations

The project includes a Jupyter Notebook demonstrating the implemented algorithms and their behavior.

Some experiments include:

- Regression predictions and visualizations.
- Classification using Logistic Regression, Decision Trees and KNN.
- Nonlinear classification using a neural network on the XOR dataset.
- Comparison of SGD, Momentum, RMSProp and Adam.
- Dropout and Batch Normalization demonstrations.
- K-Means clustering with centroid visualization.
- Evaluation of regression and classification models.

### Neural Network XOR Experiment

The neural network was tested on the XOR dataset:

| Input | Expected Output |
|---|---:|
| [0, 0] | 0 |
| [0, 1] | 1 |
| [1, 0] | 1 |
| [1, 1] | 0 |

All four supported optimizers successfully learned the XOR mapping in the demonstrated experiment.

### Optimizer Comparison

The following final losses were obtained in the XOR experiment:

| Optimizer | Final Loss |
|---|---:|
| SGD | 0.007084 |
| Momentum | 0.000418 |
| RMSProp | 0.000000000021 |
| Adam | 0.000000185 |

These results demonstrate different convergence behavior for the tested configuration.

## Technologies Used

- Python
- NumPy
- Matplotlib
- Jupyter Notebook
- Git and GitHub

## Project Structure

```text
numpy-ml-library/
│
├── numpyml/
│   ├── linear_model/
│   │   ├── linear_regression.py
│   │   ├── polynomial_regression.py
│   │   └── logistic_regression.py
│   │
│   ├── neural_network/
│   │   ├── neural_network.py
│   │   ├── optimizers.py
│   │   ├── dropout.py
│   │   └── batch_normalization.py
│   │
│   ├── tree/
│   │   └── decision_tree.py
│   │
│   ├── neighbors/
│   │   └── knn.py
│   │
│   ├── cluster/
│   │   └── kmeans.py
│   │
│   └── metrics/
│
├── tests/
│   ├── test_linear_regression.py
│   ├── test_polynomial_regression.py
│   ├── test_logistic_regression.py
│   ├── test_neural_network.py
│   ├── test_neural_network_features.py
│   ├── test_optimizers.py
│   ├── test_dropout.py
│   ├── test_batch_normalization.py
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
    echo ""
    echo "Running $file"
    PYTHONPATH=. python "$file" || break
done
```

The project currently contains 12 test files covering the algorithms, evaluation metrics, optimizers, Dropout and Batch Normalization.

All 12 test files were executed successfully during validation.

## Demonstration Notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

`notebooks/ML_Library_Demonstration.ipynb`

The notebook includes:

- Algorithm explanations and mathematical foundations.
- Code demonstrations.
- Model predictions.
- Neural network experiments.
- Optimizer comparisons.
- Dropout and Batch Normalization demonstrations.
- Data visualizations.
- Evaluation metrics.

## Documentation

The detailed algorithm implementation report is available at:

`reports/Algorithm_Implementation_Report.md`

It explains the mathematical foundations, implementation approaches, experimental results, testing, limitations and possible improvements.

## Current Limitations

- Decision Tree currently focuses on classification.
- Logistic Regression currently supports binary classification.
- The neural network supports a limited set of activation functions and classification configurations.
- Polynomial feature generation currently uses powers of individual input features.
- The library is primarily intended for educational purposes and is not optimized for large-scale datasets.

## Future Improvements

Potential extensions include:

- Support for multiclass classification.
- Additional activation and loss functions.
- Improved K-Means initialization.
- Hyperparameter tuning and model validation.
- Additional machine learning algorithms.
- Improved computational efficiency.
- More comprehensive benchmarking.

## Author

**Nithan**

IIT (ISM) Dhanbad  
Chemical Engineering

GitHub: https://github.com/Nithan-002

