# Machine Learning Library — Algorithm Implementation Report

**Project:** Design and Implementation of a Machine Learning Library from Scratch  
**Primary Language:** Python  
**Core Library:** NumPy  
**Student:** Nithan  
**Institution:** IIT (ISM) Dhanbad

---

# 1. Introduction

The objective of this project is to design and implement a machine learning library from scratch using Python and NumPy, without relying on established machine learning frameworks such as Scikit-learn or TensorFlow for core algorithm implementations.

The project focuses on understanding the mathematical foundations of machine learning algorithms and translating those concepts into functional Python implementations.

The library includes seven machine learning algorithms covering supervised and unsupervised learning, along with six evaluation metrics for measuring model performance.

# 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| NumPy | Numerical computation and matrix operations |
| Pandas | Data manipulation support |
| Matplotlib | Data visualization |
| Jupyter Notebook | Interactive demonstrations |
| Git and GitHub | Version control and project hosting |

The core machine learning algorithms and metrics are implemented using NumPy.

# 3. Implemented Algorithms

## 3.1 Linear Regression

**Category:** Supervised Learning — Regression

Linear Regression predicts a continuous target variable using a linear relationship between input features and the output.

The mathematical model is:

$$
\hat{y} = Xw + b
$$

Where:

- $X$ represents the input features.
- $w$ represents the model weights.
- $b$ represents the bias.
- $\hat{y}$ represents the predicted output.

**Implementation approach:**

1. Initialize weights and bias to zero.
2. Calculate predictions using the linear equation.
3. Calculate the prediction error.
4. Compute gradients of the Mean Squared Error.
5. Update weights and bias using gradient descent.
6. Repeat for the specified number of iterations.

The implementation supports both single-feature and multiple-feature inputs.

## 3.2 Polynomial Regression

**Category:** Supervised Learning — Regression

Polynomial Regression extends linear regression by transforming input features into polynomial features.

For a single input variable, the model can be expressed as:

$$
\hat{y} = w_1x + w_2x^2 + \cdots + w_dx^d + b
$$

Where $d$ represents the polynomial degree.

**Implementation approach:**

1. Transform input features into polynomial powers.
2. Generate a transformed feature matrix.
3. Use the Linear Regression implementation to train the model.
4. Generate predictions using the transformed inputs.

The implementation reuses the Linear Regression class.

## 3.3 Logistic Regression

**Category:** Supervised Learning — Classification

Logistic Regression is used for binary classification.

It uses the sigmoid activation function to convert linear outputs into probabilities.

$$
\sigma(z) = \frac{1}{1+e^{-z}}
$$

The linear combination is:

$$
z = Xw+b
$$

**Implementation approach:**

1. Initialize weights and bias.
2. Calculate the linear output.
3. Apply the sigmoid function.
4. Calculate gradients using the difference between predicted probabilities and actual labels.
5. Update parameters using gradient descent.
6. Classify samples using a configurable probability threshold.

The implementation also provides probability predictions through `predict_proba()`.

## 3.4 Dynamic Neural Network

**Category:** Supervised Learning — Neural Networks

A neural network consists of input, hidden and output layers.

This implementation supports a variable number of layers and neurons, defined through the `layer_sizes` parameter.

For example:

`[2, 4, 3, 1]`

This architecture contains:

- 2 input neurons.
- 4 neurons in the first hidden layer.
- 3 neurons in the second hidden layer.
- 1 output neuron.

**Activation functions**

Hidden layers use the hyperbolic tangent activation function:

$$
\tanh(z)
$$

The output layer uses the sigmoid function:

$$
\sigma(z) = \frac{1}{1+e^{-z}}
$$

**Implementation approach:**

1. Initialize weights and biases for every layer.
2. Perform forward propagation.
3. Calculate binary cross-entropy loss.
4. Perform backpropagation to calculate gradients.
5. Update weights and biases using gradient descent.
6. Repeat the process for the specified training iterations.

The implementation supports binary classification with one output neuron.

An XOR dataset was used to demonstrate the network's ability to learn a nonlinear classification pattern.

## 3.5 Decision Tree Classifier

**Category:** Supervised Learning — Classification

A Decision Tree makes predictions by recursively splitting the dataset based on feature values.

This implementation uses Gini impurity to evaluate potential splits.

$$
Gini = 1-\sum_{i=1}^{C}p_i^2
$$

Where $p_i$ represents the proportion of samples belonging to class $i$.

**Implementation approach:**

1. Calculate the Gini impurity of the current dataset.
2. Evaluate candidate feature thresholds.
3. Calculate the weighted impurity after each split.
4. Select the split that produces the greatest impurity reduction.
5. Recursively build left and right subtrees.
6. Predict using the resulting tree structure.

## 3.6 K-Nearest Neighbors (KNN)

**Category:** Supervised Learning — Classification

KNN classifies a new sample using the labels of its nearest training samples.

It uses Euclidean distance:

$$
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
$$

**Implementation approach:**

1. Store the training features and labels.
2. Calculate the distance between a new sample and every training sample.
3. Identify the K nearest neighbors.
4. Determine the most frequent class among those neighbors.
5. Return the majority-vote prediction.

The number of neighbors is configurable through the `k` parameter.

## 3.7 K-Means Clustering

**Category:** Unsupervised Learning — Clustering

K-Means groups data points into a specified number of clusters based on their distances from cluster centroids.

**Implementation approach:**

1. Initialize centroids by randomly selecting training samples.
2. Calculate distances between samples and centroids.
3. Assign each sample to its nearest centroid.
4. Recalculate centroids using the mean of assigned samples.
5. Repeat until centroid movement falls below the tolerance or the maximum iteration count is reached.

The implementation also calculates inertia:

$$
Inertia = \sum_{i=1}^{n}\|x_i-\mu_{c_i}\|^2
$$

Where $\mu_{c_i}$ represents the centroid assigned to sample $i$.

# 4. Evaluation Metrics

Six evaluation metrics were implemented independently.

## 4.1 Regression Metrics

### Mean Absolute Error (MAE)

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

Measures the average absolute prediction error.

### Mean Squared Error (MSE)

$$
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

Measures the average squared prediction error.

### R² Score

$$
R^2 = 1-\frac{SS_{res}}{SS_{tot}}
$$

Measures how well the model explains the variation in the target variable.

## 4.2 Classification Metrics

### Accuracy

$$
Accuracy = \frac{\text{Correct Predictions}}{\text{Total Predictions}}
$$

Measures the proportion of correct predictions.

### Balanced Accuracy

Calculated as the average recall across the actual classes.

$$
Balanced\ Accuracy = \frac{1}{C}\sum_{i=1}^{C}Recall_i
$$

### F1 Score

$$
F1 = 2\times\frac{Precision\times Recall}{Precision+Recall}
$$

Measures the balance between precision and recall.

The implementation supports binary and macro F1 averaging.

# 5. Testing and Validation

Each algorithm was tested independently using sample datasets.

The project contains eight test files covering:

1. Linear Regression
2. Polynomial Regression
3. Logistic Regression
4. Decision Tree
5. KNN
6. K-Means
7. Neural Network
8. Evaluation Metrics

All eight test files executed successfully.

## 5.1 Neural Network XOR Experiment

The neural network was tested using the XOR dataset.

| Input | Expected Output | Predicted Output |
|---|---:|---:|
| [0, 0] | 0 | 0 |
| [0, 1] | 1 | 1 |
| [1, 0] | 1 | 1 |
| [1, 1] | 0 | 0 |

**Architecture:** `[2, 4, 3, 1]`

**Final training loss:** `0.000507620640951925`

All four predictions were correct.

## 5.2 K-Means Experiment

A dataset containing nine points was divided into three clusters.

**Observed inertia:** `4.0`

The clustering results were visualized using a scatter plot with centroid markers.

## 5.3 Evaluation Metrics Experiment

The following sample results were obtained:

| Metric | Result |
|---|---:|
| MAE | 0.5 |
| MSE | 0.375 |
| R² Score | 0.948608 |
| Accuracy | 0.666667 |
| Balanced Accuracy | 0.666667 |
| F1 Score | 0.666667 |

## 5.4 Demonstration Notebook

A Jupyter Notebook named `ML_Library_Demonstration.ipynb` was created.

It demonstrates all seven algorithms and six evaluation metrics with sample datasets, predictions, printed results and visualizations.

# 6. Project Structure

The project is organized into modular Python packages.

```text
numpy-ml-library/
│
├── numpyml/
│   ├── linear_model/
│   │   ├── linear_regression.py
│   │   ├── polynomial_regression.py
│   │   └── logistic_regression.py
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
│   ├── neural_network/
│   │   └── neural_network.py
│   │
│   └── metrics/
│       ├── regression.py
│       └── classification.py
│
├── tests/
├── notebooks/
│   └── ML_Library_Demonstration.ipynb
│
├── reports/
│   └── Algorithm_Implementation_Report.md
│
├── requirements.txt
└── README.md
```

# 7. Limitations

The current implementation has several limitations:

- Polynomial feature transformation does not generate interaction terms between different input features.
- Logistic Regression supports binary classification.
- The neural network supports one sigmoid output neuron and binary classification.
- Decision Tree functionality is focused on classification.
- KNN uses Euclidean distance and majority voting.
- K-Means uses random sample initialization rather than advanced initialization methods.
- Model hyperparameters generally require manual selection.

These limitations provide opportunities for future development.

# 8. Future Improvements

Potential improvements include:

1. Implementing optimization algorithms such as Momentum, RMSProp and Adam.
2. Adding regularization techniques.
3. Supporting multiclass neural networks.
4. Implementing Batch Normalization and Dropout.
5. Improving initialization methods for clustering.
6. Adding model validation and hyperparameter tuning.
7. Expanding the library with additional machine learning algorithms.

# 9. Conclusion

This project successfully implements seven machine learning algorithms and six evaluation metrics from scratch using Python and NumPy.

The implementations demonstrate important machine learning concepts, including gradient descent, feature transformation, backpropagation, distance-based classification, impurity-based splitting and centroid-based clustering.

Independent test files and a Jupyter demonstration notebook were created to validate the functionality of the library.

The project provides a modular foundation for understanding and extending machine learning algorithms without depending on established machine learning frameworks for their core implementations.
