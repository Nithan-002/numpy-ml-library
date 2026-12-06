# NumPy ML Library
## Algorithm Implementation Report

## 1. Introduction

The NumPy ML Library is a machine learning library developed from scratch using Python and NumPy.

The primary objective of this project is to understand and implement fundamental machine learning algorithms without depending on high-level machine learning frameworks such as Scikit-learn or TensorFlow.

The project focuses on understanding the mathematical foundations, internal working mechanisms, optimization techniques and evaluation methods used in machine learning.

The library currently implements seven machine learning algorithms along with evaluation metrics and additional neural network optimization and regularization techniques.

## 2. Technologies Used

The project uses the following technologies:

- **Python:** Main programming language.
- **NumPy:** Numerical computations, matrix operations and mathematical implementation.
- **Matplotlib:** Data visualization and plotting.
- **Jupyter Notebook:** Interactive demonstrations and experiments.
- **Pytest / Python test scripts:** Testing individual implementations.
- **Git and GitHub:** Version control and project management.

## 3. Project Structure

The project is organized into separate modules to maintain modularity and make the implementations easier to understand and extend.

```text
numpy-ml-library/
│
├── numpyml/
│   ├── linear_model/
│   │   ├── __init__.py
│   │   ├── linear_regression.py
│   │   ├── polynomial_regression.py
│   │   └── logistic_regression.py
│   │
│   ├── neural_network/
│   │   ├── __init__.py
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
│       └── __init__.py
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
├── README.md
└── requirements.txt
```

## 4. Algorithm Implementation

This section describes the mathematical foundations and implementation approaches used to develop the machine learning algorithms.

All seven algorithms were implemented using Python and NumPy.

### 4.1 Linear Regression

Linear Regression is a supervised learning algorithm used to predict continuous numerical values.

It models the relationship between input features and the target variable using a linear equation:

$$
\hat{y}=Xw+b
$$

Where:

- \(X\) represents the input features.
- \(w\) represents the model weights.
- \(b\) represents the bias.
- \(\hat{y}\) represents the predicted output.

**Cost Function**

The model minimizes Mean Squared Error:

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

**Implementation**

The implementation uses NumPy matrix operations and Gradient Descent.

The steps include:

1. Initializing weights and bias.
2. Computing predictions.
3. Calculating Mean Squared Error.
4. Computing gradients with respect to weights and bias.
5. Updating parameters using Gradient Descent.
6. Repeating the process for the specified number of iterations.

The implementation supports multiple input features.

### 4.2 Polynomial Regression

Polynomial Regression extends Linear Regression by introducing polynomial features to model nonlinear relationships.

For a single input feature, the model can be represented as:

$$
\hat{y}=w_0+w_1x+w_2x^2+\cdots+w_dx^d
$$

Where:

- \(x\) is the input feature.
- \(d\) is the polynomial degree.
- \(w_0,w_1,\ldots,w_d\) are the model parameters.

**Implementation**

The original input features are transformed into polynomial features.

For example, a degree-three transformation produces:

$$
X_{\text{poly}}=[1,x,x^2,x^3]
$$

The transformed features are then used with the Linear Regression implementation.

The model learns its parameters by minimizing Mean Squared Error using Gradient Descent.

This allows nonlinear patterns to be fitted using a linear learning procedure on transformed features.

### 4.3 Logistic Regression

Logistic Regression is a supervised learning algorithm primarily used for binary classification.

It predicts the probability that an input belongs to a particular class.

First, a linear combination of the input features is calculated:

$$
z=Xw+b
$$

The sigmoid activation function converts this value into a probability:

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

The predicted probability is:

$$
\hat{y}=\sigma(Xw+b)
$$

**Cost Function**

Binary Cross-Entropy is used as the loss function:

$$
L=-\frac{1}{n}\sum_{i=1}^{n}
[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)]
$$

**Implementation**

The implementation includes:

1. Initializing weights and bias.
2. Computing the linear output.
3. Applying the sigmoid function.
4. Calculating Binary Cross-Entropy loss.
5. Computing gradients.
6. Updating parameters using Gradient Descent.
7. Converting predicted probabilities into class labels using a classification threshold.

The implementation supports binary classification tasks.

### 4.4 Neural Network

The Neural Network module implements a feedforward neural network capable of learning nonlinear relationships.

The network consists of an input layer, one or more hidden layers and an output layer.

**Forward Propagation**

For each layer, the weighted sum is calculated as:

$$
Z^{(l)}=A^{(l-1)}W^{(l)}+b^{(l)}
$$

The activation function is then applied:

$$
A^{(l)}=f(Z^{(l)})
$$

Where:

- \(A^{(l-1)}\) represents the previous layer's activations.
- \(W^{(l)}\) represents the weights.
- \(b^{(l)}\) represents the bias.
- \(f\) represents the activation function.

The implementation supports ReLU and sigmoid activation functions.

**Backpropagation**

Backpropagation calculates gradients by propagating the error backwards through the network.

The parameters are updated to minimize the loss function.

For a parameter \(\theta\), the basic Gradient Descent update is:

$$
\theta_{\text{new}}=\theta_{\text{old}}-\eta
\frac{\partial L}{\partial\theta}
$$

Where:

- \(\eta\) is the learning rate.
- \(L\) is the loss function.

**Implementation**

The neural network supports:

1. Configurable network architecture through layer sizes.
2. Forward propagation.
3. Backpropagation.
4. ReLU and sigmoid activation functions.
5. Gradient-based parameter updates.
6. Configurable learning rate and training iterations.
7. Multiple optimization algorithms.
8. Dropout regularization.
9. Batch Normalization.

The XOR dataset was used to demonstrate the network's ability to learn nonlinear classification patterns.

### 4.5 Decision Tree Classifier

A Decision Tree is a supervised learning algorithm that classifies data by recursively splitting it based on feature values.

The algorithm selects splits that improve the purity of the resulting groups.

**Gini Impurity**

The implementation uses Gini Impurity to evaluate potential splits:

$$
Gini=1-\sum_{i=1}^{C}p_i^2
$$

Where:

- \(C\) is the number of classes.
- \(p_i\) is the proportion of samples belonging to class \(i\).

**Gini Gain**

The quality of a split is measured by the reduction in impurity:

$$
GiniGain=Gini(parent)-Gini(children)
$$

**Implementation**

The Decision Tree Classifier was implemented recursively.

The implementation includes:

1. Evaluating possible feature-based splits.
2. Calculating Gini impurity.
3. Selecting the split with the highest Gini Gain.
4. Recursively creating left and right child nodes.
5. Stopping when the stopping conditions are reached.
6. Predicting class labels by traversing the tree.

The implementation supports configurable tree depth and minimum samples required for splitting.

### 4.6 K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised learning algorithm used for classification.

It classifies a new data point based on the majority class among its \(k\) nearest training samples.

**Euclidean Distance**

The distance between two data points is calculated using:

$$
d(x,y)=\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
$$

Where:

- \(x\) and \(y\) are two data points.
- \(n\) is the number of features.

**Implementation**

The implementation includes:

1. Storing the training dataset.
2. Calculating distances between the new sample and training samples.
3. Identifying the \(k\) nearest neighbors.
4. Collecting the corresponding class labels.
5. Predicting the majority class.

The value of \(k\) is configurable.

### 4.7 K-Means Clustering

K-Means is an unsupervised learning algorithm used to group similar data points into clusters.

The algorithm divides the dataset into \(k\) clusters based on the distance between data points and cluster centroids.

**Objective Function**

K-Means minimizes the within-cluster sum of squared distances, also known as inertia:

$$
J=\sum_{j=1}^{k}\sum_{x_i\in C_j}
\|x_i-\mu_j\|^2
$$

Where:

- \(k\) is the number of clusters.
- \(C_j\) represents cluster \(j\).
- \(\mu_j\) represents the centroid of cluster \(j\).

**Implementation**

The algorithm follows an iterative process:

1. Initializing cluster centroids.
2. Calculating distances between data points and centroids.
3. Assigning each data point to its nearest centroid.
4. Recalculating centroids using the mean of assigned data points.
5. Repeating the assignment and update steps until convergence or the maximum number of iterations is reached.

The implementation returns cluster assignments, centroids and inertia.

## 5. Neural Network Enhancements

The neural network module was extended with multiple optimization algorithms and regularization techniques to explore different approaches to training neural networks.

### 5.1 Optimization Algorithms

Four optimization algorithms are supported.

**1. Stochastic Gradient Descent (SGD)**

SGD updates model parameters using the current gradient:

$$
\theta_t=\theta_{t-1}-\eta g_t
$$

Where \(g_t\) is the current gradient.

**2. Momentum**

Momentum incorporates information from previous gradients to accelerate optimization.

$$
v_t=\beta v_{t-1}+g_t
$$

$$
\theta_t=\theta_{t-1}-\eta v_t
$$

Where \(\beta\) is the momentum coefficient.

**3. RMSProp**

RMSProp adjusts the learning rate for individual parameters using an exponentially weighted average of squared gradients.

$$
s_t=\beta s_{t-1}+(1-\beta)g_t^2
$$

$$
\theta_t=\theta_{t-1}-
\frac{\eta g_t}{\sqrt{s_t}+\epsilon}
$$

**4. Adam**

Adam combines momentum and adaptive learning rates using first and second moment estimates.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias-corrected estimates are used for the parameter update:

$$
\theta_t=\theta_{t-1}-
\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

### 5.2 Dropout Regularization

Dropout is a regularization technique that randomly disables a fraction of neurons during training.

It helps reduce dependence on individual neurons and can help prevent overfitting.

The implementation uses inverted dropout, which scales the remaining activations during training.

The dropout rate is configurable.

### 5.3 Batch Normalization

Batch Normalization normalizes hidden-layer activations using the mean and variance of the current mini-batch.

The normalized activation is calculated as:

$$
\hat{x}=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

The normalized value is then scaled and shifted:

$$
y=\gamma\hat{x}+\beta
$$

Where:

- \(\mu\) is the batch mean.
- \(\sigma^2\) is the batch variance.
- \(\epsilon\) is a small numerical stability constant.
- \(\gamma\) is the learnable scaling parameter.
- \(\beta\) is the learnable shifting parameter.

Running statistics are maintained for inference.

### 5.4 Neural Network Configuration

The neural network supports configuration through optional parameters:

- `optimizer`: Selects the optimization algorithm.
- `dropout_rate`: Controls the dropout probability.
- `batch_normalization`: Enables or disables Batch Normalization.

An example configuration is:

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

The optimizer can be selected from `sgd`, `momentum`, `rmsprop` and `adam`.

## 6. Evaluation Metrics

The library includes several evaluation metrics for measuring model performance.

### 6.1 Mean Squared Error (MSE)

Measures the average squared difference between actual and predicted values.

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
$$

### 6.2 Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted values.

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

### 6.3 R-Squared Score

Measures how much of the variance in the target variable is explained by the model.

$$
R^2=1-\frac{\sum(y_i-\hat{y}_i)^2}
{\sum(y_i-\bar{y})^2}
$$

### 6.4 Accuracy

Measures the proportion of correctly classified samples.

$$
Accuracy=\frac{\text{Correct Predictions}}
{\text{Total Predictions}}
$$

### 6.5 Balanced Accuracy

Balanced Accuracy calculates the average recall across classes.

$$
Balanced\ Accuracy=
\frac{1}{C}\sum_{i=1}^{C}Recall_i
$$

This is useful when dealing with imbalanced classification datasets.

### 6.6 F1 Score

The F1 Score is the harmonic mean of precision and recall.

$$
F1=2\times\frac{Precision\times Recall}
{Precision+Recall}
$$

## 7. Experimental Demonstrations and Results

The Jupyter Notebook `ML_Library_Demonstration.ipynb` demonstrates the implemented algorithms using example datasets.

The notebook includes mathematical explanations, code demonstrations, model predictions and visualizations.

### 7.1 Regression Demonstrations

Linear Regression and Polynomial Regression were demonstrated using sample datasets.

The experiments show how the models learn relationships between input features and continuous target values.

### 7.2 Classification Demonstrations

Logistic Regression, Decision Tree and KNN were demonstrated using classification datasets.

The demonstrations include predicted labels and evaluation metrics.

### 7.3 Neural Network XOR Experiment

The XOR dataset was used to evaluate the neural network's ability to learn a nonlinear classification pattern.

The expected mapping is:

| Input | Expected Output |
|---|---:|
| [0, 0] | 0 |
| [0, 1] | 1 |
| [1, 0] | 1 |
| [1, 1] | 0 |

The neural network successfully learned the XOR mapping.

### 7.4 Optimizer Comparison

The four optimization algorithms were compared using the same XOR dataset and network configuration.

| Optimizer | Final Loss |
|---|---:|
| SGD | 0.007084 |
| Momentum | 0.000418 |
| RMSProp | 0.000000000021 |
| Adam | 0.000000185 |

All four optimizers successfully learned the XOR mapping in this experiment.

The results demonstrate how different optimization methods can produce different convergence behavior under the same experimental setup.

### 7.5 Dropout Experiment

The neural network was tested with and without Dropout.

| Configuration | Final Loss |
|---|---:|
| Without Dropout | 0.0000000883 |
| With Dropout | 0.0000064274 |

Both configurations successfully predicted the XOR outputs.

The experiment demonstrates that Dropout can be integrated into the training process. The lower loss without Dropout in this particular experiment does not mean Dropout is ineffective; its primary purpose is regularization and reducing overfitting.

### 7.6 Batch Normalization Experiment

The network was also tested with and without Batch Normalization.

| Configuration | Final Loss |
|---|---:|
| Without Batch Normalization | 0.0000001848 |
| With Batch Normalization | 0.0000006652 |

Both configurations successfully learned the XOR mapping.

This experiment demonstrates that Batch Normalization is integrated into the neural network implementation and can be enabled through configuration.

### 7.7 K-Means Demonstration

K-Means was demonstrated using a sample dataset containing three groups of points.

The implementation successfully assigned points to clusters and calculated their centroids.

The demonstrated centroids were:

```text
[
    [ 8.33333333,  8.66666667],
    [ 1.33333333,  1.66666667],
    [15.33333333,  1.66666667]
]
```

The resulting inertia was:

```text
4.0
```

A scatter plot was also generated to visualize the clusters and their centroids.

## 8. Testing and Validation

Testing was performed to verify the correctness of the individual algorithm implementations and the additional neural network components.

The project contains 12 test files covering:

1. Linear Regression.
2. Polynomial Regression.
3. Logistic Regression.
4. Neural Network.
5. Neural Network Features.
6. Optimizers.
7. Dropout.
8. Batch Normalization.
9. Decision Tree.
10. KNN.
11. K-Means.
12. Evaluation Metrics.

The tests verify important aspects such as:

- Correct model predictions.
- Parameter updates.
- Mathematical calculations.
- Model training behavior.
- Optimizer operations.
- Dropout forward and backward propagation.
- Batch Normalization forward and backward propagation.
- Different neural network configurations.

All 12 test files were executed successfully during the project validation.

## 9. Limitations

Although the library implements several fundamental machine learning algorithms, it has some limitations.

1. The implementations are primarily educational and are not optimized for large-scale datasets.
2. The library currently supports a limited set of machine learning algorithms.
3. Logistic Regression is currently focused on binary classification.
4. The Decision Tree implementation has limited functionality compared with production-grade libraries.
5. K-Means initialization and convergence can be improved.
6. The neural network does not yet provide the complete range of architectures and features available in established deep learning frameworks.
7. The experiments use relatively small demonstration datasets and do not establish general performance across real-world datasets.

## 10. Future Improvements

Potential improvements to the library include:

1. Supporting multiclass classification in Logistic Regression.
2. Improving K-Means centroid initialization.
3. Adding model validation and hyperparameter tuning.
4. Supporting additional activation and loss functions.
5. Expanding the library with more machine learning algorithms.
6. Improving computational efficiency for larger datasets.
7. Adding more comprehensive benchmark experiments.
8. Expanding automated testing for edge cases and numerical stability.

## 11. Conclusion

The NumPy ML Library demonstrates the implementation of fundamental machine learning algorithms from scratch using Python and NumPy.

The project covers regression, classification, clustering, neural networks and model evaluation.

Beyond implementing the basic algorithms, the neural network module was extended with four optimization algorithms, Dropout regularization and Batch Normalization.

The project helped develop a deeper understanding of the mathematical foundations of machine learning, gradient-based optimization, model training, regularization and evaluation.

The modular architecture, automated tests, experimental notebook and documentation provide a foundation for further development and expansion of the library.


**GitHub Repository:** https://github.com/Nithan-002/numpy-ml-library