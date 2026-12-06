
import numpy as np
from numpyml.cluster.kmeans import KMeans

# Three clearly separated groups of points
X = np.array([
    [1, 1],
    [1.5, 2],
    [2, 1.5],

    [8, 8],
    [8.5, 9],
    [9, 8.5],

    [15, 1],
    [15.5, 2],
    [16, 1.5]
])

# Create and train K-Means
model = KMeans(
    n_clusters=3,
    max_iters=100,
    random_state=42
)

labels = model.fit_predict(X)

print("Cluster labels:", labels)
print("Centroids:")
print(model.centroids)
print("Inertia:", model.inertia)

# Check that three clusters were identified
assert len(np.unique(labels)) == 3

# Check that each group belongs to one cluster
assert len(np.unique(labels[:3])) == 1
assert len(np.unique(labels[3:6])) == 1
assert len(np.unique(labels[6:])) == 1

# Check predictions for new points
new_points = np.array([
    [1.2, 1.5],
    [8.2, 8.5],
    [15.2, 1.5]
])

new_labels = model.predict(new_points)
print("New point cluster labels:", new_labels)

assert len(np.unique(new_labels)) == 3

print("K-Means test passed!")
