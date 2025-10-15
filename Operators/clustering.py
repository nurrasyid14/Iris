# Operators/clustering.py

import math
import random

class KMeans:
    def __init__(self, k=3, max_iter=100, tol=1e-4):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.centroids = []
        self.labels_ = []

    def fit(self, X):
        # Randomly initialize centroids
        self.centroids = random.sample(X, self.k)

        for _ in range(self.max_iter):
            clusters = [[] for _ in range(self.k)]
            for point in X:
                distances = [self._euclidean(point, c) for c in self.centroids]
                cluster_idx = distances.index(min(distances))
                clusters[cluster_idx].append(point)

            new_centroids = [
                self._mean(cluster) if cluster else self.centroids[i]
                for i, cluster in enumerate(clusters)
            ]

            shift = sum(self._euclidean(new_centroids[i], self.centroids[i]) for i in range(self.k))
            if shift < self.tol:
                break
            self.centroids = new_centroids

        # Final labels
        self.labels_ = [self._closest_cluster(x) for x in X]

    def predict(self, X):
        return [self._closest_cluster(x) for x in X]

    def _closest_cluster(self, point):
        distances = [self._euclidean(point, c) for c in self.centroids]
        return distances.index(min(distances))

    def _euclidean(self, a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _mean(self, points):
        n = len(points)
        if n == 0:
            return []
        return [sum(p[i] for p in points) / n for i in range(len(points[0]))]


class Hierarchical:
    def __init__(self, n_clusters=2):
        self.n_clusters = n_clusters
        self.labels_ = []

    def fit(self, X):
        clusters = [[x] for x in X]
        while len(clusters) > self.n_clusters:
            min_dist = float('inf')
            pair = (0, 0)
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    dist = self._cluster_distance(clusters[i], clusters[j])
                    if dist < min_dist:
                        min_dist = dist
                        pair = (i, j)

            i, j = pair
            merged = clusters[i] + clusters[j]
            clusters = [c for idx, c in enumerate(clusters) if idx not in pair]
            clusters.append(merged)

        self.labels_ = [None] * len(X)
        for cluster_id, cluster in enumerate(clusters):
            for point in cluster:
                idx = X.index(point)
                self.labels_[idx] = cluster_id

    def _cluster_distance(self, c1, c2):
        return min(self._euclidean(p1, p2) for p1 in c1 for p2 in c2)

    def _euclidean(self, a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# --- KNN Implementations ---

class KNN:
    def __init__(self, k=3):
        self.k = k
        self.X_train = []
        self.y_train = []

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = []
        for x in X:
            neighbors = self._get_neighbors(x)
            # Majority vote
            labels = [label for _, label in neighbors]
            pred = max(set(labels), key=labels.count)
            predictions.append(pred)
        return predictions

    def _get_neighbors(self, x):
        distances = [(self._euclidean(x, xt), yt) for xt, yt in zip(self.X_train, self.y_train)]
        distances.sort(key=lambda tup: tup[0])
        return distances[:self.k]

    def _euclidean(self, a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# Predefined 3NN and 5NN wrappers
class ThreeNN(KNN):
    def __init__(self):
        super().__init__(k=3)


class FiveNN(KNN):
    def __init__(self):
        super().__init__(k=5)
