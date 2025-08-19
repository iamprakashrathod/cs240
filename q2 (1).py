import numpy as np

class LDA:
    def __init__(self, k):
        self.n_components = k
        self.linear_discriminants = None

    def fit(self, X, y):
        n, d, _ = X.shape
        X_flat = X.reshape(n, -1)  # Flatten the feature matrices
        
        # Compute class-wise means
        class_means = []
        for label in np.unique(y):
            class_means.append(np.mean(X_flat[y == label], axis=0))
        class_means = np.array(class_means)

        # Calculate within-class scatter matrix
        within_class_scatter_matrix = np.zeros((d*d, d*d))
        for label, mean in zip(np.unique(y), class_means):
            class_scatter_matrix = np.zeros((d*d, d*d))
            for row in X_flat[y == label]:
                deviation = row - mean
                class_scatter_matrix += np.outer(deviation, deviation)
            within_class_scatter_matrix += class_scatter_matrix

        # Add regularization to within-class scatter matrix
        lambda_ = 1e-4  # Regularization parameter (adjust as needed)
        within_class_scatter_matrix += lambda_ * np.eye(d*d)

        # Calculate between-class scatter matrix
        overall_mean = np.mean(X_flat, axis=0)
        between_class_scatter_matrix = np.zeros((d*d, d*d))
        for mean in class_means:
            deviation = mean - overall_mean
            between_class_scatter_matrix += np.outer(deviation, deviation)

        # Solve the eigenvalue problem to obtain linear discriminants
        eigen_vals, eigen_vecs = np.linalg.eig(np.linalg.inv(within_class_scatter_matrix).dot(between_class_scatter_matrix))
        
        # Sort eigenvalues and select top k eigenvectors
        eigen_pairs = [(np.abs(eigen_vals[i]), eigen_vecs[:,i]) for i in range(len(eigen_vals))]
        eigen_pairs = sorted(eigen_pairs, key=lambda k: k[0], reverse=True)
        self.linear_discriminants = np.hstack([eigen_pairs[i][1].reshape(d*d, 1) for i in range(self.n_components)])

        return self.linear_discriminants

    def transform(self, X, w):
        n, d, _ = X.shape
        X_flat = X.reshape(n, -1)  # Flatten the feature matrices
        return np.dot(X_flat, w)
