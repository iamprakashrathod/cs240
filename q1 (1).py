import pickle as pkl
import numpy as np

def pca(X: np.array, k: int) -> np.array:
    """
    X is an (N,a,b) array comprising N images, each of size (a,b).
    Return (a*b,k) np array comprising the k normalised basis vectors comprising the k-dimensional subspace for all images
    where the first column must be the most relevant principal component and so on
    """
    # TODO
    N, a, b = X.shape
    X_reshaped = X.reshape(N,-1)
    mean_image = np.mean(X_reshaped, axis=0)# Compute the mean image
    centered_data = X_reshaped - mean_image # Center the data
    covariance_matrix = np.cov(centered_data, rowvar=False) # Compute the covariance matrix
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)  # Perform eigen decomposition
    sorted_indices = np.argsort(eigenvalues)[::-1] # Sort eigenvectors based on eigenvalues
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    top_k_eigenvectors = sorted_eigenvectors[:, :k]# Select the top k eigenvectors
    normalized_basis = top_k_eigenvectors / np.linalg.norm(top_k_eigenvectors, axis=0) # Normalize eigenvectors
    return normalized_basis

    #END TODO
    

def projection(X: np.array, basis: np.array):
    """
    X is an (N,a,b) array comprising N images, each of size (a,b).
    basis is an (a*b,k) array comprising of k normalised vectors
    Return (n,k) np array comprising the k dimensional projections of the N images on the normalised basis vectors
    """
    # TODO
    N, a, b = X.shape
    X_reshaped = X.reshape(N, a * b)

    # Project data onto basis
    projections = np.dot(X_reshaped, basis)

    return projections
    # END TODO
    