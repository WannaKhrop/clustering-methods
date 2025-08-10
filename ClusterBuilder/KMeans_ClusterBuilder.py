from ClusterBuilder.ClusterBuilder import ClusterBuilder

import numpy as np
from time import time
from typing import Union

class KMeans_ClusterBuilder(ClusterBuilder):
    """
    KMeans clustering algorithm implementation.

    Attributes
    ----------
    n_clusters : int
        Number of clusters to form.
    centers : np.ndarray
        Centers of the clusters, shape (n_features, n_clusters).
    """
    
    def fit(
            self, 
            X: np.ndarray, 
            centers: Union[np.ndarray, None] = None,
            eps: float = 1e-6, 
            n_iters: int = 1000,
            verbose: bool = False,
        ):
        """
        Fit the KMeans model to the data.
        
        Parameters
        ----------
        X : np.ndarray
            Input data of shape (n_samples, n_features).
        centers : np.ndarray, optional
            Initial centers of shape (n_features, n_clusters). If None, centers will be identified from the data.
        eps : float, optional
            Tolerance for convergence. The algorithm stops when the change in centers is less than eps.
        n_iters : int, optional
            Maximum number of iterations to run the algorithm.
        verbose : bool, optional
            If True, prints the learning progress and history of cluster assignments.
        
        Raises
        ------
        AssertionError
            If the shape of centers does not match the expected shape based on the input data.

        Returns
        -------
        list[np.ndarray]
            History of cluster assignments at each iteration if verbose is True, otherwise an empty list.
        """
        # validate input data
        if centers is not None:
            assert centers.shape == (X.shape[1], self.n_clusters), f'Centers must have shape = {(self.n_clusters, X.shape[1], 1)}'
        else:
            centers = self._identify_centers(X)
            centers = np.array(np.split(centers, self.n_clusters, axis=1))
            
        # basic initialization
        delta: float = 2 * eps
        n_iter: int = 0
        start_time: float = time()
        self.centers: np.ndarray = centers
        history: list[np.ndarray] = list()

        while delta > eps and n_iter < n_iters:
            delta = self._learning_iteration(X)
            n_iter += 1

            if verbose:
                history.append(self.predict(X))
            
        print('Learning time = {} sec.'.format(round(time() - start_time, 2)))
        print('Number of iterations = {}'.format(n_iter))
        print('Last changes = {}'.format(round(delta, 6)))

        return history
        

    def _learning_iteration(self, X: np.ndarray) -> float:
        """Perform one iteration of the KMeans algorithm to update cluster centers."""
        # perform one iteration of the KMeans algorithm to update cluster centers.
        cluster_results = self.predict(X)
        new_centers = np.copy(self.centers)
        
        # update centers based on the mean of the points assigned to each cluster
        for i_cluster in range(self.n_clusters):
            mask = (cluster_results == i_cluster)
            new_centers[i_cluster] = np.mean(X[mask], axis=0).reshape(X.shape[1], 1)
        
        # calculate the change in centers
        delta = np.linalg.norm(self.centers - new_centers)
        self.centers = new_centers
        
        return delta


    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the cluster assignments for the input data."""
        # create a 3D array where each slice corresponds to a cluster center
        data = np.repeat(X.T.reshape(1, X.shape[1], X.shape[0]), self.n_clusters, axis=0)
        
        # calculate the squared distances from each point to each cluster center
        distances = (data - self.centers) ** 2
        distances = np.sum(distances, axis=1)
        
        return np.argmin(distances, axis=0)
    
    
    def get_centers(self) -> dict[int, np.ndarray]:
        """Get the cluster centers as a dictionary."""
        return dict(zip(range(self.n_clusters), self.centers))
