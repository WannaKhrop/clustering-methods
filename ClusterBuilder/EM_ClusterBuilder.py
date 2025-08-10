from ClusterBuilder.ClusterBuilder import ClusterBuilder

import numpy as np
from time import time
import math
from typing import Union

class EM_ClusterBuilder(ClusterBuilder):
    """
    Class for building clusters using the Expectation-Maximization algorithm.
    
    Attributes
    ----------
    n_clusters: int
        Number of clusters to be formed.
    center_identification: Literal["k-means++", "random", "sharding"]
        Method for identifying initial cluster centers.
    d: int
        Dimensionality of the data.
    parameters: dict[int, tuple[float, np.ndarray, np.ndarray]]
        Dictionary containing parameters for each cluster, where the key is the cluster index.
        Each value is a tuple containing:
        - Prior probability of the cluster.
        - Mean of the cluster.
        - Covariance matrix of the cluster.
    """
    
    def _initialize_params(self, X: np.ndarray) -> dict[int, tuple[float, np.ndarray, np.ndarray]]:
        """
        Initialize parameters for the EM algorithm.
        
        Parameters
        ----------
        X : np.ndarray
            Input data for clustering.
        
        Returns
        -------
        dict[int, tuple[float, np.ndarray, np.ndarray]]
            Dictionary containing parameters for each cluster, where the key is the cluster index.
            Each value is a tuple containing:
            - Prior probability of the cluster.
            - Mean of the cluster.
            - Covariance matrix of the cluster.
        """

        parameters = {}
        # prior probabilities
        prior_probs = np.exp(np.random.normal(size=self.n_clusters))
        prior_probs = prior_probs / np.sum(prior_probs)
        
        # identify initial centers
        centers = self._identify_centers(X)
        centers = np.split(centers, self.n_clusters, axis=1)
        
        for i, center in zip(range(self.n_clusters), centers):
            # covariance matrix
            cov_matrix_param = np.random.normal(size=(self.d, self.d))
            cov_matrix_param = np.dot(cov_matrix_param, cov_matrix_param.T)
            
            # prior probability
            prior = prior_probs[i]
            
            # save parameters            
            parameters[i] = (prior, center, np.copy(cov_matrix_param))
        
        return parameters
    

    def fit(
            self, 
            X: np.ndarray, 
            p_distribution: Union[np.ndarray, None] = None, 
            eps: float = 1e-6, 
            n_iters: int = 1000,
            verbose: bool = False,
        ) -> list[np.ndarray]:
        """
        Fit the model to the data using the EM algorithm.

        Parameters
        ----------
        X : np.ndarray
            Input data for clustering.
        p_distribution : np.ndarray, optional
            Initial prior distribution for the clusters. If None, it will be initialized randomly.
        eps : float, optional
            Convergence threshold. The algorithm stops when the change in parameters is less than this value.
        n_iters : int = 1000
            Maximum number of iterations for the algorithm.
        verbose : bool, optional
            If True, returns the classification of each point in the dataset for each iteration.
        
        Returns
        -------
        list[np.ndarray]
            List of classifications for each point in the dataset for each iteration if verbose is True.
        """
        
        # initialize parameters
        self.d = X.shape[1]
        self.parameters = self._initialize_params(X)
        
        # check p_distribution
        if p_distribution is not None:
            assert p_distribution.shape == (self.n_clusters, ), 'p_distribution shape must be {}'.format((self.n_clusters, ))
            assert abs(p_distribution.sum() - 1) <= 1e-6, 'p_distribution is not a distribution.'
        
        # basic initialization
        delta: float = 2 * eps
        n_iter: int = 0
        start_time = time()
        data: np.ndarray = np.copy(X).T
        history: list[np.ndarray] = []
        
        while delta > eps and n_iter < n_iters:
            delta = self._learning_iteration(data, p_distribution)
            n_iter += 1

            if verbose:
                history.append(self.predict(X))
            
        print('Learning time = {} sec.'.format(round(time() - start_time, 2)))
        print('Number of iterations = {}'.format(n_iter))
        print('Last changes = {}'.format(round(delta, 6)))

        return history
    

    def _calculate_probability_for_cluster(self, data: np.ndarray, id_cluster: int) -> np.ndarray:
        """
        Calculate the probability of each point in the dataset belonging to a specific cluster.

        Parameters
        ----------
        data : np.ndarray
            Input data for clustering.
        id_cluster : int
            Index of the cluster for which to calculate the probabilities.
        
        Returns
        -------
        np.ndarray
            Probability of each point in the dataset belonging to the specified cluster.
        """

        # get parameters
        _, mean, cov = self.parameters[id_cluster]
        
        # calculate multipliers
        value_1 = (2 * math.pi) ** (-self.d / 2.0)
        value_2 = np.linalg.det(cov) ** (-0.5)
        
        # get inversed matrix and calculate last multiplier
        cov_inv = np.repeat(np.linalg.inv(cov).reshape(1, self.d, self.d), data.shape[1], axis=0)
        param = (data - mean).T.reshape(-1, 1, self.d)
        param_T = np.transpose(param, axes=(0, 2, 1))
        value_3 = np.matmul(np.matmul(param, cov_inv), param_T).squeeze()
        value_3 = np.exp(-0.5 * value_3)
        
        # return probability for each point
        return value_1 * value_2 * value_3
    

    def _calculate_probability(
            self, data: np.ndarray, 
            p_distribution: Union[np.ndarray, None] = None
        ) -> np.ndarray:
        """
        Calculate the probability of each point in the dataset belonging to each cluster.

        Parameters
        data : np.ndarray
            Input data for clustering.
        p_distribution : np.ndarray, optional
            Initial prior distribution for the clusters. If None, it will be initialized randomly.
    
        Returns
        -------
        np.ndarray
            Probability of each point in the dataset belonging to each cluster.
        """

        if p_distribution is None:
            prior = np.array(list(map(lambda value: value[0], self.parameters.values()))).reshape(-1, 1)
        else:
            prior = p_distribution.reshape(-1, 1)
        
        probabilities = []
        # calculate (P(cluster / point)) probability
        for i in range(self.n_clusters):
            probabilities.append(self._calculate_probability_for_cluster(data, id_cluster=i))
        # calculate P(point / cluster) * P(cluster) probability
        probabilities = np.vstack(probabilities) * prior
        # resulting P(cluster / point)
        probabilities = probabilities / np.sum(probabilities, axis=0)
        
        return probabilities
    

    def _learning_iteration(
            self, 
            data: np.ndarray, 
            p_distribution: Union[np.ndarray, None] = None,
        ) -> float:
        """
        Perform one iteration of the EM algorithm to update the parameters.

        Parameters
        ----------
        data : np.ndarray
            Input data for clustering.
        p_distribution : np.ndarray, optional
            Initial prior distribution for the clusters. If None, it will be initialized randomly.
        
        Returns
        -------
        float
            The maximum change in parameters across all clusters after this iteration.
        """
        # calculate probabilities
        probabilities = self._calculate_probability(data, p_distribution)
        
        # sum up probabilities for each cluster
        cluster_probs = np.sum(probabilities, axis=1)
        
        # calculate new_probs parameter
        new_probs = (cluster_probs / data.shape[1]) if p_distribution is None else p_distribution
        
        # calculate new mean parameter
        new_means = np.dot(data, probabilities.T) / cluster_probs
        
        # calculate new cov_matrix parameter and update parameters for each cluster
        delta = 0.0
        for i in range(self.n_clusters):
            # calculate new covariance matrix
            elements = data - self.parameters[i][1]
            elements = elements.T.reshape(data.shape[1], data.shape[0], 1)
            elements = np.matmul(elements, np.transpose(elements, axes=(0, 2, 1)))
 
            new_cov = np.sum(elements * probabilities[i].reshape(data.shape[1], 1, 1), axis=0) / cluster_probs[i]
            
            # recalculate delta
            norm_func = np.linalg.norm
            delta = max(
                delta, 
                norm_func(self.parameters[i][0] - new_probs[i]) + 
                norm_func(self.parameters[i][1] - new_means[:, i].reshape(-1, 1)) + 
                norm_func(self.parameters[i][2] - new_cov)
            )
            
            # update parameters
            self.parameters[i] = (new_probs[i], new_means[:, i].reshape(-1, 1), new_cov)

        return delta
    

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict the cluster for each point in the dataset.

        Parameters
        ----------
        X : np.ndarray
            Input data for clustering.
        
        Returns
        -------
        np.ndarray
            Predicted cluster indices for each point in the dataset.
        """
        assert self.parameters is not None, 'Model is not trained yet.'
        
        probabilities = self._calculate_probability(X.T)
        return np.argmax(probabilities, axis=0)
    

    def get_centers(self) -> dict[int, np.ndarray]:
        """Get the centers of the clusters."""
        centers: dict[int, np.ndarray] = {}

        for key in self.parameters:
            centers[key] = self.parameters[key][1]
        
        return centers
