import numpy as np
from typing import Literal

class ClusterBuilder:
    """
    General class for a clustering method.

    Attributes
    ----------
    n_clusters: int
        Number of clusters to be formed.
    """
    
    n_clusters: int
    center_identification: Literal["k-means++", "random", "sharding"] = "k-means++"

    def __init__(
            self, 
            n_clusters: int,
            center_identification: Literal["k-means++", "random", "sharding"] = "k-means++"
        ):
        """Create a ClusterBuilder instance."""
        self.n_clusters = n_clusters
        self.center_identification = center_identification
        
    def _identify_centers(self, X: np.ndarray) -> np.ndarray:
        """Identify initial cluster centers based on the specified method."""
        assert self.center_identification in ['k-means++', 'random', 'sharding'], 'Unknown center-identification method'
        
        match self.center_identification:
            case "random":
                # peek random centroids
                indexes = np.random.choice(X.shape[0], size=self.n_clusters, replace=False)
                centers = X[indexes].T
            
            case "k-means++":
                # radnomly select one center and then choose others based on distance
                centers = X[np.random.choice(X.shape[0])].reshape(1, X.shape[1], 1)
                
                # iteratively add centers until we have enough
                while centers.shape[0] < self.n_clusters:
                    
                    distances = np.repeat(X.T.reshape(1, X.shape[1], X.shape[0]), centers.shape[0], axis=0) - centers
                    distances = np.sum(distances ** 2, axis=1)
                    distances = np.min(distances, axis=0)

                    probs = distances / np.sum(distances)
                    next_center = X[np.random.choice(X.shape[0], p=probs)].reshape(1, X.shape[1], 1)
                    
                    centers = np.append(arr=centers, values=next_center, axis=0)
                
                centers = centers.squeeze().T
                
            case "sharding":
                # naive sharding by sum of features
                indexes = np.argsort(np.sum(X, axis=1))
                sharding_data = np.array_split(X[indexes], self.n_clusters, axis=0)
                centers = np.array([np.mean(group, axis=0) for group in sharding_data]).T
                
        return centers