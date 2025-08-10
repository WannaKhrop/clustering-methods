# 📊 Clustering Visualization Project

This project demonstrates clustering using **K-Means** and **Expectation-Maximization (EM)** algorithms, with visualization and animation of the clustering process.

---

## 🚀 Overview

We implement and visualize two popular clustering methods:

1. **K-Means Clustering**
   - Uses `k-means++` for better initial center selection.
   - Fast and simple, but assumes spherical clusters.

2. **Expectation-Maximization (EM) for Gaussian Mixture Models**
   - More flexible — can model elliptical clusters and different variances.
   - Requires more computation time to converge compared to K-Means.

---

## 🎥 Clustering Animations

### 1️⃣ K-Means Clustering Progress
<p align="center">
  <img src="media/k_means_clustering.gif" alt="K-Means Clustering Animation" width="600"/>
</p>

### 2️⃣ EM Clustering Progress
<p align="center">
  <img src="media/em_clustering.gif" alt="EM Clustering Animation" width="600"/>
</p>

---

## 📌 Notes
- **K-Means** is faster but less flexible in handling clusters with different shapes and variances.
- **EM (Gaussian Mixture Models)** is more flexible and can adapt to various cluster shapes, but it **requires more iterations and computation time to converge**.
