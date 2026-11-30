import multiprocessing
multiprocessing.set_start_method('fork', force=True)
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.cluster.hierarchy as sch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.metrics import silhouette_samples
from sklearn.metrics import pairwise_distances
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.metrics import pairwise_distances_argmin


from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import seaborn as sns
# Setting the style for seaborn
sns.set_theme(style="whitegrid") 
import os

# Print the current working directory
print("Current Working Directory:", os.getcwd())

# Ensure the working directory is correct (optional)
# os.chdir('/Users/riyad/2025/Python_ML/Clustering/K_Means_Clustering')  # Uncomment if needed

# Importing the dataset
dataset = pd.read_csv('Mall_Customers.csv')  # Ensure this file exists in the current working directory
X = dataset.iloc[:, [3, 4]].values

# Using the dendrogram to find the optimal number of clusters
plt.figure(figsize=(10, 7))
dendrogram = sch.dendrogram(sch.linkage(X, method='ward'))
plt.title('Dendrogram')
plt.xlabel('Customers')
plt.ylabel('Euclidean distances')
plt.show()
plt.close()
# Fitting Hierarchical Clustering to the dataset
hc = AgglomerativeClustering(n_clusters=5, metric='euclidean', linkage='ward')
y_hc = hc.fit_predict(X)
# Visualising the clusters
# Displaying the silhouette plot with cluster centers
plt.figure(figsize=(10, 7))
plt.scatter(X[y_hc == 0, 0], X[y_hc == 0, 1], s=100, c='red', label='Cluster 1')
plt.scatter(X[y_hc == 1, 0], X[y_hc == 1, 1], s=100, c='blue', label='Cluster 2')
plt.scatter(X[y_hc == 2, 0], X[y_hc == 2, 1], s=100, c='green', label='Cluster 3')
plt.scatter(X[y_hc == 3, 0], X[y_hc == 3, 1], s=100, c='cyan', label='Cluster 4')
plt.scatter(X[y_hc == 4, 0], X[y_hc == 4, 1], s=100, c='magenta', label='Cluster 5')
plt.title('Clusters of customers')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid()
plt.show()
plt.close()
# Visualising the clusters with centroids
plt.figure(figsize=(10, 7))
plt.scatter(X[y_hc == 0, 0], X[y_hc == 0, 1], s=100, c='red', label='Cluster 1')
plt.scatter(X[y_hc == 1, 0], X[y_hc == 1, 1], s=100, c='blue', label='Cluster 2')
plt.scatter(X[y_hc == 2, 0], X[y_hc == 2, 1], s=100, c='green', label='Cluster 3')
plt.scatter(X[y_hc == 3, 0], X[y_hc == 3, 1], s=100, c='cyan', label='Cluster 4')
plt.scatter(X[y_hc == 4, 0], X[y_hc == 4, 1], s=100, c='magenta', label='Cluster 5')
# Calculate the centroids
centroids = np.array([X[y_hc == i].mean(axis=0) for i in range(5)])
# Plot the centroids
plt.scatter(centroids[:, 0], centroids[:, 1], s=300, c='yellow', label='Centroids')
plt.title('Clusters of customers with Centroids')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid()
plt.show()
plt.close()
# Displaying the cluster centers
print("Cluster Centers:\n", centroids)
# Displaying the silhouette score
silhouette_avg = silhouette_score(X, y_hc)
print(f'Silhouette Score: {silhouette_avg:.2f}')
# Displaying the silhouette samples
sample_silhouette_values = silhouette_samples(X, y_hc)
print("Silhouette Samples:\n", sample_silhouette_values)
# Displaying the silhouette plot
plt.figure(figsize=(10, 7))
y_lower = 10    # Initialize the y_lower variable
for i in range(5):
    # Aggregate the silhouette scores for samples belonging to cluster i
    ith_cluster_silhouette_values = sample_silhouette_values[y_hc == i]
    ith_cluster_silhouette_values.sort()
    
    # Calculate the size of the cluster
    size_cluster_i = ith_cluster_silhouette_values.shape[0]
    
    # Compute the y_upper value for the current cluster
    y_upper = y_lower + size_cluster_i
    
    # Fill the silhouette plot with the silhouette scores for cluster i
    plt.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_values, alpha=0.7)
    
    # Label the silhouette plot with the cluster number
    plt.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i + 1))
    
    # Update the y_lower variable for the next cluster
    y_lower = y_upper + 10  # Add some space between clusters
plt.title('Silhouette Plot for Hierarchical Clustering')
plt.xlabel('Silhouette Coefficient Values')
plt.ylabel('Cluster Label')
plt.axvline(x=silhouette_avg, color='red', linestyle='--')  # Add a vertical line for the average silhouette score
plt.show()
plt.close()
# Displaying the silhouette plot with cluster centers
plt.figure(figsize=(10, 7))
plt.scatter(X[:, 0], X[:, 1], c=y_hc, s=100, cmap='viridis', label='Data Points')
plt.scatter(centroids[:, 0], centroids[:, 1], s=300, c='yellow', label='Centroids')
plt.title('Clusters of customers with Centroids')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid()
plt.show()
plt.close()
# Displaying the predicted clusters with the original dataset
predicted_clusters = pd.DataFrame(data=y_hc, columns=['Cluster'])
predicted_clusters['Annual Income (k$)'] = dataset.iloc[:, 3].values
predicted_clusters['Spending Score (1-100)'] = dataset.iloc[:, 4].values
predicted_clusters['CustomerID'] = dataset.iloc[:, 0].values
predicted_clusters = predicted_clusters[['CustomerID', 'Annual Income (k$)', 'Spending Score (1-100)', 'Cluster']]
print("Predicted Clusters with Original Dataset:\n", predicted_clusters)
# Displaying the predicted clusters with the original dataset as a heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(predicted_clusters.corr(), annot=True, cmap='coolwarm', cbar=True)
plt.title('Correlation Heatmap of Predicted Clusters with Original Dataset')
plt.xlabel('Features')
plt.ylabel('Features')
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.show()
plt.close()