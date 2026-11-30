import multiprocessing
multiprocessing.set_start_method('fork', force=True)
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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

# Using the elbow method to find the optimal number of clusters
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plotting the elbow method
plt.figure(figsize=(10, 7))
plt.plot(range(1, 11), wcss)
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.xticks(range(1, 11))
plt.grid()
plt.show()
plt.close()

# Fitting KMeans to the dataset
kmeans = KMeans(n_clusters=5, init='k-means++', max_iter=300, n_init=10, random_state=0)
y_kmeans = kmeans.fit_predict(X)

# Visualising the clusters
plt.figure(figsize=(10, 7))
plt.scatter(X[y_kmeans == 0, 0], X[y_kmeans == 0, 1], s=100, c='red', label='Cluster 1')
plt.scatter(X[y_kmeans == 1, 0], X[y_kmeans == 1, 1], s=100, c='blue', label='Cluster 2')
plt.scatter(X[y_kmeans == 2, 0], X[y_kmeans == 2, 1], s=100, c='green', label='Cluster 3')
plt.scatter(X[y_kmeans == 3, 0], X[y_kmeans == 3, 1], s=100, c='cyan', label='Cluster 4')
plt.scatter(X[y_kmeans == 4, 0], X[y_kmeans == 4, 1], s=100, c='magenta', label='Cluster 5')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='yellow', label='Centroids')
plt.title('Clusters of customers')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid()
plt.show()
plt.close()
# Displaying the cluster centers
print("Cluster Centers:\n", kmeans.cluster_centers_)
# Displaying the predicted clusters
print("Predicted Clusters:\n", y_kmeans)
# Displaying the predicted clusters with the original dataset
predicted_clusters = pd.DataFrame(data=y_kmeans, columns=['Cluster'])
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
# Displaying the predicted clusters with the original dataset as a pairplot
sns.pairplot(predicted_clusters, hue='Cluster', palette='Set1')
plt.title('Pairplot of Predicted Clusters with Original Dataset')
plt.show()
plt.close()
# Displaying the predicted clusters with the original dataset as a scatter plot
plt.figure(figsize=(10, 7))
plt.scatter(predicted_clusters['Annual Income (k$)'], predicted_clusters['Spending Score (1-100)'], c=predicted_clusters['Cluster'], cmap='Set1', s=100)
plt.title('Scatter Plot of Predicted Clusters with Original Dataset')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.colorbar(label='Cluster')
plt.grid()
plt.show()
plt.close()
# Displaying the predicted clusters with the original dataset as a 3D scatter plot
from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(predicted_clusters['Annual Income (k$)'], predicted_clusters['Spending Score (1-100)'], predicted_clusters['Cluster'], c=predicted_clusters['Cluster'], cmap='Set1', s=100)
ax.set_title('3D Scatter Plot of Predicted Clusters with Original Dataset')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
ax.set_zlabel('Cluster')
plt.show()
plt.close()
# Displaying the predicted clusters with the original dataset as a 3D scatter plot with cluster centers
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(predicted_clusters['Annual Income (k$)'], predicted_clusters['Spending Score (1-100)'], predicted_clusters['Cluster'], c=predicted_clusters['Cluster'], cmap='Set1', s=100)
ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='yellow', s=300, label='Centroids')
ax.set_title('3D Scatter Plot of Predicted Clusters with Original Dataset')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
ax.set_zlabel('Cluster')
plt.legend()
plt.show()
plt.close()
# Displaying the predicted clusters with the original dataset as a 3D scatter plot with cluster centers and customer IDs
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(predicted_clusters['Annual Income (k$)'], predicted_clusters['Spending Score (1-100)'], predicted_clusters['Cluster'], c=predicted_clusters['Cluster'], cmap='Set1', s=100)
for i in range(len(predicted_clusters)):
    ax.text(predicted_clusters['Annual Income (k$)'][i], predicted_clusters['Spending Score (1-100)'][i], predicted_clusters['Cluster'][i], predicted_clusters['CustomerID'][i], size=10, zorder=1)
ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='yellow', s=300, label='Centroids')
ax.set_title('3D Scatter Plot of Predicted Clusters with Original Dataset')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
ax.set_zlabel('Cluster')
plt.legend()
plt.show()
plt.close()

# 2D Scatter Plot with Customer IDs
plt.figure(figsize=(12, 8))
scatter = plt.scatter(
    predicted_clusters['Annual Income (k$)'],
    predicted_clusters['Spending Score (1-100)'],
    c=predicted_clusters['Cluster'],
    cmap='Set1',
    s=100,
    label='Clusters'
)

# Annotate each point with its Customer ID
for i in range(len(predicted_clusters)):
    plt.text(
        predicted_clusters['Annual Income (k$)'][i],
        predicted_clusters['Spending Score (1-100)'][i],
        str(predicted_clusters['CustomerID'][i]),
        fontsize=8,
        ha='right'
    )

# Add plot details
plt.title('Scatter Plot of Customers with Cluster and Customer IDs')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.colorbar(scatter, label='Cluster')
plt.grid()
plt.show()