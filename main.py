import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from tqdm import tqdm

# -----------------------
# Step 1: Load all images
# -----------------------
folder_path = r"J:\Machine Learning Projects\Image Clustering\dataset"  # 🧩 update this path
img_size = (224, 224)  # required for VGG16

# Load pre-trained VGG16 model (without top classification layers)
model = VGG16(weights='imagenet', include_top=False, pooling='avg')

# Extract features
features = []
filenames = []

print("Extracting image features...")
for file in tqdm(os.listdir(folder_path)):
    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(folder_path, file)
        img = image.load_img(img_path, target_size=img_size)
        img_data = image.img_to_array(img)
        img_data = np.expand_dims(img_data, axis=0)
        img_data = preprocess_input(img_data)
        
        # Get CNN features
        feature = model.predict(img_data, verbose=0)
        features.append(feature.flatten())
        filenames.append(file)

features = np.array(features)

print(f"\nExtracted {features.shape[0]} feature vectors of size {features.shape[1]}")

# -------------------------------------
# Step 2: Dimensionality reduction (PCA)
# -------------------------------------
if len(features) > 10:
    pca = PCA(n_components=min(10, len(features)), random_state=42)
    reduced_features = pca.fit_transform(features)
else:
    print("Few images detected — skipping PCA.")
    reduced_features = features


# -------------------------
# Step 3: K-Means Clustering
# -------------------------
num_clusters = 3  # You can adjust or determine via Elbow/Silhouette
kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=42)
kmeans.fit(reduced_features)
labels = kmeans.labels_

# -------------------------
# Step 4: Visualize clusters
# -------------------------
for cluster in range(num_clusters):
    cluster_images = np.array(filenames)[labels == cluster]
    print(f"\nCluster {cluster}: ({len(cluster_images)} images)")
    print(cluster_images[:10])  # Show first 10 image names

# Optional: visualize sample images from each cluster
import random
import matplotlib.image as mpimg

for cluster in range(num_clusters):
    cluster_images = np.array(filenames)[labels == cluster]
    sample_images = random.sample(list(cluster_images), min(5, len(cluster_images)))

    plt.figure(figsize=(12, 3))
    plt.suptitle(f"Cluster {cluster}", fontsize=14)
    for i, img_name in enumerate(sample_images):
        img = mpimg.imread(os.path.join(folder_path, img_name))
        plt.subplot(1, 5, i + 1)
        plt.imshow(img)
        plt.axis("off")
        plt.title(img_name[:10])
    plt.show()








from sklearn.metrics import silhouette_score

# -------------------------------
# Determine optimal number of clusters
# -------------------------------

wcss = []                # For Elbow method
silhouette_scores = []   # For Silhouette method
K = range(2, min(10, len(features)))  # reasonable range given small dataset

for k in K:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeans.fit(reduced_features)
    wcss.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(reduced_features, kmeans.labels_))

# Plot Elbow method
plt.figure(figsize=(8, 4))
plt.plot(K, wcss, marker='o')
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS")
plt.show()

# Plot Silhouette method
plt.figure(figsize=(8, 4))
plt.plot(K, silhouette_scores, marker='o')
plt.title("Silhouette Method for Optimal k")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette Score")
plt.show()








