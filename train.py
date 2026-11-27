
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/Mall_Customers.csv")

features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.savefig("models/elbow_method.png")
plt.close()

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

df.to_csv("data/clustered_customers.csv", index=False)

print("Model trained successfully!")
print("Number of clusters:", df["Cluster"].nunique())
print(df["Cluster"].value_counts().sort_index())
