import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


df = pd.read_csv("Mall_Customers.csv")  

print("\nFirst five rows:\n")
print(df.head())
print("\nInformation:\n")
print(df.info())

df.rename(columns={'Annual Income (k$)': 'Income', 'Spending Score (1-100)': 'Score', 'Genre':'gender'}, inplace=True)
print("\nAfter changing columns name:\n",df)

print("\nData type of each column:\n", df.dtypes)

print("\nSum of Missing values:\n")
print(df.isnull().sum())

a = df.groupby("gender")["Income"].sum()
print("\nThe Sum of Annnul Income of each gender:\n",a)

b = df.groupby('Age')['Income'].count()
print("\nThe no of people at each age:\n",b)

c= df.groupby("Age")["Income"].min()
print("\nThe Minimum annual income at each age:\n",c)

d = df.groupby("Age")["Score"].max()
print("\nThe Maximum spending score at each age:\n",d)

e = df.groupby("Age")["Score"].mean()
print("\nAverage spending at each age:\n",e)

id = df["CustomerID"]
x1 = df["Age"]
y1 = df["Income"]
x2 = df["gender"]

plt.plot(id,y1)
plt.title("Compariosin of Income of each Customer")
plt.xlabel("Custm_Id")
plt.ylabel("Income")
plt.show()

plt.bar(x1,y1)
plt.title("Bar representation")
plt.xlabel("Age")
plt.ylabel("Income")
plt.show()

plt.pie(x1)
plt.title("Pie Representation")
plt.show()

sns.countplot(df)
plt.title("Count Plot")
plt.show()

sns.violinplot(data = df,x ="Age",y ="Score")
plt.title("Violin Plot")
plt.xlabel("Age")
plt.ylabel("Spen_Score")
plt.show()

sns.boxplot(data = df, x="Age",y="Income")
plt.title("Box Plot")
plt.xlabel("Age")
plt.ylabel("Income")
plt.show()

# Select relevant features
X = df[['Age', 'Income', 'Score']]

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method to find optimal k
wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, init='k-means++', random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of clusters")
plt.ylabel("WCSS")
plt.show()
"""
# Apply KMeans with optimal number of clusters (e.g., 5)
k = 5
kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Visualize Clusters with PCA (2D)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df['PCA1'] = X_pca[:, 0]
df['PCA2'] = X_pca[:, 1]

plt.figure(figsize=(8, 6))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', palette='tab10', data=df, s=60)
plt.title('Customer Clusters (PCA 2D)')
plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.legend(title='Cluster')
plt.show()
"""
# Apply KMeans with 2 clusters
k = 2
kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Bar charts comparing the two clusters: counts, average Income and average Score
cluster_counts = df['Cluster'].value_counts().sort_index()
cluster_income = df.groupby('Cluster')['Income'].mean()
cluster_score = df.groupby('Cluster')['Score'].mean()

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

sns.barplot(x=cluster_counts.index, y=cluster_counts.values, ax=axes[0], palette='tab10')
axes[0].set_title('Customers per Cluster')
axes[0].set_xlabel('Cluster')
axes[0].set_ylabel('Count')

sns.barplot(x=cluster_income.index, y=cluster_income.values, ax=axes[1], palette='tab10')
axes[1].set_title('Average Income per Cluster')
axes[1].set_xlabel('Cluster')
axes[1].set_ylabel('Income (k$)')

sns.barplot(x=cluster_score.index, y=cluster_score.values, ax=axes[2], palette='tab10')
axes[2].set_title('Average Score per Cluster')
axes[2].set_xlabel('Cluster')
axes[2].set_ylabel('Score')

plt.tight_layout()
plt.show()