import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Mall Customer Segmentation",
    layout="wide"
)

st.title(
    "K-Means Clustering - Mall Customers"
)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/Mall_Customers.csv"
    )

    return df


df = load_data()

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head()
)

# =====================================================
# PREPROCESSING
# =====================================================

le = LabelEncoder()

df["Gender"] = le.fit_transform(
    df["Gender"]
)

X = df[[
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]

# =====================================================
# ELBOW METHOD
# =====================================================

st.subheader(
    "Elbow Method"
)

wcss = []

for i in range(1,11):

    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    model.fit(X)

    wcss.append(
        model.inertia_
    )

fig, ax = plt.subplots()

ax.plot(
    range(1,11),
    wcss,
    marker="o"
)

ax.set_xlabel(
    "Clusters"
)

ax.set_ylabel(
    "WCSS"
)

ax.set_title(
    "Elbow Method"
)

st.pyplot(fig)

# =====================================================
# CLUSTER SETTINGS
# =====================================================

clusters = st.sidebar.slider(
    "Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

# =====================================================
# TRAIN MODEL
# =====================================================

kmeans = KMeans(
    n_clusters=clusters,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X)

df["Cluster"] = labels

# =====================================================
# SILHOUETTE SCORE
# =====================================================

score = silhouette_score(
    X,
    labels
)

st.subheader(
    "Silhouette Score"
)

st.write(
    round(score,4)
)

# =====================================================
# CLUSTERED DATA
# =====================================================

st.subheader(
    "Clustered Dataset"
)

st.dataframe(df)

# =====================================================
# VISUALIZATION
# =====================================================

st.subheader(
    "Cluster Visualization"
)

fig2, ax2 = plt.subplots(
    figsize=(8,6)
)

scatter = ax2.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=labels
)

ax2.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=300,
    marker="X"
)

ax2.set_xlabel(
    "Annual Income"
)

ax2.set_ylabel(
    "Spending Score"
)

ax2.set_title(
    "Customer Segmentation"
)

st.pyplot(fig2)

# =====================================================
# CLUSTER COUNTS
# =====================================================

st.subheader(
    "Customers per Cluster"
)

st.bar_chart(
    df["Cluster"].value_counts()
)