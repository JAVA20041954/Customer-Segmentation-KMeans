
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("clustered_customers.csv")

@st.cache_resource
def load_models():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

df = load_data()
kmeans, scaler = load_models()

st.title("👥 Customer Segmentation Dashboard")
st.write("Analyze customer behaviour using K-Means Clustering.")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Customer Analysis", "Predict Customer Cluster"]
)

if page == "Dashboard":

    st.header("Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", len(df))
    col2.metric("Total Clusters", df["Cluster"].nunique())
    col3.metric("Average Age", round(df["Age"].mean(), 1))

    st.subheader("Customer Dataset")
    st.dataframe(df, use_container_width=True)

    st.subheader("Cluster Distribution")

    fig, ax = plt.subplots()
    sns.countplot(
        data=df,
        x="Cluster",
        hue="Cluster",
        palette="viridis",
        legend=False,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Elbow Method")
    st.image("elbow_method.png")

elif page == "Customer Analysis":

    st.header("Customer Segmentation Analysis")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="viridis",
        s=100,
        ax=ax
    )

    ax.set_title("Customer Segments")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Cluster Statistics")

    stats = df.groupby("Cluster")[
        ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    ].mean().round(2)

    st.dataframe(stats, use_container_width=True)

elif page == "Predict Customer Cluster":

    st.header("Predict Customer Segment")

    age = st.number_input(
        "Customer Age",
        min_value=18,
        max_value=100,
        value=30
    )

    income = st.number_input(
        "Annual Income (k$)",
        min_value=1,
        max_value=200,
        value=50
    )

    score = st.slider(
        "Spending Score",
        min_value=1,
        max_value=100,
        value=50
    )

    if st.button("Predict Cluster"):

        customer = np.array([[income, score]])
        customer_scaled = scaler.transform(customer)

        cluster = kmeans.predict(customer_scaled)[0]

        st.success(f"Customer belongs to Cluster {cluster}")

        st.write("Customer Details")

        st.write({
            "Age": age,
            "Annual Income": income,
            "Spending Score": score
        })
