import streamlit as st

st.title("📊 Model Analytics")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Accuracy", "97.52%")

with col2:
    st.metric("Dataset", "44,898")

with col3:
    st.metric("Algorithm", "Logistic Regression")

st.divider()

st.subheader("Training Data")

st.write("""
Fake Articles: 23,481

Real Articles: 21,417
""")

st.subheader("Pipeline")

st.code("""
News Article
    ↓
Text Cleaning
    ↓
TF-IDF Vectorization
    ↓
Logistic Regression
    ↓
Prediction
    ↓
NewsAPI Verification
""")