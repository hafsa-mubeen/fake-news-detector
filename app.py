import streamlit as st
import pickle
import plotly.graph_objects as go
from fact_checker import verify_article
import plotly.express as px
import pandas as pd

# ----------------------------
# Load ML model
# ----------------------------

with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# ----------------------------
# Page setup
# ----------------------------

st.set_page_config(
    page_title="AI News Fact Checker",
    page_icon="📰",
    layout="wide"
)

# ----------------------------
# Header
# ----------------------------

st.title("📰 AI News Fact Checker")

st.caption(
    "Machine Learning + Live News Verification"
)

st.write(
    """
Paste a news headline or article.

The model predicts whether the text resembles
real or fake news and searches recent news
sources for supporting evidence.
"""
)

# ----------------------------
# Input
# ----------------------------

article = st.text_area(
    "News Article",
    height=250,
    placeholder="Paste article here..."
)

# ----------------------------
# Analyze
# ----------------------------

if st.button("Analyze"):

    if article.strip() == "":

        st.warning("Please enter article text.")

    else:

        # Prediction

        vec = vectorizer.transform([article])

        prediction = model.predict(vec)[0]

        probabilities = model.predict_proba(vec)[0]

        fake_prob = probabilities[0] * 100
        real_prob = probabilities[1] * 100

        confidence = max(probabilities) * 100

        # Result

        if prediction == 1:
            st.success("✅ REAL NEWS")
        else:
            st.error("❌ FAKE NEWS")

        # Metrics

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Confidence", f"{confidence:.2f}%")

        with col2:
            st.metric("Real Probability", f"{real_prob:.2f}%")

        with col3:
            st.metric("Fake Probability", f"{fake_prob:.2f}%")

        # Gauge

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=confidence,
                title={"text": "Confidence Score"},
                gauge={
                    "axis": {"range": [0, 100]}
                }
            )
        )
        pie_df = pd.DataFrame({
          "Class": ["Fake", "Real"],
         "Probability": [fake_prob, real_prob]
        })        
        pie = px.pie(
        pie_df,
        names="Class",
        values="Probability",
        title="Prediction Breakdown"
)
        st.plotly_chart(
            pie,
            use_container_width=True
        )

        # Evidence
        st.subheader("🧠 AI Summary")

        if prediction == 1:
         summary = (
          f"The article was classified as REAL NEWS "
           f"with {confidence:.2f}% confidence."
         )
        else:
          summary = (
            f"The article was classified as FAKE NEWS "
           f"with {confidence:.2f}% confidence."
         )

    st.info(summary)

    st.subheader("🔍 Related News Coverage")

    sources = verify_article(article)

    if len(sources) == 0:

            st.warning(
                "No related news articles found."
            )

    else:

            for item in sources:

                with st.container():

                    st.info(
                        f"📰 {item['title']}\n\n"
                        f"Source: {item['source']}"
                    )

                    st.link_button(
                        "Open Article",
                        item["url"]
                    )

                    st.divider()