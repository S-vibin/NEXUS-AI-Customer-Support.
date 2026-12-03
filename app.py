import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="NEXUS AI | Support Ticket Classifier", page_icon="🎫", layout="centered")
st.title("🎫 NEXUS AI")
st.subheader("Customer Support Ticket Classifier")
st.caption("A lightweight machine-learning prototype using TF-IDF and Logistic Regression.")

@st.cache_resource
def load_model():
    data = pd.read_csv(Path(__file__).parent / "sample_tickets.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["category"], test_size=0.25, random_state=42, stratify=data["category"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return model, accuracy, classification_report(y_test, predictions, output_dict=True, zero_division=0)

model, accuracy, report = load_model()
st.metric("Held-out test accuracy", f"{accuracy:.0%}")
st.caption("Evaluation uses a small illustrative sample dataset; this score is not evidence of production performance.")

ticket = st.text_area("Enter a customer support message", placeholder="Example: My order is delayed and I need an update.", height=120)
if st.button("Classify ticket", type="primary", use_container_width=True):
    if not ticket.strip():
        st.warning("Please enter a message first.")
    else:
        probabilities = model.predict_proba([ticket])[0]
        classes = model.classes_
        best = probabilities.argmax()
        st.success(f"Predicted category: **{classes[best].replace('_', ' ').title()}**")
        st.write(f"Model confidence: **{probabilities[best]:.1%}**")
        st.caption("Confidence is the model's estimated class probability, not a guarantee.")
        st.write("Category probabilities")
        st.bar_chart(pd.DataFrame({"Probability": probabilities}, index=classes))

with st.expander("Model details and limitations"):
    st.write("Pipeline: TF-IDF word and bigram features → Logistic Regression.")
    st.write("Categories: delivery, refund, billing, technical_support.")
    st.write("The included dataset is a small, hand-written demonstration dataset. Replace it with a larger, properly licensed real-world dataset and evaluate on an independent test set before real deployment.")
    st.write("This prototype does not process refunds, access customer accounts, or use a generative AI model.")
