import streamlit as st
import joblib
import os

# Get the directory of the current script
current_dir = os.path.dirname(os.path.abspath(__file__))

# Load model and vectorizer with absolute paths
model_path = os.path.join(current_dir, "logistic_model.pkl")
vectorizer_path = os.path.join(current_dir, "tfidf_vectorizer.pkl")

try:
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
except FileNotFoundError as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# UI Header
st.title("📰 Fake News Classifier")
st.subheader("Check whether a news article is Fake or Real")

# User Input
user_input = st.text_area("Paste your news article text here")

if st.button("Classify"):
    if user_input.strip() == "":
        st.warning("Please enter some text to classify.")
    else:
        # Vectorize input
        transformed_input = vectorizer.transform([user_input])
        prediction = model.predict(transformed_input)[0]
        confidence = model.predict_proba(transformed_input)[0]
        
        # Display result
        if prediction == 1:
            st.success("✅ This news article is **REAL**")
            st.info(f"Confidence: {max(confidence)*100:.2f}%")
        else:
            st.error("🚫 This news article is **FAKE**")
            st.info(f"Confidence: {max(confidence)*100:.2f}%")
