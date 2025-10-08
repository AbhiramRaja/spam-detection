import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import NotFittedError


@st.cache_resource
def load_model_and_vectorizer(csv_path: str = "spam.csv"):
    """Load data from csv, fit a TF-IDF vectorizer and a LogisticRegression model.
    Returns a sklearn Pipeline (vectorizer -> model).
    This is intentionally simple so the app can run without separate model artifacts.
    """
    df = pd.read_csv(csv_path, encoding="latin-1")[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})

    X = df['message']
    y = df['label']

    # small train just to have a fitted model; we keep full data for simplicity
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    model = LogisticRegression(max_iter=1000)

    pipeline = make_pipeline(vectorizer, model)
    pipeline.fit(X_train, y_train)

    return pipeline


def predict_message(pipeline, message: str):
    if not message or not message.strip():
        return None
    try:
        proba = pipeline.predict_proba([message])[0]
        spam_prob = float(proba[1])
        label = 'spam' if spam_prob >= 0.5 else 'ham'
        return {'label': label, 'spam_probability': spam_prob}
    except NotFittedError:
        return None


def main():
    st.set_page_config(page_title="Spam Detector", page_icon="📨")
    st.title("Spam detector (simple)")

    st.markdown(
        """
        Enter a message below and the app will return a spam/ham prediction using a small TF-IDF + Logistic Regression model trained on the included `spam.csv` dataset.
        The model is trained on app startup and cached for faster subsequent use.
        """
    )

    pipeline = None
    with st.spinner("Loading model and data (this may take a few seconds)..."):
        try:
            pipeline = load_model_and_vectorizer()
        except Exception as e:
            st.error(f"Failed to load/train model: {e}")
            st.stop()

    message = st.text_area("Message to classify", height=150, placeholder="Type the message here...")

    if st.button("Predict"):
        if not message or not message.strip():
            st.warning("Please enter a non-empty message.")
        else:
            result = predict_message(pipeline, message)
            if result is None:
                st.error("Prediction failed or model not ready.")
            else:
                spam_prob = result['spam_probability']
                label = result['label']

                if label == 'spam':
                    st.error(f"Prediction: SPAM (p = {spam_prob:.3f})")
                else:
                    st.success(f"Prediction: HAM (not spam) (p = {spam_prob:.3f})")

                st.subheader("Details")
                st.write({
                    'predicted_label': label,
                    'spam_probability': round(spam_prob, 6),
                })

    st.markdown("---")
    st.markdown("Example messages to try:")
    st.write(
        [
            "Free entry in 2 a wkly comp to win FA Cup final tkts. Text WIN to 80088",
            "Hey, are you coming to the meeting tomorrow?",
            "Congratulations! You've won a $1000 gift card. Click here to claim.",
        ]
    )


if __name__ == '__main__':
    main()
