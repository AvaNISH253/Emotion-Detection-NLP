import streamlit as st
import pickle
import re
import nltk
import nltk
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load files
model = pickle.load(open("emotion_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))
encoder = pickle.load(open("label_encoder.pkl", "rb"))

# Preprocessing
ps = PorterStemmer()

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stopwords.words('english')
    ]

    return " ".join(words)

# UI
st.title("Emotion Detection System")

user_text = st.text_area("Enter your text")

if st.button("Predict Emotion"):

    cleaned = clean_text(user_text)

    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)

    emotion = encoder.inverse_transform(prediction)

    st.success(f"Predicted Emotion: {emotion[0]}")
