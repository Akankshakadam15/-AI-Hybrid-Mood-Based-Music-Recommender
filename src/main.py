# app.py
import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import urllib.parse
from datetime import datetime
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from deepface import DeepFace
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Mood Music Recommender 🎵", layout="wide")

analyzer = SentimentIntensityAnalyzer()
HISTORY_FILE = "mood_history.csv"

# ================================
# CREATE HISTORY FILE
# ================================
if not os.path.exists(HISTORY_FILE):
    pd.DataFrame(columns=["timestamp", "mood", "score"]).to_csv(HISTORY_FILE, index=False)

# ================================
# LOAD DATA
# ================================
@st.cache_resource
def load_data():
    df = pd.read_csv("spotify_millsongdata.csv")
    if len(df) > 5000:
        df = df.sample(5000, random_state=42).reset_index(drop=True)
    return df

df = load_data()

def preprocess(text):
    text = re.sub(r"[^a-zA-Z\s]", "", str(text))
    return text.lower()

df["cleaned"] = df["text"].apply(preprocess)
df["sentiment"] = df["cleaned"].apply(lambda x: TextBlob(x).sentiment.polarity)

def classify(score):
    if score > 0.4:
        return "Happy"
    elif score > 0.1:
        return "Positive"
    elif score > -0.2:
        return "Neutral"
    elif score > -0.5:
        return "Sad"
    else:
        return "Deep Sad"

df["emotion"] = df["sentiment"].apply(classify)

# ================================
# MOOD DETECTION
# ================================
def text_mood(text):
    return analyzer.polarity_scores(text)["compound"]

def face_mood(image):
    try:
        img = np.array(image.convert("RGB"))
        result = DeepFace.analyze(img, actions=["emotion"], enforce_detection=False)
        emotion = result[0]["dominant_emotion"] if isinstance(result, list) else result["dominant_emotion"]

        mapping = {
            "happy": 0.8,
            "neutral": 0.0,
            "sad": -0.5,
            "angry": -0.6,
            "fear": -0.7,
            "surprise": 0.2
        }
        return mapping.get(emotion, 0.0)
    except:
        return 0.0

# ================================
# SAVE MOOD HISTORY
# ================================
def save_history(mood, score):
    history = pd.read_csv(HISTORY_FILE)
    new_entry = pd.DataFrame([{
        "timestamp": datetime.now(),
        "mood": mood,
        "score": score
    }])
    history = pd.concat([history, new_entry], ignore_index=True)
    history.to_csv(HISTORY_FILE, index=False)

# ================================
# RECOMMEND FUNCTION
# ================================
def recommend(hybrid_score):
    user_emotion = classify(hybrid_score)
    songs = df[df["emotion"] == user_emotion].copy()

    songs["difference"] = abs(songs["sentiment"] - hybrid_score)
    songs = songs.sort_values("difference").head(5)

    return songs, user_emotion

# ================================
# UI TABS
# ================================
tab1, tab2 = st.tabs(["🎵 Music Recommender", "📊 Mood Analytics"])

# ================================
# TAB 1 - RECOMMENDER
# ================================
with tab1:

    st.title("🎵 Hybrid AI Mood Music Recommender")

    user_text = st.text_area("📝 Tell us how you feel")

    uploaded_image = st.file_uploader("📸 Upload your image (optional)", type=["jpg", "png", "jpeg"])

    if st.button("🎧 Get Recommendations"):

        text_score = text_mood(user_text)

        face_score = 0
        if uploaded_image:
            image = Image.open(uploaded_image)
            st.image(image, width=200)
            face_score = face_mood(image)

        hybrid_score = (0.7 * text_score) + (0.3 * face_score)

        songs, mood = recommend(hybrid_score)

        save_history(mood, hybrid_score)

        st.success(f"Detected Mood: {mood}")
        st.write(f"Hybrid Mood Score: {round(hybrid_score,2)}")

        for i, row in songs.iterrows():

            st.markdown(f"### 🎵 {row['song']}")
            st.write(f"👤 Artist: {row['artist']}")

            similarity = 1 - abs(row["sentiment"] - hybrid_score)
            st.info(f"Why recommended? Sentiment similarity: {round(similarity,2)}")

            query = urllib.parse.quote(f"{row['song']} {row['artist']}")
            spotify_url = f"https://open.spotify.com/search/{query}"

            st.markdown(
                f"""
                <a href="{spotify_url}" target="_blank">
                    <button style="
                        background-color:#1DB954;
                        color:white;
                        padding:8px 18px;
                        border:none;
                        border-radius:20px;
                        font-weight:bold;">
                        ▶ Play on Spotify
                    </button>
                </a>
                """,
                unsafe_allow_html=True
            )

            st.markdown("---")

# ================================
# TAB 2 - MOOD ANALYTICS
# ================================
with tab2:

    st.title("📊 Your Mood Analytics Dashboard")

    history = pd.read_csv(HISTORY_FILE)

    if history.empty:
        st.warning("No mood data available yet.")
    else:
        st.subheader("📈 Mood Trend Over Time")

        history["timestamp"] = pd.to_datetime(history["timestamp"])
        history = history.sort_values("timestamp")

        fig1, ax1 = plt.subplots()
        ax1.plot(history["timestamp"], history["score"])
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Mood Score")
        st.pyplot(fig1)

        st.subheader("📊 Mood Distribution")

        mood_counts = history["mood"].value_counts()

        fig2, ax2 = plt.subplots()
        ax2.bar(mood_counts.index, mood_counts.values)
        ax2.set_ylabel("Count")
        st.pyplot(fig2)

        st.subheader("📋 Mood History Table")
        st.dataframe(history)