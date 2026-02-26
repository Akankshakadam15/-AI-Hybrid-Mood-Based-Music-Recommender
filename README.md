# 🎵 AI Hybrid Mood-Based Music Recommender

An intelligent music recommendation system built using **Natural Language Processing (NLP)** and **Facial Emotion Recognition**.  
This application analyzes a user's mood from text input and facial expression, generates a hybrid emotion score, and recommends songs accordingly.

Built with Streamlit and Machine Learning technologies.

---

## 📌 Project Overview

This system combines:

- 📝 Text Sentiment Analysis (VADER + TextBlob)
- 📸 Facial Emotion Detection (DeepFace)
- 🤖 Hybrid Mood Scoring Model
- 🎵 Sentiment-Based Song Recommendation
- 📊 Mood Analytics Dashboard

The goal is to provide emotionally aligned music recommendations using AI.

---

## 🚀 Key Features

- Hybrid mood detection (Text + Face)
- Real-time sentiment scoring
- Emotion classification (Happy, Positive, Neutral, Sad, Deep Sad)
- Spotify search-based play button (No API required)
- Mood history tracking
- Trend visualization over time
- Mood distribution analysis
- Interactive Streamlit dashboard

---

## 🧠 How It Works

### 1️⃣ Text Sentiment Analysis
User text input is processed using:
- VADER Sentiment Analyzer
- TextBlob polarity scoring

### 2️⃣ Facial Emotion Recognition (Optional)
Uploaded image is analyzed using DeepFace to detect dominant emotion.

### 3️⃣ Hybrid Mood Score Calculation

Hybrid Score = (0.7 × Text Score) + (0.3 × Face Score)

### 4️⃣ Emotion Classification
The hybrid score is mapped to:
- Happy
- Positive
- Neutral
- Sad
- Deep Sad

### 5️⃣ Song Recommendation
Songs are filtered from the dataset based on emotional similarity and ranked by sentiment closeness.

---

## 📊 Analytics Dashboard

The system stores mood history locally and provides:

- 📈 Mood Trend Over Time
- 📊 Mood Distribution Chart
- 📋 Mood History Table

---

## 🛠 Tech Stack

| Category | Technologies |
|----------|--------------|
| Frontend | Streamlit |
| NLP | TextBlob, VADER |
| Computer Vision | DeepFace |
| ML Backend | TensorFlow, Keras |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Image Handling | OpenCV, Pillow |

---

## 📂 Project Structure


