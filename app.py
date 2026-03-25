import streamlit as st
from deepface import DeepFace
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px

# Page Config
st.set_page_config(page_title="AI Emotion Detector", layout="wide")
st.title("🧠 Real-time Facial Emotion Analysis")

# Sidebar
st.sidebar.header("Settings")
mode = st.sidebar.selectbox("Choose Input", ["Webcam Snapshot", "Upload Image"])

# Function to analyze emotion
def analyze_emotion(img):
    try:
        # DeepFace analysis
        results = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)
        return results[0]
    except Exception as e:
        return None

# Logic
img_file = None
if mode == "Webcam Snapshot":
    img_file = st.camera_input("Take a photo")
else:
    img_file = st.file_uploader("Upload an image", type=['jpg', 'png', 'jpeg'])

if img_file:
    # Convert file to image
    image = Image.open(img_file)
    img_array = np.array(image)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Processed Image", use_container_width=True)
    
    with col2:
        with st.spinner("AI is thinking..."):
            result = analyze_emotion(img_array)
            
            if result:
                emotion = result['dominant_emotion']
                st.success(f"Dominant Emotion: **{emotion.upper()}**")
                
                # Create a bar chart of all emotions
                probs = result['emotion']
                df = pd.DataFrame(list(probs.items()), columns=['Emotion', 'Confidence'])
                fig = px.bar(df, x='Emotion', y='Confidence', color='Confidence', title="Emotion Breakdown")
                st.plotly_chart(fig)
            else:
                st.error("Could not detect a face clearly.")