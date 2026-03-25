import streamlit as st
import cv2
from deepface import DeepFace
import numpy as np

st.set_page_config(page_title="Live AI Emotion Detector", layout="wide")

st.title("😊 Real-time Face Emotion Detection")
st.write("Click 'Start' to open your webcam and see the AI analyze your emotions live.")

# Create two columns: one for the video, one for the results
col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("Instructions")
    st.info("1. Click 'Start Webcam'\n2. Look at the camera\n3. Press 'Stop' to end the session")
    status_text = st.empty()

# Add a Start/Stop button
run = st.checkbox('Start Webcam')

# 1. Initialize Webcam
FRAME_WINDOW = col1.image([]) # This creates a placeholder for the video
camera = cv2.VideoCapture(0)

# Variables for optimization
frame_count = 0
last_emotion = "Detecting..."

while run:
    ret, frame = camera.read()
    if not ret:
        st.error("Failed to access webcam.")
        break

    # Convert the frame to RGB (OpenCV uses BGR, Streamlit needs RGB)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 2. Performance Optimization: Only analyze every 5th frame
    if frame_count % 5 == 0:
        try:
            # Analyze frame
            results = DeepFace.analyze(frame_rgb, actions=['emotion'], enforce_detection=False)
            
            # Get data for the first face detected
            res = results[0]
            last_emotion = res['dominant_emotion']
            
            # Draw rectangle on the face
            x, y, w, h = res['region']['x'], res['region']['y'], res['region']['w'], res['region']['h']
            cv2.rectangle(frame_rgb, (x, y), (x + w, y + h), (0, 255, 0), 4)
            
            # Add text label
            cv2.putText(frame_rgb, last_emotion.upper(), (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            
        except Exception as e:
            pass # Skip frames where no face is found

    # 3. Update the UI
    FRAME_WINDOW.image(frame_rgb)
    status_text.metric("Detected Emotion", last_emotion.capitalize())
    
    frame_count += 1

else:
    st.write("Webcam is currently OFF")
    camera.release()

camera.release()