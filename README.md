# WATEEN AI | وتين

AI-powered acoustic anomaly detection for industrial pumps.

## Features
- Select one of four pump models.
- Upload a WAV audio recording.
- Extract MFCC acoustic features.
- Detect abnormal acoustic patterns.
- Visualize audio signals and analysis results.

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Models
Four pre-trained One-Class SVM models for pump IDs:
00, 02, 04, 06.
