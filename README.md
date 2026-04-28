# InterviewAnalysis_App

Multimodal interview confidence analyzer:
- Video: facial cues (body language / expressions)
- Audio: speech confidence features
- Late fusion: `final = 0.6 * video + 0.4 * audio`

## 1) Setup
1. Put your model files into `models/`:
   - `models/best_audio_model_xgb.pkl`
   - `models/scaler_audio.pkl`
   - `models/best_fer_video.pt`

2. Install dependencies:
   - `pip install -r requirements.txt`

> Note: you said `ffmpeg` is not installed. This app uses `imageio-ffmpeg` (bundled ffmpeg) automatically.

## 2) Run locally
From the project folder:
- `streamlit run app.py`

Open the displayed local URL in your browser.

## 3) Usage
- **Single video**: upload one interview clip and click **Run Behavioral Analysis**
- **Dataset (multiple videos)**: upload multiple clips and click **Analyze Dataset** to get a results table + downloadable CSV

## 4) Configuration (optional)
If your model filenames differ, you can override paths via environment variables:
- `AUDIO_MODEL_PATH`
- `AUDIO_SCALER_PATH`
- `VIDEO_CKPT_PATH`

