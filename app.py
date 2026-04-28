import streamlit as st
import os
import sys
import tempfile
import uuid
import torch
import joblib
import numpy as np
import cv2
import pandas as pd
import librosa
import subprocess
import json
from pathlib import Path

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="Interview AI Analyzer", page_icon="🎤", layout="wide")

st.title("Interview AI Analyzer")
st.markdown("Upload an interview video to get a multimodal confidence score (facial + speech).")

st.markdown(
    """
    <style>
      :root {
        --bg0: #0b1220;
        --bg1: #111827;
        --card: rgba(255, 255, 255, 0.06);
        --card2: rgba(255, 255, 255, 0.085);
        --border: rgba(255, 255, 255, 0.12);
        --text: #e5e7eb;
        --muted: rgba(229,231,235,0.80);
        --good: #22c55e;
        --mid: #f59e0b;
        --bad: #ef4444;
      }
      body {
        background: linear-gradient(135deg, var(--bg0) 0%, var(--bg1) 100%);
        color: var(--text);
      }
      .card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 16px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
      }
      .card2 {
        background: var(--card2);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 16px;
      }
      .score {
        font-size: 36px;
        font-weight: 800;
        letter-spacing: -0.02em;
      }
      .muted { color: var(--muted); }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
VIDEO_INFER_SCRIPT_PATH = BASE_DIR / "video_infer.py"

try:
    # Bundled ffmpeg (no system installation required)
    from imageio_ffmpeg import get_ffmpeg_exe
except Exception:
    get_ffmpeg_exe = None

# --- 2. LOAD CLASSES (Paste your classes here) ---
# [Insert InterviewAudioExtractor class here]
import librosa
import numpy as np
import warnings

# Suppress annoying librosa/resampy warnings
warnings.filterwarnings('ignore')

class InterviewAudioExtractor:
    """
    Unified Feature Extractor for Interview Analysis.
    Generates 205 features to match the trained XGBoost model.
    """
    
    def __init__(self, sample_rate=22050, n_mfcc=40, n_mels=128):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels

    def _safe_load(self, audio_path):
        """Loads audio by bypassing resampy errors using soxr or scipy."""
        try:
            # Try soxr first (Standard in Kaggle/Colab)
            return librosa.load(audio_path, sr=self.sample_rate, res_type='soxr_hq')
        except:
            # Fallback to scipy (Very stable, no external dependencies)
            try:
                return librosa.load(audio_path, sr=self.sample_rate, res_type='scipy')
            except Exception as e:
                print(f"❌ Critical Load Error: {e}")
                return None, None

    def extract_features(self, audio_path):
        """Extracts the exact 205-feature vector used for training."""
        try:
            y, sr = self._safe_load(audio_path)
            if y is None or len(y) == 0:
                return None

            features = []
            
            # --- 1. MFCC Block (160 features) ---
            # Mean, Std, Delta, Delta2 for 40 coefficients
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            features.extend(np.mean(mfcc, axis=1))
            features.extend(np.std(mfcc, axis=1))
            features.extend(np.mean(librosa.feature.delta(mfcc), axis=1))
            features.extend(np.mean(librosa.feature.delta(mfcc, order=2), axis=1))

            # --- 2. Pitch Block (5 features) ---
            pitches, _ = librosa.piptrack(y=y, sr=sr)
            p_vals = pitches[pitches > 0]
            if len(p_vals) > 0:
                features.extend([np.mean(p_vals), np.std(p_vals), np.max(p_vals), np.min(p_vals), np.ptp(p_vals)])
            else:
                features.extend([0, 0, 0, 0, 0])

            # --- 3. Energy Block (4 features) ---
            rms = librosa.feature.rms(y=y)[0]
            features.extend([np.mean(rms), np.std(rms), np.max(rms), np.min(rms)])

            # --- 4. Zero Crossing Rate (2 features) ---
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            features.extend([np.mean(zcr), np.std(zcr)])

            # --- 5. Spectral Block (6 features) ---
            features.extend([np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)), np.std(librosa.feature.spectral_centroid(y=y, sr=sr))])
            features.extend([np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)), np.std(librosa.feature.spectral_rolloff(y=y, sr=sr))])
            features.extend([np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)), np.std(librosa.feature.spectral_bandwidth(y=y, sr=sr))])

            # --- 6. Mel Spectrogram (2 features) ---
            mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=self.n_mels)
            features.extend([np.mean(mel), np.std(mel)])

            # --- 7. Chroma Block (24 features) ---
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            features.extend(np.mean(chroma, axis=1))
            features.extend(np.std(chroma, axis=1))

            # --- 8. Tempo Block (1 feature) ---
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            tempo_val = tempo if np.isscalar(tempo) else tempo[0]
            features.append(float(tempo_val))

            # --- 9. Speech Ratio Block (1 feature) ---
            intervals = librosa.effects.split(y, top_db=20)
            speech_len = sum([e - s for s, e in intervals]) / sr
            total_dur = len(y) / sr
            features.append(speech_len / total_dur if total_dur > 0 else 0)

            return np.array(features)
            
        except Exception as e:
            print(f"❌ Feature Extraction Error: {e}")
            return None
        
# [Insert VideoFERNet class here]
import base64
from pathlib import Path
_B64 = "IyEvdXNyL2Jpbi9lbnYgcHl0aG9uMwojIEZyYW1lLWxldmVsIEZFUiArIHRlbXBvcmFsIGFnZ3JlZ2F0aW9uIChzbGlkaW5nIHdpbmRvd3Mgb3ZlciBmYWNlIGNyb3BzOyBMU1RNIG92ZXIgZWFjaCB3aW5kb3cpLgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGpzb24KZnJvbSBwYXRobGliIGltcG9ydCBQYXRoCgppbXBvcnQgY3YyCmltcG9ydCBudW1weSBhcyBucAppbXBvcnQgdG9yY2gKaW1wb3J0IHRvcmNoLm5uIGFzIG5uCmltcG9ydCB0aW1tCmltcG9ydCBhbGJ1bWVudGF0aW9ucyBhcyBBCmZyb20gYWxidW1lbnRhdGlvbnMucHl0b3JjaCBpbXBvcnQgVG9UZW5zb3JWMgpmcm9tIGZhY2VuZXRfcHl0b3JjaCBpbXBvcnQgTVRDTk4KCkNMQVNTX05BTUVTID0gWyJhbmdyeSIsICJkaXNndXN0IiwgImZlYXIiLCAiaGFwcHkiLCAic2FkIiwgInN1cnByaXNlIiwgIm5ldXRyYWwiXQpOVU1fQ0xBU1NFUyA9IDcKSU1HX1NJWkUgPSAyMjQKCgpjbGFzcyBWaWRlb0ZFUk5ldChubi5Nb2R1bGUpOgogICAgZGVmIF9faW5pdF9fKHNlbGYsIGJhY2tib25lPSJlZmZpY2llbnRuZXRfYjAiLCBudW1fY2xhc3Nlcz1OVU1fQ0xBU1NFUywgbHN0bV9oaWRkZW49MjU2LCBkcm9wb3V0PTAuMyk6CiAgICAgICAgc3VwZXIoKS5fX2luaXRfXygpCiAgICAgICAgc2VsZi5iYWNrYm9uZSA9IHRpbW0uY3JlYXRlX21vZGVsKGJhY2tib25lLCBwcmV0cmFpbmVkPUZhbHNlLCBudW1fY2xhc3Nlcz0wLCBnbG9iYWxfcG9vbD0iYXZnIikKICAgICAgICBmZWF0X2RpbSA9IHNlbGYuYmFja2JvbmUubnVtX2ZlYXR1cmVzCiAgICAgICAgc2VsZi5sc3RtID0gbm4uTFNUTShmZWF0X2RpbSwgbHN0bV9oaWRkZW4sIGJhdGNoX2ZpcnN0PVRydWUsIGJpZGlyZWN0aW9uYWw9VHJ1ZSwgbnVtX2xheWVycz0xKQogICAgICAgIHNlbGYuZHJvcCA9IG5uLkRyb3BvdXQoZHJvcG91dCkKICAgICAgICBzZWxmLmZjID0gbm4uTGluZWFyKGxzdG1faGlkZGVuICogMiwgbnVtX2NsYXNzZXMpCgogICAgZGVmIGZvcndhcmQoc2VsZiwgeCk6CiAgICAgICAgaWYgeC5kaW0oKSA9PSA0OgogICAgICAgICAgICB4ID0geC51bnNxdWVlemUoMSkKICAgICAgICBiLCB0LCBjLCBoLCB3ID0geC5zaGFwZQogICAgICAgIHh4ID0geC5yZXNoYXBlKGIgKiB0LCBjLCBoLCB3KQogICAgICAgIGZlYXQgPSBzZWxmLmJhY2tib25lKHh4KQogICAgICAgIGZlYXQgPSBmZWF0LnZpZXcoYiwgdCwgLTEpCiAgICAgICAgb3V0LCBfID0gc2VsZi5sc3RtKGZlYXQpCiAgICAgICAgbGFzdCA9IHNlbGYuZHJvcChvdXRbOiwgLTEsIDpdKQogICAgICAgIHJldHVybiBzZWxmLmZjKGxhc3QpCgoKZGVmIGJ1aWxkX3ZhbF9hdWcoKToKICAgIHJldHVybiBBLkNvbXBvc2UoWwogICAgICAgIEEuUmVzaXplKElNR19TSVpFLCBJTUdfU0laRSksCiAgICAgICAgQS5Ob3JtYWxpemUobWVhbj0oMC40ODUsIDAuNDU2LCAwLjQwNiksIHN0ZD0oMC4yMjksIDAuMjI0LCAwLjIyNSkpLAogICAgICAgIFRvVGVuc29yVjIoKSwKICAgIF0pCgoKZGVmIG1haW4oKToKICAgIGFwID0gYXJncGFyc2UuQXJndW1lbnRQYXJzZXIoKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLXZpZGVvIiwgcmVxdWlyZWQ9VHJ1ZSkKICAgIGFwLmFkZF9hcmd1bWVudCgiLS1jaGVja3BvaW50IiwgcmVxdWlyZWQ9VHJ1ZSkKICAgIGFwLmFkZF9hcmd1bWVudCgiLS1vdXQiLCBkZWZhdWx0PSJmZXJfdmlkZW9fcmVzdWx0Lmpzb24iKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLXN0cmlkZSIsIHR5cGU9aW50LCBkZWZhdWx0PTIsIGhlbHA9InVzZSBldmVyeSBOdGggZnJhbWUiKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLXdpbmRvdyIsIHR5cGU9aW50LCBkZWZhdWx0PTE2LCBoZWxwPSJMU1RNIHdpbmRvdyBsZW5ndGggKGZyYW1lcyBwZXIgY2xpcCkiKQogICAgYXAuYWRkX2FyZ3VtZW50KCItLWRldmljZSIsIGRlZmF1bHQ9ImN1ZGEiKQogICAgYXJncyA9IGFwLnBhcnNlX2FyZ3MoKQoKICAgIGRldmljZSA9IHRvcmNoLmRldmljZShhcmdzLmRldmljZSBpZiB0b3JjaC5jdWRhLmlzX2F2YWlsYWJsZSgpIGVsc2UgImNwdSIpCiAgICBtb2RlbCA9IFZpZGVvRkVSTmV0KCkudG8oZGV2aWNlKQogICAgY2sgPSB0b3JjaC5sb2FkKGFyZ3MuY2hlY2twb2ludCwgbWFwX2xvY2F0aW9uPWRldmljZSkKICAgIG1vZGVsLmxvYWRfc3RhdGVfZGljdChja1sibW9kZWwiXSkKICAgIG1vZGVsLmV2YWwoKQoKICAgIG10Y25uID0gTVRDTk4oaW1hZ2Vfc2l6ZT0xNjAsIG1hcmdpbj0wLCBtaW5fZmFjZV9zaXplPTQwLCBkZXZpY2U9ZGV2aWNlKQogICAgYXVnID0gYnVpbGRfdmFsX2F1ZygpCgogICAgY2FwID0gY3YyLlZpZGVvQ2FwdHVyZShhcmdzLnZpZGVvKQogICAgZnJhbWVzX2ZhY2VzID0gW10KICAgIGlkeCA9IDAKICAgIHdoaWxlIFRydWU6CiAgICAgICAgb2ssIGZyYW1lID0gY2FwLnJlYWQoKQogICAgICAgIGlmIG5vdCBvazoKICAgICAgICAgICAgYnJlYWsKICAgICAgICBpZiBpZHggJSBhcmdzLnN0cmlkZSAhPSAwOgogICAgICAgICAgICBpZHggKz0gMQogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHJnYiA9IGN2Mi5jdnRDb2xvcihmcmFtZSwgY3YyLkNPTE9SX0JHUjJSR0IpCiAgICAgICAgYm94LCBfcHJvYiA9IG10Y25uLmRldGVjdChyZ2IpCiAgICAgICAgaWYgYm94IGlzIE5vbmUgb3IgbGVuKGJveCkgPT0gMDoKICAgICAgICAgICAgaWR4ICs9IDEKICAgICAgICAgICAgY29udGludWUKICAgICAgICBiID0gYm94WzBdCiAgICAgICAgeDEsIHkxLCB4MiwgeTIgPSBbaW50KG1heCgwLCB2KSkgZm9yIHYgaW4gYl0KICAgICAgICBjcm9wID0gcmdiW3kxOnkyLCB4MTp4Ml0KICAgICAgICBpZiBjcm9wLnNpemUgPT0gMDoKICAgICAgICAgICAgaWR4ICs9IDEKICAgICAgICAgICAgY29udGludWUKICAgICAgICB0ID0gYXVnKGltYWdlPWNyb3ApWyJpbWFnZSJdLmZsb2F0KCkKICAgICAgICBmcmFtZXNfZmFjZXMuYXBwZW5kKHQubnVtcHkoKSkKICAgICAgICBpZHggKz0gMQogICAgY2FwLnJlbGVhc2UoKQoKICAgIGlmIGxlbihmcmFtZXNfZmFjZXMpID09IDA6CiAgICAgICAgcHJpbnQoanNvbi5kdW1wcyh7ImVycm9yIjogIm5vX2ZhY2VzX2RldGVjdGVkIn0pKQogICAgICAgIHJldHVybgoKICAgIFQgPSBhcmdzLndpbmRvdwogICAgcHJvYnNfbGlzdCA9IFtdCiAgICB3aXRoIHRvcmNoLm5vX2dyYWQoKToKICAgICAgICBzdGVwID0gbWF4KDEsIFQgLy8gMikKICAgICAgICBmb3Igc3RhcnQgaW4gcmFuZ2UoMCwgbGVuKGZyYW1lc19mYWNlcyksIHN0ZXApOgogICAgICAgICAgICBjaHVuayA9IGZyYW1lc19mYWNlc1tzdGFydCA6IHN0YXJ0ICsgVF0KICAgICAgICAgICAgaWYgbGVuKGNodW5rKSA8IFQ6CiAgICAgICAgICAgICAgICBjaHVuayA9IGNodW5rICsgW2NodW5rWy0xXV0gKiAoVCAtIGxlbihjaHVuaykpCiAgICAgICAgICAgIHggPSB0b3JjaC5mcm9tX251bXB5KG5wLnN0YWNrKGNodW5rKSkudW5zcXVlZXplKDApLnRvKGRldmljZSkKICAgICAgICAgICAgbG9naXRzID0gbW9kZWwoeCkKICAgICAgICAgICAgcHIgPSB0b3JjaC5zb2Z0bWF4KGxvZ2l0cywgZGltPTEpLmNwdSgpLm51bXB5KClbMF0KICAgICAgICAgICAgcHJvYnNfbGlzdC5hcHBlbmQocHIpCgogICAgbWVhbl9wcm9iID0gbnAubWVhbihucC5zdGFjayhwcm9ic19saXN0KSwgYXhpcz0wKQogICAgcHJlZF9pZHggPSBpbnQobWVhbl9wcm9iLmFyZ21heCgpKQogICAgb3V0ID0gewogICAgICAgICJwcmVkaWN0ZWRfZW1vdGlvbiI6IENMQVNTX05BTUVTW3ByZWRfaWR4XSwKICAgICAgICAiY29uZmlkZW5jZSI6IGZsb2F0KG1lYW5fcHJvYltwcmVkX2lkeF0pLAogICAgICAgICJkaXN0cmlidXRpb24iOiB7Q0xBU1NfTkFNRVNbaV06IGZsb2F0KG1lYW5fcHJvYltpXSkgZm9yIGkgaW4gcmFuZ2UoTlVNX0NMQVNTRVMpfSwKICAgICAgICAid2luZG93cyI6IGxlbihwcm9ic19saXN0KSwKICAgICAgICAiZmFjZXNfdXNlZCI6IGxlbihmcmFtZXNfZmFjZXMpLAogICAgfQogICAgUGF0aChhcmdzLm91dCkud3JpdGVfdGV4dChqc29uLmR1bXBzKG91dCwgaW5kZW50PTIpLCBlbmNvZGluZz0idXRmLTgiKQogICAgcHJpbnQoanNvbi5kdW1wcyhvdXQsIGluZGVudD0yKSkKCgppZiBfX25hbWVfXyA9PSAiX19tYWluX18iOgogICAgbWFpbigpCg=="
if not VIDEO_INFER_SCRIPT_PATH.exists():
    VIDEO_INFER_SCRIPT_PATH.write_bytes(base64.b64decode(_B64))
    print(f"Wrote {VIDEO_INFER_SCRIPT_PATH}")

import torch
import torch.nn as nn
import timm

class VideoFERNet(nn.Module):
    """
    Video-based Facial Expression Recognition Network.
    Uses EfficientNet-B0 for spatial features and LSTM for temporal cues.
    """
    def __init__(self, backbone="efficientnet_b0", num_classes=7, lstm_hidden=256, dropout=0.3):
        super(VideoFERNet, self).__init__()
        # Load the spatial feature extractor (backbone)
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0, global_pool="avg")
        feat_dim = self.backbone.num_features
        
        # Temporal layer (LSTM) to analyze a sequence of frames
        self.lstm = nn.LSTM(feat_dim, lstm_hidden, batch_first=True, bidirectional=True, num_layers=1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        # x shape: [Batch, Time, Channels, Height, Width]
        if x.dim() == 4:
            x = x.unsqueeze(1)
        
        b, t, c, h, w = x.shape
        xx = x.reshape(b * t, c, h, w)
        
        # Extract features for each frame
        feat = self.backbone(xx)
        feat = feat.view(b, t, -1)
        
        # Pass through LSTM for temporal analysis
        out, _ = self.lstm(feat)
        
        # Take the output from the last temporal state
        last = self.drop(out[:, -1, :])
        return self.fc(last)

# VideoFERNet below is only kept for compatibility with the notebook.
# The app itself runs `video_infer.py` (decoded from base64) via subprocess.

# --- 3. MODEL RESOLUTION + CACHING ---
def _find_first_matching(models_dir: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        matches = list(models_dir.glob(pat))
        if matches:
            return matches[0]
    return None


def resolve_model_paths() -> tuple[Path, Path, Path]:
    """
    Returns:
      (audio_model_path, audio_scaler_path, video_checkpoint_path)
    """
    audio_model_path_env = os.getenv("AUDIO_MODEL_PATH")
    audio_scaler_path_env = os.getenv("AUDIO_SCALER_PATH")
    video_ckpt_path_env = os.getenv("VIDEO_CKPT_PATH")

    if audio_model_path_env and audio_scaler_path_env and video_ckpt_path_env:
        audio_model_path = Path(audio_model_path_env)
        audio_scaler_path = Path(audio_scaler_path_env)
        video_ckpt_path = Path(video_ckpt_path_env)
    else:
        audio_model_path = _find_first_matching(
            MODELS_DIR,
            [
                "**/*best*audio*model*.pkl",
                "**/*audio*model*.pkl",
                "**/*xgb*.pkl",
            ],
        ) or (MODELS_DIR / "best_audio_model_xgb.pkl")

        audio_scaler_path = _find_first_matching(
            MODELS_DIR,
            [
                "**/*scaler*.pkl",
                "**/*audio*scaler*.pkl",
            ],
        ) or (MODELS_DIR / "scaler_audio.pkl")

        video_ckpt_path = _find_first_matching(
            MODELS_DIR,
            [
                "**/best_fer_video.pt",
                "**/*.pt",
            ],
        ) or (MODELS_DIR / "best_fer_video.pt")

    missing = [p for p in [audio_model_path, audio_scaler_path, video_ckpt_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s). Ensure your `models/` folder contains audio + video artifacts.\n"
            f"Missing: {', '.join(str(m) for m in missing)}\n"
            f"Looked in: {MODELS_DIR}"
        )

    return audio_model_path, audio_scaler_path, video_ckpt_path


@st.cache_resource
def load_audio_assets(audio_model_path: str, audio_scaler_path: str):
    audio_model = joblib.load(audio_model_path)
    scaler = joblib.load(audio_scaler_path)
    return audio_model, scaler


EXTRACTOR = InterviewAudioExtractor()


def extract_audio_wav(video_path: Path, wav_path: Path, sample_rate: int) -> None:
    """
    Extracts a mono WAV audio track from the input video.
    Uses imageio-ffmpeg so you do not need system ffmpeg installed.
    """
    if get_ffmpeg_exe is None:
        raise RuntimeError(
            "Bundled ffmpeg is not available. Install `imageio-ffmpeg` (via requirements.txt) "
            "or install system ffmpeg and retry."
        )

    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (code {proc.returncode}). stderr:\n{proc.stderr[-1500:]}")


def predict_audio_confidence(video_path: Path, audio_model, scaler) -> float:
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "audio.wav"
        extract_audio_wav(video_path, wav_path, EXTRACTOR.sample_rate)

        feat = EXTRACTOR.extract_features(str(wav_path))
        if feat is None:
            return 0.5

        feat_s = scaler.transform(feat.reshape(1, -1))
        # Model returns class probabilities; class 1 is "confident"
        return float(audio_model.predict_proba(feat_s)[0][1])


def predict_video_confidence(video_path: Path, video_ckpt_path: Path, stride: int) -> tuple[float, str]:
    if not VIDEO_INFER_SCRIPT_PATH.exists():
        raise FileNotFoundError(f"Expected {VIDEO_INFER_SCRIPT_PATH} to exist.")

    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / f"video_res_stride{stride}.json"

        cmd = [
            sys.executable,
            str(VIDEO_INFER_SCRIPT_PATH),
            "--video",
            str(video_path),
            "--checkpoint",
            str(video_ckpt_path),
            "--out",
            str(out_json),
            "--stride",
            str(stride),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Video inference failed (code {proc.returncode}). stderr:\n{proc.stderr[-2000:]}")

        # Some inference scripts may treat `--out` as a filename (relative to CWD).
        if not out_json.exists():
            alt = Path(out_json.name)
            if alt.exists():
                out_json = alt
            else:
                raise FileNotFoundError(f"Video inference did not produce output: {out_json}")

        with open(out_json, "r", encoding="utf-8") as f:
            v_res = json.load(f)

        p_video = float(v_res.get("confidence", 0.5))
        predicted_emotion = str(v_res.get("predicted_emotion", "Unknown"))
        return p_video, predicted_emotion


def confidence_bucket(final_conf: float) -> tuple[str, str]:
    if final_conf > 0.70:
        return "HIGH CONFIDENCE", "success"
    if final_conf > 0.45:
        return "MEDIUM CONFIDENCE", "warning"
    return "LOW CONFIDENCE", "error"


def analyze_single_video(video_path: Path, stride: int, audio_model, scaler, video_ckpt_path: Path) -> dict:
    p_audio = predict_audio_confidence(video_path, audio_model, scaler)
    p_video, emotion = predict_video_confidence(video_path, video_ckpt_path, stride=stride)
    final_conf = (0.6 * p_video) + (0.4 * p_audio)
    bucket, level = confidence_bucket(final_conf)
    return {
        "video": video_path.name,
        "video_confidence": p_video,
        "audio_confidence": p_audio,
        "final_confidence": final_conf,
        "predicted_emotion": emotion,
        "bucket": bucket,
        "level": level,
    }


def render_scorecard(result: dict) -> None:
    final_conf = result["final_confidence"]
    p_video = result["video_confidence"]
    p_audio = result["audio_confidence"]
    emotion = result["predicted_emotion"]
    bucket = result["bucket"]

    color = "var(--good)" if result["level"] == "success" else "var(--mid)" if result["level"] == "warning" else "var(--bad)"

    st.markdown(
        f"""
        <div class="card2">
          <div class="muted" style="margin-bottom:6px;">Predicted Emotion (Video)</div>
          <div style="font-size:18px;font-weight:700;">{emotion}</div>
          <div style="height:10px;"></div>
          <div class="muted" style="margin-bottom:6px;">Final Confidence</div>
          <div class="score" style="color:{color};">{final_conf*100:.1f}%</div>
          <div class="muted" style="margin-top:4px;">{bucket}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    c1.metric("Video Confidence", f"{p_video*100:.1f}%")
    c2.metric("Audio Confidence", f"{p_audio*100:.1f}%")
    with c3:
        st.progress(final_conf)
        if result["level"] == "success":
            st.success("🟢 Strong confidence signals detected.")
        elif result["level"] == "warning":
            st.warning("🟡 Mixed confidence signals detected.")
        else:
            st.error("🔴 Low confidence signals detected.")


# --- 4. THE UI SIDEBAR + MAIN APP ---
st.sidebar.header("Inputs")
analysis_mode = st.sidebar.radio("Mode", ["Single video", "Dataset (multiple videos)"], index=0)
stride = st.sidebar.slider("Video stride (speed vs accuracy)", min_value=1, max_value=8, value=2, step=1)

try:
    audio_model_path, audio_scaler_path, video_ckpt_path = resolve_model_paths()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

audio_model, audio_scaler = load_audio_assets(str(audio_model_path), str(audio_scaler_path))

st.sidebar.markdown("---")
st.sidebar.caption(f"Using checkpoint: {video_ckpt_path.name}")
st.sidebar.caption(f"Using audio model: {audio_model_path.name}")

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Upload Interview Video")
st.markdown("</div>", unsafe_allow_html=True)

if analysis_mode == "Single video":
    uploaded_file = st.file_uploader("Choose an interview video...", type=["mp4", "mov", "avi"])
    if uploaded_file is not None:
        video_bytes = uploaded_file.getvalue()
        video_ext = Path(uploaded_file.name).suffix or ".mp4"
        with tempfile.TemporaryDirectory() as td:
            video_path = Path(td) / ("upload_video" + video_ext)
            video_path.write_bytes(video_bytes)
            st.video(str(video_path))

            if st.button("🚀 Run Behavioral Analysis", type="primary"):
                with st.spinner("Analyzing facial cues + speech confidence..."):
                    result = analyze_single_video(
                        video_path=video_path,
                        stride=stride,
                        audio_model=audio_model,
                        scaler=audio_scaler,
                        video_ckpt_path=video_ckpt_path,
                    )
                render_scorecard(result)
                st.info("Tip: Use a clear, front-facing video and steady speech for best results.")

else:
    uploaded_files = st.file_uploader(
        "Upload multiple interview videos (batch test)",
        type=["mp4", "mov", "avi"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        st.caption(f"Ready to analyze {len(uploaded_files)} file(s).")
        if st.button("⚡ Analyze Dataset", type="primary"):
            results = []
            progress = st.progress(0.0)

            for i, up in enumerate(uploaded_files):
                with st.spinner(f"Analyzing {up.name} ({i+1}/{len(uploaded_files)})..."):
                    video_bytes = up.getvalue()
                    video_ext = Path(up.name).suffix or ".mp4"
                    with tempfile.TemporaryDirectory() as td:
                        safe_name = ("upload_" + up.name).replace(" ", "_")[:120]
                        video_path = Path(td) / safe_name
                        if video_path.suffix == "":
                            video_path = video_path.with_suffix(video_ext)
                        video_path.write_bytes(video_bytes)

                        results.append(
                            analyze_single_video(
                                video_path=video_path,
                                stride=stride,
                                audio_model=audio_model,
                                scaler=audio_scaler,
                                video_ckpt_path=video_ckpt_path,
                            )
                        )
                progress.progress((i + 1) / len(uploaded_files))

            df = pd.DataFrame(results)
            if not df.empty:
                df["Video %"] = (df["video_confidence"] * 100).map(lambda x: f"{x:.1f}%")
                df["Audio %"] = (df["audio_confidence"] * 100).map(lambda x: f"{x:.1f}%")
                df["Final %"] = (df["final_confidence"] * 100).map(lambda x: f"{x:.1f}%")

                show_cols = ["video", "predicted_emotion", "bucket", "Video %", "Audio %", "Final %"]
                st.dataframe(df[show_cols], use_container_width=True)

                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download results CSV",
                    data=csv_bytes,
                    file_name="interview_analysis_results.csv",
                    mime="text/csv",
                )

                best_idx = int(df["final_confidence"].idxmax())
                best = results[best_idx]
                st.subheader("Best Match (highest confidence)")
                render_scorecard(best)


st.sidebar.markdown("---")
st.sidebar.write("Developed by Amit Singh | DSU Data Science")