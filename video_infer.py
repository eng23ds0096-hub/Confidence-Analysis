#!/usr/bin/env python3
# Frame-level FER + temporal aggregation (sliding windows over face crops; LSTM over each window).
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from facenet_pytorch import MTCNN

CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
NUM_CLASSES = 7
IMG_SIZE = 224


class VideoFERNet(nn.Module):
    def __init__(self, backbone="efficientnet_b0", num_classes=NUM_CLASSES, lstm_hidden=256, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0, global_pool="avg")
        feat_dim = self.backbone.num_features
        self.lstm = nn.LSTM(feat_dim, lstm_hidden, batch_first=True, bidirectional=True, num_layers=1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        b, t, c, h, w = x.shape
        xx = x.reshape(b * t, c, h, w)
        feat = self.backbone(xx)
        feat = feat.view(b, t, -1)
        out, _ = self.lstm(feat)
        last = self.drop(out[:, -1, :])
        return self.fc(last)


def build_val_aug():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="fer_video_result.json")
    ap.add_argument("--stride", type=int, default=2, help="use every Nth frame")
    ap.add_argument("--window", type=int, default=16, help="LSTM window length (frames per clip)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = VideoFERNet().to(device)
    ck = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ck["model"])
    model.eval()

    mtcnn = MTCNN(image_size=160, margin=0, min_face_size=40, device=device)
    aug = build_val_aug()

    cap = cv2.VideoCapture(args.video)
    frames_faces = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.stride != 0:
            idx += 1
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box, _prob = mtcnn.detect(rgb)
        if box is None or len(box) == 0:
            idx += 1
            continue
        b = box[0]
        x1, y1, x2, y2 = [int(max(0, v)) for v in b]
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            idx += 1
            continue
        t = aug(image=crop)["image"].float()
        frames_faces.append(t.numpy())
        idx += 1
    cap.release()

    if len(frames_faces) == 0:
        print(json.dumps({"error": "no_faces_detected"}))
        return

    T = args.window
    probs_list = []
    with torch.no_grad():
        step = max(1, T // 2)
        for start in range(0, len(frames_faces), step):
            chunk = frames_faces[start : start + T]
            if len(chunk) < T:
                chunk = chunk + [chunk[-1]] * (T - len(chunk))
            x = torch.from_numpy(np.stack(chunk)).unsqueeze(0).to(device)
            logits = model(x)
            pr = torch.softmax(logits, dim=1).cpu().numpy()[0]
            probs_list.append(pr)

    mean_prob = np.mean(np.stack(probs_list), axis=0)
    pred_idx = int(mean_prob.argmax())
    out = {
        "predicted_emotion": CLASS_NAMES[pred_idx],
        "confidence": float(mean_prob[pred_idx]),
        "distribution": {CLASS_NAMES[i]: float(mean_prob[i]) for i in range(NUM_CLASSES)},
        "windows": len(probs_list),
        "faces_used": len(frames_faces),
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
