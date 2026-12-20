"""Prepare an attributed, research-only public ISL subset without changing local data."""
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "external"
REPO = "vidit031/isl-isolated-40words"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
LABELS = {"hello": "HELLO", "thank you": "THANK_YOU", "yes": "YES", "no": "NO",
          "goodbye": "BYE", "drink": "DRINK", "eat": "EAT", "come": "COME",
          "go": "GO", "please": "PLEASE", "sleep": "SLEEP", "write": "WRITE",
          "help": "HELP", "sorry": "SORRY", "stop": "STOP"}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    metadata = urllib.request.urlopen(BASE + "metadata.csv", timeout=30).read()
    (DEST / "aggregate_metadata.csv").write_bytes(metadata)
    rows = [r for r in csv.DictReader(io.StringIO(metadata.decode()))
            if r["word"] in LABELS and r["review_status"] == "accepted"
            and r["dataset"] in {"ISL500", "INCLUDE", "CISLR"}]

    def download(row):
        rel = Path(row["video_path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Unsafe video path")
        dest = DEST / "videos" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with urllib.request.urlopen(BASE + row["video_path"], timeout=60) as response:
                data = response.read(20_000_001)
            if len(data) > 20_000_000:
                raise ValueError("Unexpectedly large subset video")
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Video hash mismatch")
            dest.write_bytes(data)
        elif hashlib.sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Cached video hash mismatch")
        return row, dest

    with ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = list(pool.map(download, rows))
    print(f"Downloaded and hash-checked {len(downloaded)} public clips", flush=True)

    import cv2
    import mediapipe as mp
    import numpy as np
    from hand_features import coordinates
    from dataset import validate
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / "models/hand_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
    manifest, rejected = [], []
    for number, (row, video) in enumerate(downloaded):
        label = LABELS[row["word"]]
        name = video.stem
        out = DEST / "features" / label / (name + ".npy")
        if not out.exists():
            cap = cv2.VideoCapture(str(video))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            features = []
            try:
                with mp.tasks.vision.HandLandmarker.create_from_options(opts) as tracker:
                    for k, idx in enumerate(np.unique(np.linspace(0, max(count-1, 0), min(60, count)).astype(int))):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                        ok, frame = cap.read()
                        if not ok:
                            continue
                        rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                        result = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), k * 100)
                        data = coordinates(result)
                        if np.any(data):
                            features.append(data)
                if len(features) < 15:
                    rejected.append({"video": row["video_path"], "reason": "fewer than 15 visible-hand samples"})
                    continue
                seq = np.asarray(features, np.float32)
                # Match the app's visible-hand buffer; keep the temporal order.
                seq = seq[np.round(np.linspace(0, len(seq)-1, 30)).astype(int)]
                validate(seq)
                out.parent.mkdir(parents=True, exist_ok=True)
                np.save(out, seq)
            finally:
                cap.release()
        entry = dict(row)
        entry.update(label=label, feature_path=out.relative_to(ROOT).as_posix(),
                     public_mirror=REPO,
                     signer_group=("ISL500/" + row["signer"] if row["dataset"] == "ISL500" else
                                   row["dataset"] + "/unknown"))
        manifest.append(entry)
        if (number + 1) % 10 == 0:
            print(f"Extracted {number+1}/{len(downloaded)} clips", flush=True)
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (DEST / "rejected.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
    from collections import Counter
    print("Public coverage:", dict(Counter(e["label"] for e in manifest)), flush=True)


if __name__ == "__main__":
    main()
