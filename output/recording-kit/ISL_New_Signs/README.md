# Record five additional ISL signs on another Windows computer

This is a collection-only kit. It saves DRINK, FOOD, COME, GO and PLAY in the same format as the original project: mirrored camera, Left xyz then Right xyz, 30 frames x 126 values, missing hands zero-filled. It does not train or update the existing model.

## 1. Open this folder in VS Code

Extract the ZIP. Open the extracted ISL_New_Signs folder using File > Open Folder. Open Terminal > New Terminal. Install Python 3.12 on this computer if it is not available.

Run these PowerShell commands from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No environment activation, TensorFlow or Streamlit is required.

## 2. Download the hand tracker

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile 'models/hand_landmarker.task'
Get-FileHash models/hand_landmarker.task -Algorithm SHA256
```

Expected SHA256:
`fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`
If it does not match, retry the download before running collection.

## 3. Record the signs

Close any other camera programs. Run:

```powershell
.\.venv\Scripts\python.exe collect_data.py --signs DRINK FOOD COME GO PLAY --target 30
```

The collector records each selected sign until it has 30 valid examples, then advances to the next. Existing valid examples count toward the total. It does not overwrite them.

- Watch the sign label and three-second countdown. During the countdown, prepare your starting position.
- When recording begins (frame 1/30), perform ONE complete sign at your normal, consistent pace.
- Use actual verified ISL gestures. The word label does not teach you the gesture; do not substitute an unrelated gesture.
- Keep all hands required for the sign visible, with good lighting. The quality check only requires some hand visibility in 80% of frames; it cannot check whether the gesture is linguistically correct.
- Q in the camera window stops collection. Run the same command again to resume.
- For an external webcam, add --camera 1.
- Camera preview changes once per countdown second; that pause is intentional. During recording, the delay is 50 ms plus processing per frame.

To record one word at a time:

```powershell
.\.venv\Scripts\python.exe collect_data.py --signs DRINK --target 30
```

Replace DRINK with FOOD, COME, GO or PLAY as needed.

## 4. Verify the recordings

```powershell
.\.venv\Scripts\python.exe check_recordings.py
```

The initial target is 30 valid clips for each new sign: 150 clips total. This is an initial collection target, not proof of adequate data for reliable recognition. Clips contain coordinates, not webcam video files.

## 5. Transfer the five folders back

```powershell
Compress-Archive -Path data/DRINK,data/FOOD,data/COME,data/GO,data/PLAY -DestinationPath new_sign_recordings.zip
```

If the ZIP already exists, choose a different name to preserve it. Transfer the ZIP to the original computer. Extract the five class folders into that project's data/ directory, alongside HELLO, THANK_YOU, YES, NO, BYE and NO_SIGN. Preserve existing files. Do not replace the entire original data directory with the new device's data directory.

The original project's dataset.py must include the new labels before retraining:

```python
SIGNS = [
    "HELLO", "THANK_YOU", "YES", "NO", "BYE", "NO_SIGN",
    "DRINK", "FOOD", "COME", "GO", "PLAY"
]
```

There will then be ten meaningful signs plus NO_SIGN (11 output classes). Keep the original six labels in their existing order. The bundled old model still recognizes only its original labels. New recordings do not automatically add vocabulary to a trained model.

Retrain on the combined old and new recordings on the original computer, save a separate candidate model and test it before changing the app default. Do not train only the new five signs if you want to preserve recognition of the existing five. Do not overwrite v1.0.0.

## Recording across devices

Using one device/person only for new signs can cause the classifier to learn recording conditions instead of gestures. For stronger evaluation, collect both old and new signs across devices/users and hold out entire recording sessions. This kit preserves feature format and the recorder's delay, but differing hardware can still change sampling speed and landmark quality. Keep a record of who recorded each batch, device, date and approximate clip duration. Do not claim signer-independent accuracy from a random clip split.

Raw recordings are not included in the GitHub source repository. Share them separately with your team rather than forcing data/ into Git.
