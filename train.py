import os
import numpy as np
import librosa
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import sounddevice as sd  # for audio playback

# -----------------------------
# PATHS (match your structure)
# -----------------------------
AUDIO_DIR = "data/audio"
VIDEO_DIR = "data/videos"

# -----------------------------
# 1. Load audio features (MFCC)
# -----------------------------
def load_audio_features(audio_file, sr=16000, n_mfcc=13):
    y, sr = librosa.load(audio_file, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc = np.expand_dims(mfcc, -1)  # add channel dimension
    return mfcc

# -----------------------------
# 2. Load video frames
# -----------------------------
def load_video_frames(video_folder, img_size=(112, 112), max_frames=20):
    frames = []
    files = sorted(os.listdir(video_folder))[:max_frames]  # only first N frames
    for file in files:
        filepath = os.path.join(video_folder, file)
        img = cv2.imread(filepath)
        if img is not None:
            img = cv2.resize(img, img_size)
            frames.append(img)
    frames = np.array(frames) / 255.0  # normalize
    return frames

# -----------------------------
# 3. Create dataset (audio + video)
# -----------------------------
def create_dataset():
    X_audio, X_video, y = [], [], []
    labels = {name: idx for idx, name in enumerate(sorted(os.listdir(AUDIO_DIR)))}

    idx = 0
    for file in os.listdir(AUDIO_DIR):
        if not file.endswith(".wav"):
            continue

        name = file.split(".")[0]
        audio_path = os.path.join(AUDIO_DIR, file)
        video_path = os.path.join(VIDEO_DIR, name)

        if not os.path.exists(video_path):
            continue

        mfcc = load_audio_features(audio_path)
        frames = load_video_frames(video_path)

        if mfcc.shape[1] < 10 or len(frames) == 0:
            continue

        X_audio.append(mfcc)
        X_video.append(frames)
        y.append(idx % 2)  # dummy binary labels
        idx += 1

    return X_audio, X_video, np.array(y)

# -----------------------------
# 4. Build simple multimodal model
# -----------------------------
def build_model(max_len):
    # Audio branch
    audio_input = layers.Input(shape=(13, max_len, 1), name="audio_input")
    x = layers.Conv2D(16, (3,3), activation="relu")(audio_input)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Flatten()(x)
    audio_out = layers.Dense(32, activation="relu")(x)

    # Video branch
    video_input = layers.Input(shape=(20, 112, 112, 3), name="video_input")
    y = layers.Conv3D(16, (3,3,3), activation="relu")(video_input)
    y = layers.MaxPooling3D((2,2,2))(y)
    y = layers.Flatten()(y)
    video_out = layers.Dense(32, activation="relu")(y)

    # Combine
    combined = layers.concatenate([audio_out, video_out])
    out = layers.Dense(2, activation="softmax")(combined)

    model = models.Model(inputs=[audio_input, video_input], outputs=out)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

# -----------------------------
# 5. Main Training + Evaluation
# -----------------------------
if __name__ == "__main__":
    print("Loading dataset...")
    X_audio, X_video, y = create_dataset()

    # Pad audio features for training
    max_len = max(a.shape[1] for a in X_audio)
    X_audio_padded = np.zeros((len(X_audio), 13, max_len, 1))
    for i, a in enumerate(X_audio):
        X_audio_padded[i, :, :a.shape[1], :] = a

    # Pad video frames for training
    X_video_padded = np.zeros((len(X_video), 20, 112, 112, 3))
    for i, v in enumerate(X_video):
        length = min(20, v.shape[0])
        X_video_padded[i, :length] = v[:length]

    print(f"Audio shape: {X_audio_padded.shape}")
    print(f"Video shape: {X_video_padded.shape}")
    print(f"Labels shape: {y.shape}")

    # -----------------------------
    # Interactive review for first 3 audio/video samples
    # -----------------------------
    audio_files = sorted([f for f in os.listdir(AUDIO_DIR) if f.endswith(".wav")])
    max_samples = 5  # number of samples to review

    for first_audio_file in audio_files[:max_samples]:
        name = first_audio_file.split(".")[0]
        video_path = os.path.join(VIDEO_DIR, name)
        audio_path = os.path.join(AUDIO_DIR, first_audio_file)

        if not os.path.exists(video_path):
            print(f"Video folder not found for {first_audio_file}, skipping...")
            continue

        # Load waveform and MFCC
        y_audio, sr_audio = librosa.load(audio_path, sr=16000)
        mfcc_real = librosa.feature.mfcc(y=y_audio, sr=sr_audio, n_mfcc=13)
        frames_real = load_video_frames(video_path)
        if len(frames_real) == 0:
            continue

        # Play audio
        print(f"Playing audio sample: {first_audio_file}")
        sd.play(y_audio, sr_audio)
        sd.wait()

        # Plot MFCC + video frames with vertical sync lines
        plt.figure(figsize=(20, 6))
        plt.subplot(2, 6, (1, 3))
        plt.imshow(mfcc_real.T, aspect='auto', origin='lower')
        plt.title(f"Real Audio MFCC: {first_audio_file}")
        plt.xlabel("Time frames")
        plt.ylabel("MFCC coefficients")
        plt.colorbar()

        num_display_frames = min(5, len(frames_real))
        frame_indices = np.linspace(0, len(frames_real) - 1, num_display_frames, dtype=int)

        # Draw vertical lines on MFCC where video frames occur
        for idx in frame_indices:
            plt.axvline(x=idx, color='r', linestyle='--', linewidth=1)

        # Plot video frames
        for i, idx in enumerate(frame_indices, start=4):
            plt.subplot(2, 6, i)
            plt.imshow(frames_real[idx])
            plt.axis("off")
            percent = int((idx / (len(frames_real) - 1)) * 100)
            plt.title(f"Frame {idx + 1}\n({percent}%)")

        plt.tight_layout()
        plt.show()
    # -----------------------------
    # Build model
    # -----------------------------
    model = build_model(max_len)

    # Train
    print("Training...")
    history = model.fit(
        {"audio_input": X_audio_padded, "video_input": X_video_padded},
        y,
        epochs=10,
        batch_size=2,
        validation_split=0.2
    )
    print("Training finished ✅")

    # -----------------------------
    # Evaluate
    # -----------------------------
    preds = model.predict({"audio_input": X_audio_padded, "video_input": X_video_padded})
    y_pred = np.argmax(preds, axis=1)

    print("\nClassification Report:")
    print(classification_report(y, y_pred))

    cm = confusion_matrix(y, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.show()

    # Accuracy/Loss Plots
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()

    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()