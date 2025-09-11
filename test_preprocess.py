import os
import glob
import matplotlib.pyplot as plt
import librosa.display
from preprocess import load_and_normalize_audio, audio_to_mel_spectrogram
from preprocess import load_and_normalize_audio, audio_to_mel_spectrogram, save_mel_spectrogram


# Look inside Normal folder
folder_path = "data/train/Normal"
wav_files = glob.glob(os.path.join(folder_path, "*.wav"))

if not wav_files:
    raise FileNotFoundError(f"No .wav files found in {folder_path}")

file_path = wav_files[0]  # first file
print("Testing with file:", file_path)

# Load and normalize
audio, sr = load_and_normalize_audio(file_path)

print("Sample rate:", sr)
print("Audio shape:", audio.shape)
print("Min:", audio.min(), "Max:", audio.max())

# --- Plot waveform ---
plt.figure(figsize=(14, 4))
plt.plot(audio)
plt.title(f"Waveform of {os.path.basename(file_path)}")
plt.xlabel("Time (samples)")
plt.ylabel("Amplitude")
plt.show()

# --- Mel spectrogram ---
S_dB = audio_to_mel_spectrogram(audio, sr)

plt.figure(figsize=(10, 4))
librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', fmax=8000)
plt.colorbar(format='%+2.0f dB')
plt.title("Mel Spectrogram")
plt.tight_layout()
plt.show()

# --- Save Mel spectrogram as image ---
out_path = "sample_spectrogram.png"
save_mel_spectrogram(S_dB, out_path)
print(f"Spectrogram saved at {out_path}")