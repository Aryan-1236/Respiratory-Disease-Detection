import librosa
import numpy as np

def load_and_normalize_audio(file_path, target_sr=22050):
    """
    Load a .wav file and normalize amplitude.
    
    Args:
        file_path (str): Path to the .wav file
        target_sr (int): Target sample rate (default 22050 Hz)

    Returns:
        np.ndarray: Normalized audio signal
        int: Sample rate
    """
    # Load audio (resampled to target_sr)
    audio, sr = librosa.load(file_path, sr=target_sr)

    # Normalize amplitude to range [-1, 1]
    audio = audio / np.max(np.abs(audio))

    return audio, sr
import librosa
import numpy as np

def load_and_normalize_audio(file_path, target_sr=22050):
    """
    Load a .wav file and normalize amplitude.
    
    Args:
        file_path (str): Path to the .wav file
        target_sr (int): Target sample rate (default 22050 Hz)

    Returns:
        np.ndarray: Normalized audio signal
        int: Sample rate
    """
    # Load audio (resampled to target_sr)
    audio, sr = librosa.load(file_path, sr=target_sr)

    # Normalize amplitude to range [-1, 1]
    audio = audio / np.max(np.abs(audio))

    return audio, sr
import librosa.display
import matplotlib.pyplot as plt

def audio_to_mel_spectrogram(audio, sr, n_mels=128, fmax=8000):
    """
    Convert audio waveform to a Mel spectrogram.
    
    Args:
        audio (np.ndarray): Audio signal
        sr (int): Sample rate
        n_mels (int): Number of Mel bands
        fmax (int): Max frequency
    
    Returns:
        np.ndarray: Mel spectrogram (in dB)
    """
    # Compute Mel spectrogram
    S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels, fmax=fmax)

    # Convert to decibels
    S_dB = librosa.power_to_db(S, ref=np.max)

    return S_dB
import numpy as np
import matplotlib.pyplot as plt

def save_mel_spectrogram_rgb(S_dB, out_path, img_height=256, img_width=512):
    """
    Save Mel spectrogram as a 256x512 RGB image.
    """
    plt.figure(figsize=(img_width/100, img_height/100), dpi=100)
    plt.axis('off')
    
    # Use a colorful colormap
    librosa.display.specshow(S_dB, sr=22050, x_axis=None, y_axis=None, fmax=8000, cmap='magma')
    
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
    plt.close()

def augment_audio(audio, sr):
    import librosa
    audio_pitch = librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=2)
    audio_stretch = librosa.effects.time_stretch(audio, rate=1.1)
    return [audio, audio_pitch, audio_stretch]