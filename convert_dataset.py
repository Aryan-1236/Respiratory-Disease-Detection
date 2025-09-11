import os
import glob
from preprocess import load_and_normalize_audio, audio_to_mel_spectrogram, save_mel_spectrogram_rgb, augment_audio

INPUT_DIR = "data/train"
OUTPUT_DIR = "data_spectrograms"
MINORITY_CLASSES = ['Laryngozele']

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Specify minority classes to augment
MINORITY_CLASSES = ['Laryngozele']

# Loop through classes
for class_dir in os.listdir(INPUT_DIR):
    input_class_path = os.path.join(INPUT_DIR, class_dir)
    output_class_path = os.path.join(OUTPUT_DIR, class_dir)
    os.makedirs(output_class_path, exist_ok=True)

    wav_files = glob.glob(os.path.join(input_class_path, "*.wav"))
    print(f"Processing {len(wav_files)} files in {class_dir}...")

    for wav_path in wav_files:
        try:
            audio, sr = load_and_normalize_audio(wav_path)
            S_dB = audio_to_mel_spectrogram(audio, sr)
            filename = os.path.splitext(os.path.basename(wav_path))[0] + ".png"
            out_path = os.path.join(output_class_path, filename)
            save_mel_spectrogram_rgb(S_dB, out_path)

            # Augment minority classes
            if class_dir in MINORITY_CLASSES:
                augmented_audios = augment_audio(audio, sr)
                for i, aug_audio in enumerate(augmented_audios[1:], start=1):  # skip original
                    S_dB_aug = audio_to_mel_spectrogram(aug_audio, sr)
                    out_path_aug = os.path.join(output_class_path, f"{filename.split('.')[0]}_aug{i}.png")
                    save_mel_spectrogram_rgb(S_dB_aug, out_path_aug)

        except Exception as e:
            print(f"❌ Failed on {wav_path}: {e}")