import time
import wave
from pathlib import Path

import serial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt
import joblib

for name in ["hstage1_model.joblib", "stage1_model.joblib"]:
    m = joblib.load(Path(__file__).resolve().parent / name)
    print("\n", name)
    print("Variant:", m["variant"])
    print("Features:", m["features"])

from scipy import signal
from scipy.stats import kurtosis


# ============================================================
# DIGITAL STETHOSCOPE
# STM32 + MAX4466 + HEART/LUNG REGRESSION DENOISING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PORT = "COM3"
BAUD = 115200

FS = 2000
DURATION = 8
N = FS * DURATION
EXPECTED_BYTES = N * 2

HEART_MODEL_PATH = BASE_DIR / "hstage1_model.joblib"
LUNG_MODEL_PATH = BASE_DIR / "stage1_model.joblib"

WAVELET = "sym15"
WAVELET_MODE = "periodization"
THRESH_MODE = "soft"

MULT_MIN = 0.02
MULT_MAX = 100.0

BASE_FEATURES = [
    "norm_energy",
    "log_noise_variance",
    "log_kurtosis",
    "zcr",
]


# ============================================================
# AUDIO HELPERS
# ============================================================

def rms(x):
    return float(np.sqrt(np.mean(np.square(x))) + 1e-12)


def mad_sigma(coeff):
    return float(np.median(np.abs(coeff)) / 0.6745)


def bandpass(x, low, high):
    sos = signal.butter(
        4,
        [low, high],
        btype="bandpass",
        fs=FS,
        output="sos",
    )
    return signal.sosfiltfilt(sos, x)


def decompose(x, level):
    return pywt.wavedec(
        x,
        WAVELET,
        level=level,
        mode=WAVELET_MODE,
    )


def reconstruct(coeffs, length):
    return pywt.waverec(
        coeffs,
        WAVELET,
        mode=WAVELET_MODE,
    )[:length]


def zero_crossing_rate(coeff):
    signs = np.signbit(coeff).astype(np.int8)
    return float(np.mean(np.abs(np.diff(signs))))


def bayes_multiplier(coeff, sigma):
    # Same BayesShrink-style multiplier feature used in training.
    sigma2 = sigma ** 2
    signal_std = np.sqrt(max(float(np.var(coeff)) - sigma2, 0.0))

    if signal_std == 0:
        lam = float(np.max(np.abs(coeff)))
    else:
        lam = sigma2 / signal_std

    return np.log10(max(lam, 1e-12)) - np.log10(sigma + 1e-20)


# ============================================================
# RECORD 8 SECONDS FROM STM32
# ============================================================

def record_audio():
    raw = bytearray()

    print("\nConnecting to STM32 on", PORT)

    try:
        with serial.Serial(PORT, BAUD, timeout=2) as ser:
            time.sleep(3)
            ser.reset_input_buffer()

            ser.write(b"R")
            ser.flush()

            print("Recording requested.")
            print("Keep the microphone steady for 8 seconds...")

            start = time.time()

            while (
                len(raw) < EXPECTED_BYTES
                and time.time() - start < 25
            ):
                remaining = EXPECTED_BYTES - len(raw)
                chunk = ser.read(min(remaining, 4096))

                if chunk:
                    raw.extend(chunk)

    except serial.SerialException as exc:
        raise RuntimeError(
            f"Cannot open {PORT}. Close Serial Monitor and check USB.\n{exc}"
        ) from exc

    if len(raw) != EXPECTED_BYTES:
        raise RuntimeError(
            f"Incomplete recording: received {len(raw)} of "
            f"{EXPECTED_BYTES} bytes."
        )

    adc = np.frombuffer(raw, dtype="<u2").astype(np.float64)

    # Convert 12-bit ADC counts to volts and remove DC offset.
    voltage = adc * (3.3 / 4095.0)
    audio = voltage - np.mean(voltage)

    print("Received samples:", len(audio))
    print("Duration:", len(audio) / FS, "seconds")
    print("ADC minimum / maximum:", int(adc.min()), int(adc.max()))

    # Scale to the approximate RMS used by the training data.
    # This is amplitude normalization, not microphone calibration.
    audio = audio * (0.1 / rms(audio))

    return audio


# ============================================================
# CREATE MODEL FEATURES FROM THE NOISY RECORDING
# ============================================================

def calculate_features(x, sound_type, feature_names):
    if sound_type == "heart":
        low, high, level = 25.0, 800.0, 4
        bands = ["D4", "D3", "D2", "D1"]
    else:
        low, high, level = 100.0, 900.0, 3
        bands = ["D3", "D2", "D1"]

    filtered = bandpass(x, low, high)
    coeffs = decompose(filtered, level)

    details = coeffs[1:]
    total_energy = sum(
        float(np.sum(c ** 2)) for c in coeffs
    ) + 1e-20

    values = {}

    for band, detail in zip(bands, details):
        sigma = mad_sigma(detail)
        variance = sigma ** 2
        kurt = float(kurtosis(detail, fisher=False))

        values[f"{band}_norm_energy"] = (
            float(np.sum(detail ** 2)) / total_energy
        )
        values[f"{band}_log_noise_variance"] = np.log10(
            variance + 1e-20
        )
        values[f"{band}_log_kurtosis"] = np.log10(
            max(kurt, 1e-12)
        )
        values[f"{band}_zcr"] = zero_crossing_rate(detail)
        values[f"{band}_log_bayes_mult"] = bayes_multiplier(
            detail, sigma
        )

    # Heart-model full features
    if all(f"{b}_norm_energy" in values for b in ["D4", "D3", "D2", "D1"]):
        for a, b in [
            ("D4", "D3"),
            ("D3", "D2"),
            ("D2", "D1"),
            ("D4", "D1"),
        ]:
            values[f"dNV_{a}_{b}"] = (
                values[f"{a}_log_noise_variance"]
                - values[f"{b}_log_noise_variance"]
            )

        values["logE_D4_D3"] = np.log10(
            (values["D4_norm_energy"] + 1e-12)
            / (values["D3_norm_energy"] + 1e-12)
        )

    # Lung-model full features
    if all(f"{b}_norm_energy" in values for b in ["D3", "D2", "D1"]):
        for a, b in [
            ("D3", "D2"),
            ("D2", "D1"),
            ("D3", "D1"),
        ]:
            values[f"dNV_{a}_{b}"] = (
                values[f"{a}_log_noise_variance"]
                - values[f"{b}_log_noise_variance"]
            )

        values["logE_D3_D2"] = np.log10(
            (values["D3_norm_energy"] + 1e-12)
            / (values["D2_norm_energy"] + 1e-12)
        )

        if level == 3:
            values["logE_A3"] = np.log10(
                float(np.sum(coeffs[0] ** 2)) / total_energy + 1e-12
            )
            values["logE_A3_D3"] = (
                values["logE_A3"]
                - np.log10(values["D3_norm_energy"] + 1e-12)
            )

    missing = [name for name in feature_names if name not in values]
    if missing:
        raise ValueError(
            "Missing features: " + ", ".join(missing)
            + ". Check that the selected sound type matches the model."
        )

    return filtered, coeffs, values


# ============================================================
# REGRESSION-BASED WAVELET DENOISING
# ============================================================

def denoise_audio(audio, sound_type, model_path):
    print("\nLoading model:", model_path.name)

    model_data = joblib.load(model_path)

    required_keys = {"models", "features", "feature_set", "variant"}
    if not isinstance(model_data, dict) or not required_keys.issubset(
        model_data.keys()
    ):
        raise ValueError(
            "Unexpected .joblib format. Expected the dictionary saved "
            "by the supplied training script."
        )

    feature_names = model_data["features"]
    variant = model_data["variant"]

    print("Model variant:", variant)
    print("Feature set:", model_data["feature_set"])

    filtered, coeffs, feature_values = calculate_features(
        audio, sound_type, feature_names
    )

    # Build one-row DataFrame in the exact training feature order.
    X = pd.DataFrame(
        [[feature_values[name] for name in feature_names]],
        columns=feature_names,
    )

    models = model_data["models"]

    if sound_type == "heart":
        bands = ["D4", "D3", "D2", "D1"]
    else:
        bands = ["D3", "D2", "D1"]

    denoised_details = []

    for index, band in enumerate(bands):
        if band not in models:
            raise ValueError(f"Saved model has no regressor for {band}.")

        log_multiplier = float(
            np.asarray(models[band].predict(X)).reshape(-1)[0]
        )

        multiplier = float(
            np.clip(10.0 ** log_multiplier, MULT_MIN, MULT_MAX)
        )

        detail = coeffs[index + 1]
        sigma = mad_sigma(detail)
        threshold = multiplier * sigma

        denoised_detail = pywt.threshold(
            detail,
            threshold,
            mode=THRESH_MODE,
        )

        denoised_details.append(denoised_detail)

        print(
            f"{band}: multiplier={multiplier:.4f}, "
            f"threshold={threshold:.6g}"
        )

    # Keep approximation coefficients untouched, as in training.
    result = reconstruct(
        [coeffs[0]] + denoised_details,
        len(audio),
    )

    return filtered, result


# ============================================================
# SAVE WAV FILE
# ============================================================

def save_wav(path, audio):
    peak = float(np.max(np.abs(audio)))

    if peak > 0:
        pcm = np.int16(
            np.clip(audio / peak, -1.0, 1.0) * 32767
        )
    else:
        pcm = np.zeros(len(audio), dtype=np.int16)

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(FS)
        wav.writeframes(pcm.tobytes())

    print("Saved:", path.name)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    print("=" * 50)
    print("       DIGITAL STETHOSCOPE")
    print("=" * 50)

    print("\nSelect recording type:")
    print("1. Heart")
    print("2. Lung")

    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        sound_type = "heart"
        model_path = HEART_MODEL_PATH
    elif choice == "2":
        sound_type = "lung"
        model_path = LUNG_MODEL_PATH
    else:
        print("Invalid choice.")
        return

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Check the model filename in the project folder."
        )

    # Capture audio from the STM32.
    original = record_audio()

    # Save original recording.
    save_wav(
        BASE_DIR / f"{sound_type}_original.wav",
        original,
    )

    # Filter and denoise using the selected regression model.
    filtered, denoised = denoise_audio(
        original,
        sound_type,
        model_path,
    )

    save_wav(
        BASE_DIR / f"{sound_type}_denoised.wav",
        denoised,
    )

    # Plot original, filtered and denoised waveforms.
    t = np.arange(len(original)) / FS

    fig, axes = plt.subplots(3, 1, figsize=(12, 9))

    axes[0].plot(t, original, linewidth=0.7)
    axes[0].set_title("Original STM32 Recording")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True)

    axes[1].plot(t, filtered, linewidth=0.7)
    axes[1].set_title("Butterworth Band-Pass Filtered")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True)

    axes[2].plot(t, denoised, linewidth=0.7)
    axes[2].set_title("Regression-Based Wavelet Denoised")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Amplitude")
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()

    # Compare spectra.
    window = np.hanning(len(original))
    freq = np.fft.rfftfreq(len(original), d=1.0 / FS)

    original_db = 20 * np.log10(
        np.abs(np.fft.rfft(original * window)) + 1e-12
    )
    denoised_db = 20 * np.log10(
        np.abs(np.fft.rfft(denoised * window)) + 1e-12
    )

    plt.figure(figsize=(12, 5))
    plt.plot(freq, original_db, label="Original", alpha=0.8)
    plt.plot(freq, denoised_db, label="Denoised", alpha=0.8)
    plt.title("Original vs Denoised Frequency Spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.xlim(0, FS / 2)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nProcessing complete.")
    print("Selected type:", sound_type.title())
    print("Original and denoised WAV files are saved.")
    print("This is signal denoising, not medical diagnosis.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nERROR:", error)
        input("\nPress Enter to close...")