# Adaptive Wavelet-Regression Based Electronic Auscultation System

An electronic auscultation hardware-software system designed for capturing, filtering, and denoising physiological **Heart (Phonocardiogram / PCG)** and **Lung (Pulmonary)** sounds. 

This project pairs a low-cost embedded acquisition unit (**STM32 Black Pill + MAX4466 Microphone Preamp + Medical-Grade Stethoscope**) with an adaptive **Gradient Boosting Wavelet-Regression (`gbm_full`)** pipeline and a local **Flask + Chart.js Web Dashboard**. Instead of relying on static image-derived wavelet thresholding rules like BayesShrink, our system predicts optimal per-subband threshold multipliers directly from noisy signal statistics.

---

## Key Features

* **8-Second Batch Hardware Acquisition:** Captures 12-bit ADC audio samples (0–4095 counts, 3.3V reference) at a sampling rate of `2000 Hz` (`16,000 samples` / `32,000 bytes`) over USB Serial (`115200 baud`).
* **Dual Auscultation Modes (Heart & Lung):**
  * **Heart Mode:** 4th-order Butterworth Band-Pass filter (`25–800 Hz`) + 4-level `sym15` Discrete Wavelet Transform (`A4, D4, D3, D2, D1`).
  * **Lung Mode:** 4th-order Butterworth Band-Pass filter (`100–900 Hz`) + 3-level `sym15` Discrete Wavelet Transform (`A3, D3, D2, D1`).
* **Adaptive ML Wavelet Thresholding:** Uses trained `HistGradientBoostingRegressor` models (`hstage1_model.joblib` for Heart, `stage1_model.joblib` for Lung) to predict the optimal threshold multiplier `m` in `[0.02, 100.0]` for each detail subband (`λ = m × σ_MAD`), while preserving the low-frequency approximation band (`A4`/`A3`).
* **Interactive Web Dashboard:**
  * Dark mode and Light ("Paper") theme toggle with dynamic Coral (Heart) and Teal (Lung) accents.
  * Automated **Signal Quality Assessment** (flags ADC clipping at `≤ 0` or `≥ 4095` and weak signal spans `< 20` counts).
  * **Heart Rate (BPM) Estimation** via Hilbert envelope autocorrelation (40–180 BPM) with rhythm strength scoring.
  * **Subband Threshold Inspector** table showing predicted multipliers and thresholds per wavelet band.
  * Interactive **Time-Domain Waveforms** (Original, Band-Pass Filtered, and Wavelet Denoised) and **Hanning-Windowed FFT Frequency Spectra** (dB).
  * In-browser **WAV Audio Playback** and one-click download for both Original and Denoised recordings.

---

## Hardware Architecture

| Component | Role / Specification |
| :--- | :--- |
| **STM32F411 "Black Pill"** | Microcontroller unit; samples analog audio via 12-bit ADC at `2000 Hz` upon receiving serial `'R'` trigger. |
| **MAX4466 Module** | Electret microphone pre-amplifier with adjustable potentiometer gain. |
| **Medical-Grade Stethoscope** | Acoustic chestpiece coupled to the microphone to capture body-surface vibrations. |
| **Host PC / Laptop** | Connects via USB-Serial (`COM` port) to run the Python DSP/ML pipeline and Flask web interface. |

---

## Repository Structure

```text
├── app.py                        # Flask web server & REST API for the browser dashboard
├── index.html                    # Frontend UI (Chart.js visualizations, audio players, metrics)
├── digital_stethoscope.py        # Core CLI script: STM32 serial recording, feature extraction & denoising
├── hstage1_model.joblib          # Pre-trained HistGradientBoostingRegressor model for Heart (D4..D1)
├── stage1_model.joblib           # Pre-trained HistGradientBoostingRegressor model for Lung (D3..D1)
├── build_heart_dataset.py        # Dataset builder for Heart + Lung + OHALLWAY ambient noise mixes
├── build_lung_dataset.py         # Dataset builder for Lung + Heart + OHALLWAY ambient noise mixes
├── train_stage1_d1_d4.py         # Out-of-fold (GroupKFold) training & evaluation script for Heart model
└── stage1_lung_multiplier.py     # Out-of-fold (GroupKFold) training & evaluation script for Lung model
```

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Install Python Dependencies
Make sure you have Python 3.8+ installed, then run:
```bash
pip install flask numpy scipy pandas pywavelets scikit-learn joblib pyserial matplotlib soundfile
```

---

## Usage

### Option A: Launch the Web Dashboard (Recommended)
1. Connect your **STM32 Black Pill** to your computer via USB.
2. Note the serial port (e.g., `COM3` on Windows or `/dev/ttyACM0` on Linux). Make sure the Arduino Serial Monitor is **closed**.
3. Run the Flask application:
   ```bash
   python app.py --port COM3
   ```
4. Your browser will automatically open `[http://127.0.0.1:5000](http://127.0.0.1:5000)`.
5. Select **Heart** or **Lung**, click **Record**, and hold the stethoscope chestpiece steady for **8 seconds**.

### Option B: Run the Command-Line Script
If you prefer to run the standalone script with Matplotlib pop-up plots:
1. Update the `PORT = "COM3"` variable inside `digital_stethoscope.py` if needed.
2. Run:
   ```bash
   python digital_stethoscope.py
   ```
3. Enter `1` for Heart or `2` for Lung when prompted. The script will record 8 seconds of audio, save `*_original.wav` and `*_denoised.wav`, and display the waveform and spectrum plots.

---

## Machine Learning Pipeline & Dataset Generation

To prevent data leakage, all models are trained and evaluated using **5-fold Patient-Grouped Cross-Validation (`GroupKFold` on `parent_id`)** on realistic acoustic mixtures combining clean heart/lung recordings at 5 Heart-to-Lung Ratios (`HLR_DB`) and real-world hospital hallway noise (`OHALLWAY`) at 5 Signal-to-Noise Ratios (`SNR_DB`).

### Extracted Subband Features (`full` feature set)
* **Per-Subband Base Features:** Normalized Energy (`norm_energy`), Log Noise Variance (`log_noise_variance` via MAD estimator `σ_MAD = median(|c|) / 0.6745`), Log Kurtosis (`log_kurtosis`), and Zero-Crossing Rate (`zcr`).
* **Inter-Band & Prior Features:** Pairwise log noise variance differences (`dNV_*`), subband energy ratios (`logE_D4_D3`, `logE_D3_D2`, `logE_A3`, `logE_A3_D3`), and the Log BayesShrink multiplier (`log_bayes_mult`).

### Rebuilding Datasets & Retraining Models (Optional)
```bash
# 1. Build Heart Dataset & Train Heart Model
python build_heart_dataset.py --mix-dir path/to/Mix --noise-dir path/to/OHALLWAY --out-dir heart_dataset_out
python train_stage1_d1_d4.py --data-dir heart_dataset_out --mix-dir path/to/Mix

# 2. Build Lung Dataset & Train Lung Model
python build_lung_dataset.py --mix-dir path/to/Mix --noise-dir path/to/OHALLWAY --out-dir lung_dataset_out
python stage1_lung_multiplier.py --data-dir lung_dataset_out --mix-dir path/to/Mix
```

---

## Team Members
* **Gokul Sooraj**
* **Harikrishnan V**
* **Harinand K**
* **Joshua Joseph**

---

## References
1. Lubaib, P., et al. (2023). *"Development of an Efficient Cardiac Auscultation System Using Proper Denoising Techniques,"* IEEE 3rd International Conference on Advances in Electrical, Computing, Communication and Sustainable Technologies (ICAECT), pp. 1–8.
2. Mukherjee, A., Banerjee, R., & Ghose, A. (2023). *"A Novel U-Net Architecture for Denoising of Real-World Noise Corrupted Phonocardiogram Signal,"* ACM DSHealth '23 (KDD Workshop), arXiv:2310.00216.

> **Disclaimer:** *This system is developed as an academic engineering project for physiological signal denoising and educational visualization. It is not intended for clinical medical diagnosis.*
