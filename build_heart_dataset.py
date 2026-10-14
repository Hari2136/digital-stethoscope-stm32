#!/usr/bin/env python3
"""
Build the heart-sound dataset (band-pass + wavelet thresholding for heart extraction).

Changes vs previous version
---------------------------
1. MULTIPLIERS: 300 values = 0 (no thresholding) + 299 geometric values 0.02 .. 100.
   m = 0 makes thresholding identity, so mse_optimal <= mse_unthresholded always.
2. Baseline: band-pass-only output (no wavelet) is scored against the clean heart.
3. Approximation band A4 test: A4 untouched / A4 soft-thresholded (best multiplier)
   / A4 zeroed, all with the optimal D4..D1 lambdas.
4. Features log_kurtosis, log_noise_variance added.
5. New file_metrics.csv (time-domain MSE per noisy file for every variant) and a
   printed summary (edge hits, % rows where m = 0 wins, median MSE reduction).

All "optimal"/"best" numbers use the clean heart, so they are ORACLE upper bounds.

Leakage: split on `parent_id` (patient number), never on individual rows.

Requirements: pip install numpy scipy pandas soundfile pywavelets
"""

import argparse
import math
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import soundfile as sf
from scipy import signal
from scipy.stats import kurtosis

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
FS = 2000
HLR_DB = [20, 10, 5, 0, -5]
SNR_DB = [20, 10, 5, 0, -5]
TARGET_HEART_RMS = 0.1

BP_LOW, BP_HIGH, BP_ORDER = 25.0, 800.0, 4
BANDPASS_TARGET = True

WAVELET = "sym15"
LEVEL = 4
WAVELET_MODE = "periodization"
THRESH_MODE = "soft"

# 300 multipliers: 0 (= no thresholding) + 299 geometric from 0.02 to 100 (~2.9 % steps).
# Floor 0.02 is 5x below the old 0.1 edge; ceiling 100 is 5x above the old 20 edge.
N_MULTIPLIERS = 300
MULT_MIN, MULT_MAX = 0.02, 100.0
MULTIPLIERS = np.concatenate([[0.0], np.geomspace(MULT_MIN, MULT_MAX, N_MULTIPLIERS - 1)])

SEED = 42
SUBBAND_NAMES = ["D4", "D3", "D2", "D1"]   # low -> high frequency
# A4 (0-62 Hz, 25-62 Hz after band-pass) is tested separately.


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def load_resampled(path, fs=FS):
    data, sr = sf.read(str(path), always_2d=True)
    x = data.mean(axis=1)
    if sr != fs:
        g = math.gcd(int(sr), int(fs))
        x = signal.resample_poly(x, fs // g, int(sr) // g)
    return x.astype(np.float64)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))) + 1e-12)


def bandpass(x):
    sos = signal.butter(BP_ORDER, [BP_LOW, BP_HIGH], btype="band", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x)


def make_lung_mix(h, l, hlr_db):
    gain = rms(h) / (rms(l) * 10 ** (hlr_db / 20))
    return h + gain * l, gain


def add_noise(mix, noise_files, noise_bank, snr_db, rng):
    name = noise_files[rng.integers(len(noise_files))]
    noise = noise_bank[name]
    offset = int(rng.integers(len(noise)))
    idx = (offset + np.arange(len(mix))) % len(noise)
    seg = noise[idx]
    gain = rms(mix) / (rms(seg) * 10 ** (snr_db / 20))
    return mix + gain * seg, gain, name, offset / FS


def decompose(x):
    # [cA4, cD4, cD3, cD2, cD1]
    return pywt.wavedec(x, WAVELET, level=LEVEL, mode=WAVELET_MODE)


def reconstruct(coeffs, n):
    return pywt.waverec(coeffs, WAVELET, mode=WAVELET_MODE)[:n]


def zero_crossing_rate(c):
    s = np.signbit(c).astype(np.int8)
    return float(np.mean(np.abs(np.diff(s))))


def mad_sigma(c):
    return float(np.median(np.abs(c)) / 0.6745)


def multiplier_search(d_noisy, d_heart, sigma):
    """
    lambda = m * sigma for every m in MULTIPLIERS; keep the m with the lowest
    squared error vs the clean heart coefficients.
    Returns (best_multiplier, best_lambda, best_mse, mse_without_threshold).
    """
    errs = np.empty(len(MULTIPLIERS))
    for i, m in enumerate(MULTIPLIERS):
        out = pywt.threshold(d_noisy, m * sigma, THRESH_MODE)
        errs[i] = np.mean((out - d_heart) ** 2)
    k = int(np.argmin(errs))
    mse_none = float(np.mean((d_noisy - d_heart) ** 2))
    return float(MULTIPLIERS[k]), float(MULTIPLIERS[k] * sigma), float(errs[k]), mse_none


def bayes_shrink_lambda(d, sigma2):
    sx = math.sqrt(max(float(np.var(d)) - sigma2, 0.0))
    return float(np.max(np.abs(d))) if sx == 0 else sigma2 / sx


def patient_rng(pid, li, ni):
    key = zlib.crc32(pid.encode()) & 0xFFFFFFFF
    return np.random.default_rng([SEED, key, li, ni])


def time_mse(y, target):
    return float(np.mean((y - target) ** 2))


def print_summary(params_df, metrics_df):
    print("\n=== Multiplier grid diagnostics (per subband) ===")
    for name in SUBBAND_NAMES:
        s = params_df[params_df.subband == name]
        bm = s.best_multiplier
        print(f"{name}: median m={bm.median():.3f} | m=0 wins {np.mean(bm == 0):.1%} | "
              f"at floor {MULT_MIN} {np.mean(np.isclose(bm, MULT_MIN)):.1%} | "
              f"at ceiling {MULT_MAX} {np.mean(np.isclose(bm, MULT_MAX)):.1%} | "
              f"worse than no threshold {np.mean(s.mse_optimal > s.mse_unthresholded * (1 + 1e-9)):.1%}")

    print("\n=== Median MSE reduction vs band-pass-only baseline (time domain, vs clean heart) ===")
    base = metrics_df["mse_bandpass_only"]
    for col in ["mse_wavelet_bayes", "mse_wavelet_oracle",
                "mse_oracle_a4_thresh", "mse_oracle_a4_zero"]:
        red = 1.0 - metrics_df[col] / base
        print(f"{col:24s}: median {red.median():+.1%} | files better than baseline {np.mean(red > 0):.1%}")

    print("\n=== Same, by lung level (hlr_db) ===")
    tmp = metrics_df.copy()
    for col in ["mse_wavelet_bayes", "mse_wavelet_oracle", "mse_oracle_a4_thresh"]:
        tmp[col] = 1.0 - tmp[col] / tmp["mse_bandpass_only"]
    print(tmp.groupby("hlr_db")[["mse_wavelet_bayes", "mse_wavelet_oracle",
                                  "mse_oracle_a4_thresh"]].median().round(3).to_string())


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix-dir", default="/home/zagreus/dsp final/data stuff/Mix/Mix/")
    ap.add_argument("--noise-dir", default="/home/zagreus/dsp final/data stuff/ambient noise/OHALLWAY/")
    ap.add_argument("--out-dir", default="heart_dataset_out")
    ap.add_argument("--audio-only", action="store_true",
                    help="rewrite the WAVs and audio_manifest.csv only; skip the lambda search "
                         "and leave subband_parameters.csv / file_metrics.csv untouched")
    args = ap.parse_args()

    mix_dir, noise_dir, out = Path(args.mix_dir), Path(args.noise_dir), Path(args.out_dir)
    (out / "audio" / "mix").mkdir(parents=True, exist_ok=True)
    (out / "audio" / "noisy").mkdir(parents=True, exist_ok=True)

    exts = {".wav", ".flac", ".ogg"}
    noise_paths = sorted(p for p in noise_dir.iterdir() if p.suffix.lower() in exts)
    if not noise_paths:
        raise SystemExit(f"No noise audio found in {noise_dir}")
    noise_bank = {p.name: load_resampled(p) for p in noise_paths}
    noise_files = list(noise_bank.keys())
    print(f"Loaded {len(noise_files)} noise files (resampled to {FS} Hz)")

    heart, lung = {}, {}
    for p in mix_dir.iterdir():
        m = re.fullmatch(r"([HL])(\d+)", p.stem, flags=re.IGNORECASE)
        if not m or p.suffix.lower() not in exts:
            continue
        (heart if m.group(1).upper() == "H" else lung)[m.group(2)] = p
    ids = sorted(set(heart) & set(lung))
    for missing in sorted(set(heart) ^ set(lung)):
        print(f"WARNING: no matching heart/lung pair for number {missing}, skipped")
    print(f"{len(ids)} heart/lung pairs found")
    print(f"Multiplier grid: {len(MULTIPLIERS)} values, 0 + [{MULT_MIN}, {MULT_MAX}]")

    manifest, params, file_metrics = [], [], []

    for n, pid in enumerate(ids, 1):
        h = load_resampled(heart[pid])
        l = load_resampled(lung[pid])
        if len(h) != len(l):
            print(f"  note {pid}: heart/lung length differ ({len(h)} vs {len(l)}), trimming")
        L = min(len(h), len(l))
        h, l = h[:L], l[:L]
        if TARGET_HEART_RMS:
            s = TARGET_HEART_RMS / rms(h)
            h, l = h * s, l * s

        heart_target = bandpass(h) if BANDPASS_TARGET else h
        heart_coeffs = decompose(heart_target)

        for li, hlr in enumerate(HLR_DB):
            mix, lung_gain = make_lung_mix(h, l, hlr)
            mix_id = f"{pid}_L{li + 1}"
            mix_path = out / "audio" / "mix" / f"{mix_id}.wav"
            sf.write(str(mix_path), mix.astype(np.float32), FS, subtype="FLOAT")
            manifest.append(dict(
                audio_id=mix_id, audio_type="clean_mix", parent_id=pid,
                heart_file=heart[pid].name, lung_file=lung[pid].name,
                mix_id=mix_id, lung_level_idx=li + 1, hlr_db=hlr, lung_gain=lung_gain,
                noise_level_idx=0, snr_db=np.nan, noise_gain=0.0,
                noise_file="", noise_offset_s=np.nan, path=str(mix_path)))

            for ni, snr in enumerate(SNR_DB):
                rng = patient_rng(pid, li, ni)
                noisy, ngain, nname, noff = add_noise(mix, noise_files, noise_bank, snr, rng)
                audio_id = f"{mix_id}_N{ni + 1}"
                path = out / "audio" / "noisy" / f"{audio_id}.wav"
                sf.write(str(path), noisy.astype(np.float32), FS, subtype="FLOAT")
                manifest.append(dict(
                    audio_id=audio_id, audio_type="noisy_mix", parent_id=pid,
                    heart_file=heart[pid].name, lung_file=lung[pid].name,
                    mix_id=mix_id, lung_level_idx=li + 1, hlr_db=hlr, lung_gain=lung_gain,
                    noise_level_idx=ni + 1, snr_db=snr, noise_gain=ngain,
                    noise_file=nname, noise_offset_s=noff, path=str(path)))

                if args.audio_only:
                    continue

                # ---- band-pass + decomposition ----
                noisy_bp = bandpass(noisy)
                coeffs = decompose(noisy_bp)
                total_energy = sum(float(np.sum(c ** 2)) for c in coeffs) + 1e-20

                d_oracle, d_bayes = [], []
                for j, name in enumerate(SUBBAND_NAMES):
                    d = coeffs[j + 1]
                    dh = heart_coeffs[j + 1]
                    sigma = mad_sigma(d)
                    best_mult, lam, mse_best, mse_none = multiplier_search(d, dh, sigma)
                    bayes_lam = bayes_shrink_lambda(d, sigma ** 2)
                    d_oracle.append(pywt.threshold(d, lam, THRESH_MODE))
                    d_bayes.append(pywt.threshold(d, bayes_lam, THRESH_MODE))
                    params.append(dict(
                        audio_id=audio_id, parent_id=pid, mix_id=mix_id,
                        lung_level_idx=li + 1, hlr_db=hlr,
                        noise_level_idx=ni + 1, snr_db=snr,
                        subband=name, subband_idx=j + 1,
                        norm_energy=float(np.sum(d ** 2)) / total_energy,
                        noise_variance=sigma ** 2,
                        log_noise_variance=math.log10(sigma ** 2 + 1e-20),
                        kurtosis=float(kurtosis(d, fisher=False)),
                        log_kurtosis=math.log10(float(kurtosis(d, fisher=False)) + 1e-12),
                        zcr=zero_crossing_rate(d),
                        best_multiplier=best_mult,
                        optimal_lambda=lam,
                        bayes_lambda=bayes_lam,
                        mse_unthresholded=mse_none,
                        mse_optimal=mse_best))

                # ---- approximation band A4 test (oracle multiplier) ----
                cA, cA_h = coeffs[0], heart_coeffs[0]
                a4_mult, a4_lam, a4_mse_best, a4_mse_none = multiplier_search(cA, cA_h, mad_sigma(cA))
                cA_thr = pywt.threshold(cA, a4_lam, THRESH_MODE)

                # ---- time-domain evaluation vs clean heart ----
                y_wavelet_oracle = reconstruct([cA] + d_oracle, L)
                file_metrics.append(dict(
                    audio_id=audio_id, parent_id=pid, hlr_db=hlr, snr_db=snr,
                    mse_noisy_raw=time_mse(noisy, heart_target),
                    mse_bandpass_only=time_mse(noisy_bp, heart_target),
                    mse_wavelet_bayes=time_mse(reconstruct([cA] + d_bayes, L), heart_target),
                    mse_wavelet_oracle=time_mse(y_wavelet_oracle, heart_target),
                    mse_oracle_a4_thresh=time_mse(reconstruct([cA_thr] + d_oracle, L), heart_target),
                    mse_oracle_a4_zero=time_mse(reconstruct([np.zeros_like(cA)] + d_oracle, L), heart_target),
                    a4_best_multiplier=a4_mult,
                    a4_norm_energy=float(np.sum(cA ** 2)) / total_energy))

        print(f"[{n}/{len(ids)}] patient {pid} done")

    if args.audio_only:
        pd.DataFrame(manifest).to_csv(out / "audio_manifest.csv", index=False)
        print(f"\nAudio-only: rewrote WAVs as 32-bit float and {out / 'audio_manifest.csv'}; "
              "other CSVs left untouched.")
        return

    manifest_df, params_df, metrics_df = map(pd.DataFrame, (manifest, params, file_metrics))
    manifest_df.to_csv(out / "audio_manifest.csv", index=False)
    params_df.to_csv(out / "subband_parameters.csv", index=False)
    metrics_df.to_csv(out / "file_metrics.csv", index=False)
    print(f"\nWrote {out / 'audio_manifest.csv'} ({len(manifest_df)} rows)")
    print(f"Wrote {out / 'subband_parameters.csv'} ({len(params_df)} rows)")
    print(f"Wrote {out / 'file_metrics.csv'} ({len(metrics_df)} rows)")

    print_summary(params_df, metrics_df)
    print("\nSplit train/test on `parent_id` to avoid leakage.")


if __name__ == "__main__":
    main()