#!/usr/bin/env python3
"""
Local web dashboard for the digital stethoscope.

Your original script is imported UNCHANGED (save it as digital_stethoscope.py in this folder).
This file only calls its functions (record_audio, denoise_audio, save_wav), grabs what the
script prints, and sends the results to the browser.

Run:   python app.py --port COM3
Open:  http://127.0.0.1:5000   (opens automatically)

pip install flask numpy scipy pandas pywavelets scikit-learn joblib pyserial matplotlib
"""
import argparse
import contextlib
import io
import re
import threading
import time
import traceback
import webbrowser
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from scipy import signal

import digital_stethoscope as st          # <- your original script, untouched

APP_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
busy = threading.Lock()           # only one recording at a time (one serial port)

MODELS = {"heart": st.HEART_MODEL_PATH, "lung": st.LUNG_MODEL_PATH}
AUDIO_NAMES = {f"{k}_{v}.wav" for k in MODELS for v in ("original", "denoised")}


# ---------------------------------------------------------------- helpers
def wave_points(x, buckets=800):
    """Min/max per bucket -> ~1600 points that still show every peak. Returns [[t, y], ...]."""
    edges = np.linspace(0, len(x), buckets + 1).astype(int)
    pts = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = x[a:b]
        for i in sorted((a + int(np.argmin(seg)), a + int(np.argmax(seg)))):
            pts.append([round(i / st.FS, 4), float(x[i])])
    return pts


def spectrum_db(x, bucket=16):
    """Same dB spectrum as the original script (Hann window), thinned for the browser."""
    mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    db = 20 * np.log10(mag + 1e-12)
    f = np.fft.rfftfreq(len(x), d=1.0 / st.FS)
    m = len(db) // bucket * bucket
    db_b = db[:m].reshape(-1, bucket).max(axis=1)
    f_b = f[:m].reshape(-1, bucket).mean(axis=1)
    return [[round(float(a), 2), round(float(b), 2)] for a, b in zip(f_b, db_b)]


def estimate_bpm(x):
    """Rough heart-rate estimate: autocorrelation of the sound envelope (40-180 BPM)."""
    env = np.abs(signal.hilbert(x))
    sos = signal.butter(2, 15, btype="low", fs=st.FS, output="sos")
    env = signal.sosfiltfilt(sos, env)
    q = 10
    env = signal.decimate(env, q)
    fs2 = st.FS / q
    env = env - env.mean()
    ac = signal.correlate(env, env, mode="full")[len(env) - 1:]
    if ac[0] <= 0:
        return None, 0.0
    ac = ac / ac[0]
    lo, hi = int(fs2 * 60 / 180), int(fs2 * 60 / 40)
    seg = ac[lo:hi]
    peaks, _ = signal.find_peaks(seg)
    if len(peaks) == 0:
        return None, 0.0
    k = peaks[np.argmax(seg[peaks])]
    strength = float(seg[k])
    return round(60.0 * fs2 / (k + lo), 1), strength


def assess_quality(adc_min, adc_max):
    if adc_min is None:
        return "unknown", "Could not read the ADC statistics."
    if adc_min <= 0 or adc_max >= 4095:
        return "bad", "ADC is clipping - reduce the preamp gain."
    if adc_max - adc_min < 20:
        return "warn", "Very weak signal - check mic placement and the preamp."
    return "ok", "Signal level looks fine."


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


# ---------------------------------------------------------------- routes
@app.get("/")
def index():
    return send_file(APP_DIR / "index.html")


@app.get("/api/config")
def config():
    return jsonify(duration=st.DURATION, port=st.PORT, fs=st.FS)


@app.get("/audio/<name>")
def audio(name):
    if name not in AUDIO_NAMES:
        abort(404)
    resp = send_from_directory(st.BASE_DIR, name, mimetype="audio/wav")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/api/record")
def record():
    sound_type = (request.get_json(silent=True) or {}).get("type")
    if sound_type not in MODELS:
        return jsonify(error="type must be 'heart' or 'lung'"), 400
    model_path = MODELS[sound_type]
    if not Path(model_path).exists():
        return jsonify(error=f"Model not found: {model_path}"), 500
    if not busy.acquire(blocking=False):
        return jsonify(error="A recording is already in progress."), 409

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):                 # same prints as before, captured
            original = st.record_audio()
            st.save_wav(st.BASE_DIR / f"{sound_type}_original.wav", original)
            filtered, denoised = st.denoise_audio(original, sound_type, model_path)
            st.save_wav(st.BASE_DIR / f"{sound_type}_denoised.wav", denoised)
    except Exception as exc:
        print(buf.getvalue())
        traceback.print_exc()
        return jsonify(error=str(exc)), 500
    finally:
        busy.release()

    log = buf.getvalue()
    print(log)                                                # still shows in the terminal

    m = re.search(r"ADC minimum / maximum:\s*(\d+)\s+(\d+)", log)
    adc_min, adc_max = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    variant = re.search(r"Model variant:\s*(\S+)", log)
    bands = [dict(band=b, multiplier=float(mu), threshold=float(th))
             for b, mu, th in re.findall(
                 r"^(D\d):\s*multiplier=([\d.eE+-]+),\s*threshold=([\d.eE+-]+)", log, re.M)]
    level, msg = assess_quality(adc_min, adc_max)

    bpm, strength = estimate_bpm(denoised) if sound_type == "heart" else (None, 0.0)
    rf, rd = rms(filtered), rms(denoised)
    stamp = int(time.time())

    return jsonify(
        type=sound_type, fs=st.FS, duration=len(original) / st.FS,
        variant=variant.group(1) if variant else "?",
        adc_min=adc_min, adc_max=adc_max,
        quality=dict(level=level, message=msg),
        bands=bands,
        rms=dict(filtered=rf, denoised=rd, removed_pct=round(100 * (1 - (rd / rf) ** 2), 1)),
        bpm=bpm, bpm_strength=round(strength, 2),
        wave=dict(original=wave_points(original), filtered=wave_points(filtered),
                  denoised=wave_points(denoised)),
        spectrum=dict(original=spectrum_db(original), denoised=spectrum_db(denoised)),
        audio=dict(original=f"/audio/{sound_type}_original.wav?t={stamp}",
                   denoised=f"/audio/{sound_type}_denoised.wav?t={stamp}"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port of the STM32, e.g. COM3 (overrides PORT in digital_stethoscope.py)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--web-port", type=int, default=5000)
    args = ap.parse_args()
    if args.port:
        st.PORT = args.port
    url = f"http://{args.host}:{args.web_port}"
    print(f"\nDashboard: {url}   (serial port {st.PORT}) - close Arduino Serial Monitor first")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.web_port, threaded=True, use_reloader=False)
