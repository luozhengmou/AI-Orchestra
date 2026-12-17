#!/usr/bin/env python3
"""C03: align known-string acoustic pitch with actual simulated bow velocity.

Dependencies: numpy scipy.
Run: python c03_extract_and_build.py --wav sound_player.wav --log c01_holdout_fixed_log.csv
The 8–16 s segment intentionally matches C01 holdout / C02.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

NOTES = np.array(["G2", "D3", "A3"])
FREQS = np.array([97.9989, 146.8324, 220.0])
DT = 0.016
START, END = 8., 16.
WINDOW_SECONDS = 0.096
SWITCH_PENALTY = 1.2


def extract_motion(path):
    log = np.genfromtxt(path, delimiter=",", names=True)
    t = log["time"]
    assert np.all(np.diff(t) > 0), "Non-monotonic log timestamps"
    pos = np.column_stack([log["actual_" + axis] for axis in "xyz"])
    tip = np.column_stack([log["actual_tip_" + axis] for axis in "xyz"])
    u = tip - pos
    lengths = np.linalg.norm(u, axis=1, keepdims=True)
    assert (lengths > 1e-6).all(), "Invalid bow orientation"
    u /= lengths
    vel = np.sum(np.gradient(pos, t, axis=0) * u, axis=1)
    mask = (t > START + 1e-8) & (t <= END + 1e-8)
    ts, v = t[mask], vel[mask]
    assert len(ts) == 500 and np.allclose(np.diff(ts), DT)
    assert np.isfinite(v).all()
    return ts, v


def extract_acoustics(path, t):
    sample_rate, raw = wavfile.read(path)
    if np.issubdtype(raw.dtype, np.integer):
        if raw.dtype == np.uint8:
            audio = (raw.astype(float) - 128) / 128
        else:
            audio = raw.astype(float) / max(-np.iinfo(raw.dtype).min, np.iinfo(raw.dtype).max)
    else:
        audio = raw.astype(float)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert len(audio) / sample_rate >= t[-1] + WINDOW_SECONDS / 2, "Audio too short"
    # Dataset is 44.1 kHz. Speech/audio model is not required: use spectra.
    audio = resample_poly(audio, 1, 4)
    sr = sample_rate / 4
    length = round(sr * WINDOW_SECONDS)
    nfft = 8192
    freq = np.fft.rfftfreq(nfft, 1/sr)
    win = np.hanning(length)
    band = (freq >= 65) & (freq <= 3300)
    templates = []
    for expected in FREQS:
        masks = []
        for test in expected * np.linspace(.98, 1.02, 17):
            harmonic = np.rint(freq / test)
            masks.append((harmonic >= 1) & (harmonic <= 15) &
                         (np.abs(freq - harmonic * test) <= np.maximum(10, harmonic * test * .007)))
        templates.append(np.array(masks))
    scores = np.empty((len(t), 3))
    rms = np.empty(len(t))
    for i, tt in enumerate(t):
        center = round(tt * sr)
        left = center - length // 2
        z = audio[left:left + length]
        assert len(z) == length
        rms[i] = np.sqrt(np.mean(z*z))
        power = np.abs(np.fft.rfft(z * win, nfft))**2
        energy = np.sum(power[band]) + 1e-15
        for j, masks in enumerate(templates):
            scores[i, j] = max(np.sum(power[mask]) for mask in masks) / energy

    # Continuity prior: reduces brief octave/harmonic confusions at transitions.
    emission = np.log(scores + 1e-5)
    cost = SWITCH_PENALTY * (1 - np.eye(len(NOTES)))
    dp = np.empty_like(emission)
    back = np.zeros_like(emission, dtype=int)
    dp[0] = emission[0]
    for i in range(1, len(t)):
        candidates = dp[i-1,:,None] - cost
        back[i] = np.argmax(candidates, axis=0)
        dp[i] = emission[i] + np.max(candidates, axis=0)
    labels = np.zeros(len(t), dtype=int)
    labels[-1] = np.argmax(dp[-1])
    for i in range(len(t)-1, 0, -1):
        labels[i-1] = back[i, labels[i]]
    # No silent frames in the chosen segment; keep flag explicit and conservative.
    voiced = rms >= .008
    sorted_scores = np.sort(scores, axis=1)
    margins = sorted_scores[:, -1] - sorted_scores[:, -2]
    return labels, rms, scores, margins, voiced, sample_rate, len(raw)/sample_rate


def array_text(x, fmt):
    values = [fmt(v) for v in x]
    return "\n".join("    " + ", ".join(values[i:i+10]) +
                     ("," if i+10 < len(values) else "") for i in range(0, len(values), 10))


def write_chuck(path, hz, speed, voiced):
    path.write_text("""// AI Orchestra C03: source pitch + actual C01 robot axial bow speed.
// Input interval 8–16 s; 500 frames, 16 ms/frame.
// Pressure and bow position still fixed; normalized speed drives excitation.
// Source pitch is a constrained open-string classification, not an exact transcription.
// Run: chuck --silent c03_melody.ck
Bowed bow => Gain level => WvOut recorder => blackhole;
"c03_melody.wav" => recorder.wavFilename;
0.50 => bow.bowPressure;
0.18 => bow.bowPosition;
0.0 => bow.vibratoGain;
0.65 => level.gain;

[
""" + array_text(hz, lambda x: f"{x:.4f}") + """
] @=> float pitchHz[];
[
""" + array_text(speed, lambda x: f"{x:.6f}") + """
] @=> float speedMps[];
[
""" + array_text(voiced, lambda x: str(int(x))) + """
] @=> int voiced[];

0.0 => float lastPitch;
for (0 => int i; i < pitchHz.size(); i++)
{
    if (pitchHz[i] != lastPitch)
    {
        pitchHz[i] => bow.freq;
        pitchHz[i] => lastPitch;
    }
    Math.fabs(speedMps[i]) / 0.60 => float drive;
    if (drive > 1.0) 1.0 => drive;
    if (voiced[i] == 0 || drive < 0.025)
        0.8 => bow.stopBowing;
    else
        (0.85 * drive) => bow.startBowing;
    16::ms => now;
}
0.8 => bow.stopBowing;
500::ms => now;
recorder.closeFile();
<<< "Wrote c03_melody.wav (8.5 seconds)" >>>;
""", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav", default="sound_player.wav")
    p.add_argument("--log", default="c01_holdout_fixed_log.csv")
    p.add_argument("--out", default=".")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t, v = extract_motion(a.log)
    labels, rms, scores, margin, voiced, sr, duration = extract_acoustics(a.wav, t)
    hz = FREQS[labels]
    with (out / "c03_performance_8s.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame","playback_start_s","source_sample_time_s","note","nominal_pitch_hz",
                         "robot_bow_axial_speed_mps","source_rms","voiced","bow_pressure_model_assumed",
                         "bow_position_model_assumed","score_g2","score_d3","score_a3","score_top_margin"])
        for i in range(len(t)):
            writer.writerow([i, f"{i*DT:.3f}",f"{t[i]:.3f}",NOTES[labels[i]],f"{hz[i]:.4f}",
                             f"{v[i]:.6f}",f"{rms[i]:.6f}",int(voiced[i]),"0.50","0.18",
                             *[f"{x:.5f}" for x in scores[i]],f"{margin[i]:.5f}"])
    write_chuck(out / "c03_melody.ck", hz, v, voiced)
    print(f"Source {duration:.6f} s at {sr} Hz, {len(t)} frames; voiced {int(voiced.sum())}")
    print("Frame labels:", dict(zip(NOTES, np.bincount(labels, minlength=3))))
    print(f"Frames with raw template margin under 0.10: {int((margin<.10).sum())}; continuity-adjusted: {int((labels != scores.argmax(axis=1)).sum())}")
    start = 0
    for i in range(1, len(t)+1):
        if i == len(t) or labels[i] != labels[start]:
            print(f"{START+start*DT:.3f}-{START+i*DT:.3f} s: {NOTES[labels[start]]}")
            start = i


if __name__ == "__main__":
    main()
