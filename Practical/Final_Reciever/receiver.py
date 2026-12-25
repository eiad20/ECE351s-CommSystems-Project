import argparse
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from receiver_plots import (
    plot_stage2_preconditioning,
    plot_stage3_sync,
    plot_stage4_bit_zoom,
    plot_stage4_correlator_energies,
    plot_stage5_decoding,
)


def record_live_wav(out_path: Path, duration_sec: int, fs: int = 44100) -> Path:
    if shutil.which("arecord") is None:
        raise RuntimeError("'arecord' not found. Install alsa-utils or use file mode.")

    print(f"\nRecording {duration_sec} s at {fs} Hz (16-bit PCM mono) -> {out_path}")
    print("Start/let the ESP32 transmit now (Ctrl+C to abort)...")
    subprocess.run(
        [
            "arecord",
            "-f", "S16_LE",
            "-r", str(fs),
            "-c", "1",
            "-d", str(duration_sec),
            str(out_path),
        ],
        check=True,
    )
    print(f"Saved recording to {out_path}\n")
    return out_path


def select_audio_source() -> Path:
    parser = argparse.ArgumentParser(description="Acoustic FSK Receiver (live arecord or .wav file)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="Record live from microphone via arecord")
    group.add_argument("--file", type=str, help="Path to an existing 16-bit PCM .wav file")
    parser.add_argument("-d", "--duration", type=int, default=15, help="Live recording duration in seconds (default: 15)")
    parser.add_argument("-o", "--output", type=str, default="live_recording.wav", help="Output path for live recording (default: live_recording.wav)")
    args = parser.parse_args()

    if args.live:
        return record_live_wav(Path(args.output), args.duration)

    if args.file:
        wav_path = Path(args.file)
        if not wav_path.is_file():
            sys.exit(f"Error: WAV file not found: {wav_path}")
        return wav_path

    # Interactive terminal menu when no flags are provided
    print("=== Acoustic FSK Receiver ===")
    print("  [1] Live microphone recording (via arecord)")
    print("  [2] Load existing .wav file")
    choice = input("Choose option [1/2]: ").strip()

    if choice == "1":
        dur_in = input(f"Recording duration in seconds [{args.duration}]: ").strip()
        duration = int(dur_in) if dur_in else args.duration
        out_in = input(f"Save recording as [{args.output}]: ").strip()
        out_path = Path(out_in) if out_in else Path(args.output)
        input("Press Enter to start recording...")
        return record_live_wav(out_path, duration)

    if choice == "2":
        wavs = sorted(Path(".").glob("*.wav"))
        if wavs:
            print("WAV files in current folder:", ", ".join(w.name for w in wavs))
        default_wav = "3m_no_noise.wav"
        file_in = input(f"Enter .wav file path [{default_wav}]: ").strip().strip("'\"")
        wav_path = Path(file_in) if file_in else Path(default_wav)
        if not wav_path.is_file():
            sys.exit(f"Error: WAV file not found: {wav_path}")
        return wav_path

    sys.exit("Invalid choice. Please run again and select 1 or 2.")


# Pre-Conditioning (Mono, DC Removal, Normalize)

wav_path = select_audio_source()
fs, raw_audio = wavfile.read(wav_path)

print(f"Sampling Rate (fs): {fs} Hz")
print(f"Sample Data Type: {raw_audio.dtype}")
print(f"Array Shape: {raw_audio.shape}")

audio_scaled = raw_audio.astype(np.float64) / 32768.0
audio_mono = audio_scaled.mean(axis=1) if audio_scaled.ndim == 2 else audio_scaled
dc_offset = np.mean(audio_mono)
r = audio_mono - dc_offset

# Parameters
Rb = 50                     # Chosen so fs / Rb is an exact integer
f0 = 1250.0
f1 = 2000.0
N_samples = len(r)
Ts = 1.0 / fs
t = np.arange(N_samples) * Ts
samples_per_bit_L = int(round(fs / Rb))
duration_sec = N_samples / fs

print(f"1. Shape & Duration : shape={r.shape}, ndim={r.ndim}, duration={duration_sec:.2f} s")
new_mean = np.mean(r)
print(f"2. Zero-Mean Check  : mean(r) = {new_mean:.2e} (removed DC = {dc_offset:.5f})")
peak_amp = np.max(np.abs(r))
print(f"3. Peak Amplitude   : max(|r|) = {peak_amp:.4f}")

# Stage 2 Plotting
plot_stage2_preconditioning(t, r, Ts, f0, f1)


# Synchronization (Tone Energy + Sync Correlation)
# 1-Bit Tone Energy Helper
m = np.arange(samples_per_bit_L)

cos0 = np.cos(2.0 * np.pi * f0 * m / fs)
sin0 = np.sin(2.0 * np.pi * f0 * m / fs)

cos1 = np.cos(2.0 * np.pi * f1 * m / fs)
sin1 = np.sin(2.0 * np.pi * f1 * m / fs)


def compute_tone_energies(bit_slice):
    # Computes non-coherent tone energies (E0, E1) inside a 1-bit audio slice
    N = len(bit_slice)

    I0 = np.sum(bit_slice * cos0[:N])
    Q0 = np.sum(bit_slice * sin0[:N])
    E0 = (2.0 / N) * (I0 ** 2 + Q0 ** 2)

    I1 = np.sum(bit_slice * cos1[:N])
    Q1 = np.sum(bit_slice * sin1[:N])
    E1 = (2.0 / N) * (I1 ** 2 + Q1 ** 2)

    return E0, E1


# Coarse Burst Detection
step = samples_per_bit_L // 2
min_energy = 1e-6
"""May be changed"""
required_streak = 6                     # 6 half-bit steps (3 full bits)

scan_positions = []
rho_values = []
ewin_values = []

# Measure 2-bit combined tone ratio across the whole recording
for start in range(0, len(r) - 2 * samples_per_bit_L + 1, step):
    sA = r[start : start + samples_per_bit_L]
    sB = r[start + samples_per_bit_L : start + 2 * samples_per_bit_L]

    E_win_2bit = np.sum(sA ** 2) + np.sum(sB ** 2)
    E0_A, E1_A = compute_tone_energies(sA)
    E0_B, E1_B = compute_tone_energies(sB)

    rho = (E0_A + E1_A + E0_B + E1_B) / (E_win_2bit + 1e-12)

    scan_positions.append(start)
    rho_values.append(rho)
    ewin_values.append(E_win_2bit)

# Adaptive threshold halfway between background floor (15th pct) and burst plateau (90th pct)
rho_bg = float(np.percentile(rho_values, 15))
rho_peak = float(np.percentile(rho_values, 90))
rho_threshold = max(0.04, 0.18 * (rho_bg + rho_peak))

print(f"Tone Ratio Stats   : background={rho_bg:.3f}, burst_peak={rho_peak:.3f}, threshold={rho_threshold:.3f}")

"""Reconsider the adaptive rho"""
# Find the first streak of 'required_streak' steps above rho_threshold
n_coarse = None
streak = 0
candidate_start = 0

if (rho_peak - rho_bg) >= 0.025:
    for idx in range(len(rho_values)):
        if (ewin_values[idx] > min_energy) and (rho_values[idx] > rho_threshold):
            if streak == 0:
                candidate_start = scan_positions[idx]
            streak += 1
            if streak >= required_streak:
                n_coarse = candidate_start
                break
        else:
            streak = 0

if n_coarse is None:
    raise RuntimeError("No FSK transmission detected! Check frequencies on Stage 2 FFT plot.")

print(f"Coarse Burst Start : sample {n_coarse} ({n_coarse / fs:.3f} s)")


# Fine Bit-Edge Alignment
align_base = n_coarse + 2 * samples_per_bit_L
num_align_bits = 12
delta_step = max(1, samples_per_bit_L // 45)

best_score = -1.0
delta_best = 0

for delta in range(0, samples_per_bit_L, delta_step):
    score = 0.0

    for b in range(num_align_bits):
        bit_start = align_base + delta + b * samples_per_bit_L
        bit_end = bit_start + samples_per_bit_L

        if bit_end > len(r):
            break

        bit_slice = r[bit_start : bit_end]
        E0, E1 = compute_tone_energies(bit_slice)
        score += abs(E1 - E0)

    if score > best_score:
        best_score = score
        delta_best = delta

print(f"Fine Bit Alignment : delta_best = +{delta_best} samples (+{delta_best * 1000.0 / fs:.2f} ms)")

# Tone Gain Balancing (compensates when f0 and f1 have different amplitudes!)
pre_E0_list = []
pre_E1_list = []
for b in range(num_align_bits):
    b_s = align_base + delta_best + b * samples_per_bit_L
    if b_s + samples_per_bit_L <= len(r):
        e0_val, e1_val = compute_tone_energies(r[b_s : b_s + samples_per_bit_L])
        pre_E0_list.append(e0_val)
        pre_E1_list.append(e1_val)

gain_E0 = float(np.mean(pre_E0_list)) + 1e-12
gain_E1 = float(np.mean(pre_E1_list)) + 1e-12
print(f"Tone Gain Balance  : avg_E0 = {gain_E0:.5f}, avg_E1 = {gain_E1:.5f}")


# Sliding Sync-Word Correlation
sync_word = np.array([1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1], dtype=int)
sync_len = len(sync_word)               # 16 bits

back_bits = min(4, n_coarse // samples_per_bit_L)
n_origin = (n_coarse - back_bits * samples_per_bit_L) + delta_best

"""Reconsider the 48 bits (right + left)"""
num_search_bits = 48
search_bits = []

for k in range(num_search_bits):
    b_start = n_origin + k * samples_per_bit_L
    b_end = b_start + samples_per_bit_L
    if b_end > len(r):
        break

    E0, E1 = compute_tone_energies(r[b_start : b_end])
    bit_val = 1 if (E1 / gain_E1) > (E0 / gain_E0) else 0
    search_bits.append(bit_val)

search_bits = np.array(search_bits, dtype=int)

best_matches = -1
i_best = 0

# index -> in bit
for i in range(len(search_bits) - sync_len + 1):
    window_bits = search_bits[i : i + sync_len]
    matches = int(np.sum(window_bits == sync_word))

    if matches > best_matches:
        best_matches = matches
        i_best = i

if best_matches < 13:
    print(f"WARNING: Weak Sync match ({best_matches}/{sync_len}). Very noisy recording!")

n_start = n_origin + (i_best + sync_len) * samples_per_bit_L
t_start = n_start / fs


# Verification Printouts & Plots
print(f"Sync Match         : {best_matches}/{sync_len} (at bit index i_best = {i_best})")
print(f"Payload Start Time : t_start = {t_start:.4f} s (sample n_start = {n_start})")

plot_stage3_sync(t, r, fs, samples_per_bit_L, scan_positions, rho_values, rho_threshold, n_coarse, n_start, t_start)


# Non-Coherent I/Q Correlator
# Determine exact number of payload bits to read
"""Reconsider"""
expected_bits = 504                     # 21 repeats of "G30" (21 * 3 chars * 8 bits)
max_available = (len(r) - n_start) // samples_per_bit_L
N_bits = min(expected_bits, max_available)

# 10% Anti-Echo Guard (~1.0 ms = 44 samples at 44.1 kHz)
guard = samples_per_bit_L // 10        # change to 0 to compare BER with vs. without guard!
E0_bits = np.zeros(N_bits, dtype=np.float64)
E1_bits = np.zeros(N_bits, dtype=np.float64)

for k in range(N_bits):
    # Exact boundaries of Payload Bit 'k'
    bit_start = n_start + k * samples_per_bit_L
    bit_end = bit_start + samples_per_bit_L

    # Skip the first 'guard' samples
    clean_slice = r[bit_start + guard : bit_end]

    # Compute I/Q tone energies on the clean 90% slice
    E0_bits[k], E1_bits[k] = compute_tone_energies(clean_slice)

print(f"Stage 4 Complete   : Processed {N_bits} bits "
      f"(guard = {guard} samples, clean window = {samples_per_bit_L - guard} samples/bit)")

# Normalize E0_bits and E1_bits by preamble gains so unequal speaker tones sit on equal footing
E0_norm = E0_bits / gain_E0
E1_norm = E1_bits / gain_E1

# Stage 4 Plotting
plot_stage4_bit_zoom(r, fs, n_start, samples_per_bit_L, f0, f1)
plot_stage4_correlator_energies(E0_norm, E1_norm, N_bits)


# Bit Decision, ASCII Decoding & BER Evaluation
# Hard Decision Rule (1 if normalized E1 > normalized E0, else 0)
rx_bits = (E1_norm > E0_norm).astype(int)

# Group into 8-Bit Bytes & Decode ASCII Characters (MSB-First)
num_bytes = len(rx_bits) // 8
decoded_chars = []

for b_idx in range(num_bytes):
    byte_bits = rx_bits[b_idx * 8 : (b_idx + 1) * 8]
    byte_val = 0
    for bit in byte_bits:
        byte_val = (byte_val << 1) | int(bit)
    decoded_chars.append(chr(byte_val) if 32 <= byte_val <= 126 else "?")

decoded_text = "".join(decoded_chars)

# Build Ground-Truth Reference Bit Stream ("G30" repeated)
target_word = "G30"
expected_text = (target_word * (num_bytes // len(target_word) + 1))[:num_bytes]

expected_bits = []
for ch in expected_text:
    ascii_val = ord(ch)
    for shift in range(7, -1, -1):
        expected_bits.append((ascii_val >> shift) & 1)

expected_bits = np.array(expected_bits[:len(rx_bits)], dtype=int)

# Bit Error Rate (BER) & Character Error Check
n_eval = len(expected_bits)
error_mask = (rx_bits[:n_eval] != expected_bits)
bit_errors = int(np.sum(error_mask))
ber = bit_errors / n_eval if n_eval > 0 else 0.0

print(f"Stage 5 Complete   : Decoded {num_bytes} characters ({n_eval} bits)")
print(f"Decoded Message    : {decoded_text}")
print(f"Expected Message   : {expected_text}")
print(f"Bit Errors         : {bit_errors} / {n_eval} bits")
print(f"Bit Error Rate     : {ber:.4f} ({ber * 100.0:.2f} %)")

# Stage 5 Plotting
plot_stage5_decoding(rx_bits, error_mask, n_eval)