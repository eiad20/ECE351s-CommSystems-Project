from pathlib import Path
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt

# Pre-Conditioning (Mono, DC Removal, Normalize)

fs, raw_audio = wavfile.read("sim_1.wav")

print(f"Sampling Rate (fs): {fs} Hz")
print(f"Sample Data Type: {raw_audio.dtype}")
print(f"Array Shape: {raw_audio.shape}")

# Check for Hardware Clipping
if raw_audio.dtype == np.int16:
    clip_limit = 32735
elif raw_audio.dtype == np.int32:
    clip_limit = int(0.999 * 2147483647)
elif np.issubdtype(raw_audio.dtype, np.floating):
    clip_limit = 0.999
else:
    raise ValueError(f"Unsupported WAV type {raw_audio.dtype}. Export as 16-bit PCM WAV.")

clipped_mask = (raw_audio >= clip_limit) | (raw_audio <= -clip_limit)
num_clipped = int(np.sum(clipped_mask))

if num_clipped > 10:
    print(f"WARNING: Clipping detected! {num_clipped} samples hit the mic ceiling. Lower mic gain.")
else:
    print(f"Clipping Check Passed ({num_clipped} clipped samples).")

# Convert to 64-Bit Float & Full-Scale Normalization
audio_float = raw_audio.astype(np.float64)

if raw_audio.dtype == np.int16:
    audio_scaled = audio_float / 32768.0
elif raw_audio.dtype == np.int32:
    audio_scaled = audio_float / 2147483648.0
elif raw_audio.dtype == np.uint8:
    audio_scaled = (audio_float - 128.0) / 128.0
elif raw_audio.dtype == np.float32 or raw_audio.dtype == np.float64:
    audio_scaled = audio_float
else:
    raise ValueError(f"Unsupported WAV format: {raw_audio.dtype}")

# Stereo to Mono Conversion
if audio_scaled.ndim == 1:
    audio_mono = audio_scaled
    print("Channel Mode: Mono (1 channel)")
elif audio_scaled.ndim == 2:
    left = audio_scaled[:, 0]
    right = audio_scaled[:, 1]

    energy_left = np.sum((left - np.mean(left)) ** 2)
    energy_right = np.sum((right - np.mean(right)) ** 2)

    if energy_right < 0.01 * energy_left:
        audio_mono = left
        print("Channel Mode: Stereo (Right channel silent -> kept Left)")
    elif energy_left < 0.01 * energy_right:
        audio_mono = right
        print("Channel Mode: Stereo (Left channel silent -> kept Right)")
    else:
        audio_mono = (left + right) / 2.0
        print("Channel Mode: Stereo (Both active -> averaged to Mono)")
else:
    raise ValueError(f"Unexpected array dimensions: {audio_scaled.shape}")

dc_offset = np.mean(audio_mono)
r = audio_mono - dc_offset

# Parameters
Rb = 100                                # Chosen so fs / Rb is an exact integer
f0 = 1200.0
f1 = 2200.0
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
freqs = np.fft.rfftfreq(N_samples, d=Ts)
fft_mag = np.abs(np.fft.rfft(r)) / N_samples
band_mask = freqs <= 4000.0

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

ax1.plot(t, r, color="steelblue", linewidth=0.6)
ax1.axhline(0.0, color="red", linestyle="--", linewidth=0.8, label="0.0 Reference")
ax1.set_title("Stage 2 Check: Pre-Conditioned Waveform r[n]")
ax1.set_xlabel("Time (seconds)")
ax1.set_ylabel("Amplitude (Full-Scale)")
ax1.grid(True, alpha=0.3)
ax1.legend(loc="upper right")

ax2.plot(freqs[band_mask], fft_mag[band_mask], color="darkorange", linewidth=0.9)
ax2.axvline(f0, color="green", linestyle="--", alpha=0.7, label=f"f0 = {f0} Hz")
ax2.axvline(f1, color="purple", linestyle="--", alpha=0.7, label=f"f1 = {f1} Hz")
ax2.set_title("Stage 2 Check: Magnitude Spectrum (0 to 4000 Hz)")
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("Magnitude")
ax2.grid(True, alpha=0.3)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.show()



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
rho_threshold = max(0.04, 0.5 * (rho_bg + rho_peak))

print(f"Tone Ratio Stats   : background={rho_bg:.3f}, burst_peak={rho_peak:.3f}, threshold={rho_threshold:.3f}")

"""Reconsider the adaptive rho"""
#Find the first streak of 'required_streak' steps above rho_threshold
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
sync_word = np.array([1, 1, 1, 0,  1, 1, 0, 0,  1, 0, 1, 0,  0, 0, 0, 1], dtype=int)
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

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

scan_times = np.array(scan_positions) / fs
ax1.plot(scan_times, rho_values, color="teal", linewidth=1.0, label="2-Bit Tone Ratio (rho)")
ax1.axhline(rho_threshold, color="red", linestyle="--", linewidth=0.9, label=f"Adaptive Threshold ({rho_threshold:.2f})")
ax1.axvline(n_coarse / fs, color="darkorange", linestyle="--", label="n_coarse (Preamble)")
ax1.axvline(t_start, color="green", linewidth=1.5, label="n_start (Bit #0 'G')")
ax1.set_title("Stage 3 Check: In-Band Tone Ratio Across Recording")
ax1.set_xlabel("Time (seconds)")
ax1.set_ylabel("Tone Ratio (0 to 1)")
ax1.set_ylim(-0.05, 1.05)
ax1.grid(True, alpha=0.3)
ax1.legend(loc="upper right")

zoom_start = max(0, n_start - 4 * samples_per_bit_L)
zoom_end = min(len(r), n_start + 4 * samples_per_bit_L)

ax2.plot(t[zoom_start:zoom_end], r[zoom_start:zoom_end], color="steelblue", linewidth=0.9)

for b_offset in range(-4, 5):
    wall_time = (n_start + b_offset * samples_per_bit_L) / fs
    if b_offset == 0:
        ax2.axvline(wall_time, color="green", linewidth=2.2, label="n_start (Start of 'G')")
    else:
        ax2.axvline(wall_time, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)

ax2.set_title("Stage 3 Check: Bit-Grid Zoom (Last 4 Sync Bits '0001' | First 4 'G' Bits '0100')")
ax2.set_xlabel("Time (seconds)")
ax2.set_ylabel("Amplitude")
ax2.grid(True, alpha=0.2)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.show()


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
    #Exact boundaries of Payload Bit 'k'
    bit_start = n_start + k * samples_per_bit_L
    bit_end = bit_start + samples_per_bit_L

    #Skip the first 'guard' samples 
    clean_slice = r[bit_start + guard : bit_end]

    # Compute I/Q tone energies on the clean 90% slice
    E0_bits[k], E1_bits[k] = compute_tone_energies(clean_slice)

print(f"Stage 4 Complete   : Processed {N_bits} bits "
      f"(guard = {guard} samples, clean window = {samples_per_bit_L - guard} samples/bit)")

# Normalize E0_bits and E1_bits by preamble gains so unequal speaker tones sit on equal footing
E0_norm = E0_bits / gain_E0
E1_norm = E1_bits / gain_E1

# Deliverable (Zoom into one '0' bit and one '1' bit)
# For 'G' = 01000111: Bit k=0 is guaranteed '0' (f0), and Bit k=1 is guaranteed '1' (f1)
bit0_wave = r[n_start : n_start + samples_per_bit_L]
bit1_wave = r[n_start + samples_per_bit_L : n_start + 2 * samples_per_bit_L]

# Local time axis inside 1 bit in milliseconds (0.0 to 10.0 ms)
t_bit_ms = (np.arange(samples_per_bit_L) / fs) * 1000.0

fig_q2, (ax_z, ax_o) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

ax_z.plot(t_bit_ms, bit0_wave, color="seagreen", linewidth=1.1)
ax_z.axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
ax_z.set_title(f"Payload Bit k=0 (Bit '0' -> f0 = {f0:.0f} Hz)")
ax_z.set_xlabel("Time within Bit (ms)")
ax_z.set_ylabel("Amplitude (Full-Scale)")
ax_z.grid(True, alpha=0.3)

ax_o.plot(t_bit_ms, bit1_wave, color="purple", linewidth=1.1)
ax_o.axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
ax_o.set_title(f"Payload Bit k=1 (Bit '1' -> f1 = {f1:.0f} Hz)")
ax_o.set_xlabel("Time within Bit (ms)")
ax_o.grid(True, alpha=0.3)

fig_q2.suptitle("Zoomed Recording of One '0' Tone vs. One '1' Tone")
plt.tight_layout()
plt.show()

# Correlator Energy Check Across First 24 Bits ("G30") ---
n_show = min(24, N_bits)                # First 3 characters = 24 bits ('G', '3', '0')
k_idx = np.arange(n_show)

fig_e, ax_e = plt.subplots(figsize=(11, 4))

# Side-by-side bars: E0 on left (-0.18), E1 on right (+0.18) at each bit k
ax_e.bar(k_idx - 0.18, E0_norm[:n_show], width=0.36, color="seagreen", label="Gain-Balanced E0 (Bit '0')")
ax_e.bar(k_idx + 0.18, E1_norm[:n_show], width=0.36, color="purple", label="Gain-Balanced E1 (Bit '1')")

# Vertical character dividers after bit 7 ('G' | '3') and bit 15 ('3' | '0')
ax_e.axvline(7.5, color="black", linestyle="--", linewidth=1.1, alpha=0.7)
ax_e.axvline(15.5, color="black", linestyle="--", linewidth=1.1, alpha=0.7)

ax_e.set_xticks(k_idx)
ax_e.set_title("Correlator Energies Across First 24 Bits ('G' | '3' | '0')")
ax_e.set_xlabel("Payload Bit Index k")
ax_e.set_ylabel("Normalized Tone Energy")
ax_e.grid(True, axis="y", alpha=0.3)
ax_e.legend(loc="upper right")

plt.tight_layout()
plt.show()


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

# Stage 5 Plotting (Decoded Bit Stream & Error Locations)
fig_d, (ax_b, ax_err) = plt.subplots(2, 1, figsize=(11, 5), sharex=True)

bit_indices = np.arange(n_eval)

ax_b.step(bit_indices, rx_bits[:n_eval], where="mid", color="steelblue", linewidth=1.1, label="Decoded Bits (rx_bits)")
ax_b.set_title("Stage 5 Check: Recovered Bit Stream & Bit Error Locations")
ax_b.set_ylabel("Bit Value (0 or 1)")
ax_b.set_yticks([0, 1])
ax_b.set_ylim(-0.2, 1.3)
ax_b.grid(True, alpha=0.3)
ax_b.legend(loc="upper right")

ax_err.stem(bit_indices, error_mask.astype(int), linefmt="crimson", markerfmt="ro", basefmt="gray", label="Bit Error (1 = Wrong)")
ax_err.set_xlabel("Payload Bit Index k")
ax_err.set_ylabel("Error Flag")
ax_err.set_yticks([0, 1])
ax_err.set_ylim(-0.2, 1.3)
ax_err.grid(True, alpha=0.3)
ax_err.legend(loc="upper right")

plt.tight_layout()
plt.show()