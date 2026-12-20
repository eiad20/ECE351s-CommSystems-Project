import numpy as np
import matplotlib.pyplot as plt


def plot_stage2_preconditioning(t, r, Ts, f0, f1):
    N_samples = len(r)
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


def plot_stage3_sync(t, r, fs, samples_per_bit_L, scan_positions, rho_values, rho_threshold, n_coarse, n_start, t_start):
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


def plot_stage4_bit_zoom(r, fs, n_start, samples_per_bit_L, f0, f1):
    bit0_wave = r[n_start : n_start + samples_per_bit_L]
    bit1_wave = r[n_start + samples_per_bit_L : n_start + 2 * samples_per_bit_L]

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


def plot_stage4_correlator_energies(E0_norm, E1_norm, N_bits):
    n_show = min(24, N_bits)
    k_idx = np.arange(n_show)

    fig_e, ax_e = plt.subplots(figsize=(11, 4))

    ax_e.bar(k_idx - 0.18, E0_norm[:n_show], width=0.36, color="seagreen", label="Gain-Balanced E0 (Bit '0')")
    ax_e.bar(k_idx + 0.18, E1_norm[:n_show], width=0.36, color="purple", label="Gain-Balanced E1 (Bit '1')")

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


def plot_stage5_decoding(rx_bits, error_mask, n_eval):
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