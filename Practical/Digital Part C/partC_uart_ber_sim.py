"""Project II, Part C: simulated UART byte errors and eye diagrams through the RC cable channel.

Channel : first-order RC low-pass with the measured time constant TAU.
Sender  : the same repeated 29-character text as the ESP32 sketch, 8N1 frames
          (start bit, 8 data bits LSB first, stop bit). A new byte starts every
          BYTE_PERIOD (read from the 500 kbit/s and 1 Mbit/s scope captures), or
          as soon as the line is free at lower bit rates.
Receiver: waits for the line to fall through VTH (start bit), then samples each
          bit at its middle, timed from that crossing, as a UART does.
Eye     : the same line voltage, cut into pieces two bits long and overlaid.
No noise or jitter is added, so every run gives the same result.

Needs: pip install numpy matplotlib
"""
import matplotlib
matplotlib.use("Agg")            # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

TAU = 1.15e-6            # s, measured in Item 1
V_LOW, V_HIGH = 0.13, 3.33   # V, same rails as the simulated eye diagrams
VTH = 1.65               # V, receiver threshold
N_BYTES = 12000          # bytes per run, as in the hardware test
PAYLOAD = b"G07_CAT6_ISI_TEST_0123456789_"
BYTE_PERIOD = 22e-6      # s, start of one byte to start of the next
RATES = [115.2e3, 500e3, 750e3, 800e3, 810e3, 850e3, 1e6, 8.1e6, 10e6]
EYE_FILES = {115.2e3: "py_eye_115k.png",   # rates drawn as eye diagrams
             500e3: "py_eye_500k.png",
             1e6: "py_eye_1M.png"}


def simulate(rate, tau=TAU, vth=VTH):
    """Return (bytes received, wrong bytes, bit errors) for one run."""
    T = 1 / rate
    idle = max(0, round(BYTE_PERIOD / T) - 10)      # idle bits between frames
    data = np.resize(np.frombuffer(PAYLOAD, np.uint8), N_BYTES).astype(int)
    data_bits = (data[:, None] >> np.arange(8)) & 1
    frames = np.hstack([np.zeros((N_BYTES, 1), int), data_bits,
                        np.ones((N_BYTES, 1 + idle), int)])
    line = np.r_[np.ones(5, int), frames.ravel(), np.ones(200, int)]
    target = np.where(line == 1, V_HIGH, V_LOW).tolist()

    # Line voltage at the start of every bit (exact RC solution)
    decay = np.exp(-T / tau)
    v = [V_HIGH]
    for level in target:
        v.append(level + (v[-1] - level) * decay)

    def voltage(t):
        i = min(int(t / T), len(target) - 1)
        return target[i] + (v[i] - target[i]) * np.exp(-(t - i * T) / tau)

    received, t = [], 0.0
    while len(received) < N_BYTES:
        # Find the next falling crossing of VTH after time t
        i = int(t / T)
        while i < len(target) and not (v[i] > vth >= v[i + 1]
                and i * T + tau * np.log((v[i] - V_LOW) / (vth - V_LOW)) >= t):
            i += 1
        if i >= len(target):
            break
        t0 = i * T + tau * np.log((v[i] - V_LOW) / (vth - V_LOW))
        bits = [voltage(t0 + (k + 1.5) * T) > vth for k in range(8)]
        received.append(sum(int(b) << k for k, b in enumerate(bits)))
        t = t0 + 9.5 * T          # middle of the stop bit

    # Bytes never received count as wrong, with all 8 bits in error
    got = np.array(received, int)
    diff = got ^ data[:len(got)]
    lost = N_BYTES - len(got)
    bit_errors = int(((diff[:, None] >> np.arange(8)) & 1).sum()) + 8 * lost
    return len(got), int((diff != 0).sum()) + lost, bit_errors


def eye(rate, tau=TAU, n_bytes=580, points=400):
    """Return time axis, overlaid two-bit traces, and the eye measurements."""
    T = 1 / rate
    idle = max(0, round(BYTE_PERIOD / T) - 10)
    data = np.resize(np.frombuffer(PAYLOAD, np.uint8), n_bytes).astype(int)
    frames = np.hstack([np.zeros((n_bytes, 1), int),
                        (data[:, None] >> np.arange(8)) & 1,
                        np.ones((n_bytes, 1 + idle), int)])
    target = np.where(frames.ravel() == 1, V_HIGH, V_LOW)

    # Same RC equation as in simulate(), evaluated at many points in every bit
    start = [V_HIGH]
    for level in target:
        start.append(level + (start[-1] - level) * np.exp(-T / tau))
    t = np.arange(points) / points * T
    bits = target[:, None] + (np.array(start[:-1]) - target)[:, None] * np.exp(-t / tau)
    bits = bits[20:]

    # Eye width: 1 bit minus the spread of the mid-voltage crossing times
    mid = (V_LOW + V_HIGH) / 2
    wave = bits.ravel()
    cross = np.where((wave[:-1] > mid) != (wave[1:] > mid))[0] % points / points * T
    left, right = cross.max(), cross.min() + T
    # Eye height: gap between the lowest 1 and the highest 0 at the eye centre
    centre = (left + right) / 2
    column = wave[int(round(centre / T * points))::points]
    top, bottom = column[column > mid].min(), column[column < mid].max()

    traces = np.unique(np.hstack([bits[:-1], bits[1:]]).round(4), axis=0)
    return np.arange(2 * points) / points * T, traces, (left, right, centre, top, bottom)


def plot_eyes():
    ink, muted = "#0b0b0b", "#52514e"
    print(f"\n{'Bit rate':>12} {'Eye height':>11} {'Eye width':>20}")
    for rate, filename in EYE_FILES.items():
        T = 1 / rate
        t, traces, (left, right, centre, top, bottom) = eye(rate)
        height, width = top - bottom, right - left
        print(f"{rate/1e3:7.1f} kb/s {height:9.2f} V {width*1e6:8.2f} us ({width/T:.2f} UI)")

        fig, ax = plt.subplots(figsize=(2.7, 1.8))
        lines = [np.column_stack([t * 1e6, y]) for y in traces]
        ax.add_collection(LineCollection(lines, colors="#2a78d6", linewidths=0.7, alpha=0.35))

        # Arrows: eye height at the eye centre, eye width at mid-swing
        arrow = dict(arrowstyle="<->", color=ink, lw=1.1, shrinkA=0, shrinkB=0)
        ax.annotate("", (centre * 1e6, top), (centre * 1e6, bottom), arrowprops=arrow)
        mid = (V_LOW + V_HIGH) / 2
        ax.annotate("", (left * 1e6, mid), (right * 1e6, mid), arrowprops=arrow)

        ax.set_xlim(0, 2 * T * 1e6)
        ax.set_ylim(-0.1, 3.6)
        ax.set_yticks([0, 1, 2, 3])
        ax.locator_params(axis="x", nbins=5)
        ax.set_xlabel("Time (\u00b5s)", color=muted, fontsize=8)
        ax.set_ylabel("Voltage (V)", color=muted, fontsize=8)
        ax.grid(color="#e1e0d9", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, length=0, labelsize=8)
        for side in ax.spines.values():
            side.set_visible(False)
        fig.tight_layout(pad=0.4)
        fig.savefig(filename, dpi=300, facecolor="white")
        plt.close(fig)
        print(f"  saved {filename}")


if __name__ == "__main__":
    print(f"{'Bit rate':>12} {'Tb/tau':>7} {'Received':>9} {'Wrong bytes':>12} {'BER':>9}")
    for rate in RATES:
        rec, wrong, errs = simulate(rate)
        print(f"{rate/1e3:7.1f} kb/s {1/rate/TAU:7.2f} {rec:9d} "
              f"{wrong:6d} {wrong/N_BYTES:5.1%} {errs/(8*N_BYTES):9.3%}")

    plot_eyes()

    # Highest error-free rate, and its sensitivity to tau and the threshold (slow)
    print()
    for tau in (1.10e-6, 1.15e-6, 1.20e-6):
        for vth in (1.5, 1.65, 1.8):
            best = 0
            for rate in np.arange(500e3, 1100e3, 5e3):
                if simulate(rate, tau, vth)[1]:
                    break
                best = rate
            _, w850, _ = simulate(850e3, tau, vth)
            _, w1M, e1M = simulate(1e6, tau, vth)
            print(f"tau = {tau*1e6:.2f} us, VTH = {vth:.2f} V: error-free up to "
                  f"{best/1e3:.0f} kbit/s; wrong bytes {w850/N_BYTES:.0%} at 850k, "
                  f"{w1M/N_BYTES:.0%} at 1M (BER {e1M/(8*N_BYTES):.1%})")
