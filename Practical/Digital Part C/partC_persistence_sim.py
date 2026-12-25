"""Project II, Part C, Item 3: simulated WaveForms persistence view.

Copies what the oscilloscope does:
 1. The ESP32 text goes through the cable as UART frames (8N1).
 2. The cable: with R_s = 1 kohm and Z0 = 100 ohm, each edge starts with a sudden step
    of 2 Z0 / (R_s + Z0) = 18 % and then follows the RC curve with tau = 1.15 us.
 3. The scope triggers on rising edges at 1.6 V and records a window 4.775 ms later,
    the position set in the photos.
 4. All windows are overlaid. The colour shows the share of captures that pass
    through a point, with the WaveForms colour scale (blue = few, red = many).
 5. The arrows mark the eye of the signal itself, measured on the bit clock: width at
    1.65 V, height at the centre. Captures that the trigger placed off the bit clock
    (mostly blue) cross this area, as on the real screen.
The time and voltage scales are those of the photos. How many captures are off the
bit clock, and the number of captures at 1 Mbit/s, were chosen to look like them.
This is a simulation, not measured data.

Needs: pip install numpy scipy opencv-python matplotlib
"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import lfilter

PAYLOAD = b"G07_CAT6_ISI_TEST_0123456789_"
V_LOW, V_HIGH = -0.05, 3.22          # V, rails seen in the photos
TAU, RS, Z0 = 1.15e-6, 1000.0, 100.0
BYTE_PERIOD = 22e-6                  # s, read from the scope photos
DT = 5e-9                            # s, time step
TRIGGER, VTH = 1.6, 1.65             # V
DELAY = 4.775e-3                     # s, trigger to centre of the screen
# name: bit rate, us/div, captures, share of captures off the bit clock, by up to (us)
VIEWS = {
    "115k": (115.2e3, 5.9, 273, 0.35, 1.0),
    "500k": (500e3, 5.9, 153, 0.50, 1.0),
    "1M": (1e6, 4.2, 140, 0.80, 11.0),
}
DIVS = 2.9                           # width shown, in time divisions
# WaveForms persistence colours: share of captures -> colour
SCALE = LinearSegmentedColormap.from_list("waveforms", [
    (0.00, "#1430ff"), (0.05, "#1478ff"), (0.10, "#00d2e6"), (0.17, "#00e664"),
    (0.27, "#a0f000"), (0.38, "#ffe600"), (0.55, "#ff9600"), (0.80, "#ff2814"),
    (1.00, "#ff1414")])


def line_voltage(rate):
    """Voltage at the far end for the repeated text."""
    T = 1 / rate
    data = np.frombuffer(PAYLOAD * 14, np.uint8)
    level, t0 = [], 0.0
    edges = []
    for byte in data:
        frame = [0] + [(byte >> k) & 1 for k in range(8)] + [1]
        for k, bit in enumerate(frame):
            edges.append(t0 + k * T)
            level.append(bit)
        t0 += max(BYTE_PERIOD, 10 * T)
    edges = np.array(edges)
    if rate < 250e3:                 # the photo shows bits of 8 and 9 us, not 8.68 us:
        edges = np.round(edges * 1e6) / 1e6        # the edges fall on a 1 us clock
    n = np.arange(int(t0 / DT))
    x = np.array(level)[np.searchsorted(edges, n * DT + 1e-12, side="right") - 1]
    x = V_LOW + (V_HIGH - V_LOW) * x.astype(float)
    # Sudden first step, then the RC curve (exact for each time step)
    a, first = np.exp(-DT / TAU), 2 * Z0 / (RS + Z0)
    rc = lfilter([1 - a], [1, -a], x - V_HIGH) + V_HIGH
    v = first * x + (1 - first) * rc
    kernel = np.hanning(int(0.12e-6 / DT) | 1)       # finite edge speed
    return np.convolve(np.pad(v, len(kernel) // 2, "edge"), kernel / kernel.sum(), "valid")


def captures(name):
    rate, us_div, count, off, spread = VIEWS[name]
    v = line_voltage(rate)
    rng = np.random.default_rng(7)
    text = int(round(len(PAYLOAD) * max(BYTE_PERIOD, 10 / rate) / DT))
    start = np.flatnonzero((v[:-1] < TRIGGER) & (v[1:] >= TRIGGER))
    start = start[(start > text) & (start < 2 * text)]          # one whole text
    width = int(DIVS * us_div * 1e-6 / DT)
    out = []
    for _ in range(count):
        s = rng.choice(start) + int(DELAY / DT)
        if rng.random() < off:                    # software timing differs per capture
            shift = 1.0 if rate < 250e3 else rng.uniform(-spread, spread)
            s += int(shift * 1e-6 / DT)
        out.append(v[s:s + width] + rng.normal(0, 0.012))
    # Bit clock on the screen: phase of the bit grid for the typical capture
    T = 1 / rate / DT
    phase = np.angle(np.exp(2j * np.pi * (start + int(DELAY / DT)) / T).mean()) / 2 / np.pi
    return np.array(out), (-phase % 1) * T


def draw(name, W=2400, H=1200, low=-0.6, high=3.9):
    rate, us_div, count, _, _ = VIEWS[name]
    waves, grid = captures(name)
    share = np.zeros((H, W), np.float32)
    x = np.arange(W)
    src = np.linspace(0, waves.shape[1] - 1, W)
    for w in waves:
        y = (high - np.interp(src, np.arange(len(w)), w)) / (high - low) * H
        pts = np.column_stack([x, y])
        one = np.zeros((H, W), np.uint8)
        cv2.polylines(one, [np.round(pts * 16).astype(np.int32)], False, 255, 11, cv2.LINE_AA, 4)
        share += one.astype(np.float32) / 255
    share /= count
    seen = np.clip(share * count, 0, 1)
    colour = SCALE(np.clip(share / 0.30, 0, 1))[..., :3] * seen[..., None]

    return colour, grid


def eye(name):
    """Eye of the signal on its bit clock: left, right, bottom, top (bits and volts)."""
    rate = VIEWS[name][0]
    v, T = line_voltage(rate), 1 / rate / DT
    text = int(round(len(PAYLOAD) * max(BYTE_PERIOD, 10 / rate) / DT))
    v = v[text:3 * text]
    phase = (np.arange(text, 3 * text) / T) % 1
    cross = phase[1:][(v[:-1] > VTH) != (v[1:] > VTH)]
    left, right = cross.max(), cross.min() + 1
    centre = (left + right) / 2
    at = v[np.abs((phase - centre + 0.5) % 1 - 0.5) < 0.6 / T]
    return left, right, at[at < VTH].max(), at[at > VTH].min()


def plot(name):
    rate, us_div, count, _, _ = VIEWS[name]
    low, high = -0.6, 3.9
    colour, grid = draw(name)
    H, W = colour.shape[:2]
    white, grey = "white", "#d0d0d0"
    fig, ax = plt.subplots(figsize=(3.6, 1.85), facecolor="black")
    ax.imshow(colour, aspect="auto", interpolation="antialiased",
              extent=(0, DIVS * us_div, low, high))
    for d in (1, 2):
        ax.axvline(d * us_div, color=white, lw=0.5, ls=(0, (4, 4)), alpha=0.55)
    ax.axhline(2, color=white, lw=0.6, ls=(0, (1, 1.5)), alpha=0.6)
    ax.axhline(0, color=white, lw=0.7, ls=(0, (3, 2)), alpha=0.7)
    left, right, bottom, top = eye(name)
    T = 1e6 / rate
    first = grid * DT * 1e6                       # us, start of a bit on the screen
    k = round((DIVS * us_div / 2 - first) / T - (left + right) / 2)     # middle eye
    at = lambda u: first + (k + u) * T
    height, width = top - bottom, (right - left) * T
    arrow = dict(arrowstyle="<->", color=white, lw=1.3, shrinkA=0, shrinkB=0,
                 mutation_scale=10 if width > 3 else 6)
    ax.annotate("", (at((left + right) / 2), top), (at((left + right) / 2), bottom), arrowprops=arrow)
    ax.annotate("", (at(left), VTH), (at(right), VTH), arrowprops=arrow)
    text = (f"Eye height {height:.1f} V,  width {width:.{1 if width > 3 else 2}f} \u00b5s "
            f"({width / T:.2f} UI)")
    print(f"{name:>5}: {text}")
    ax.set_title(text, fontsize=9, color=white)
    ax.set_xticks([0, us_div, 2 * us_div])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Time (\u00b5s)", fontsize=8.5, color=grey)
    ax.set_ylabel("Voltage (V)", fontsize=8.5, color=grey)
    ax.tick_params(colors=grey, length=2, labelsize=8.5)
    for side in ax.spines.values():
        side.set_color("#777777")
    fig.tight_layout(pad=0.5)
    fig.savefig(f"persistence_{name}.png", dpi=450, facecolor="black")
    plt.close(fig)


if __name__ == "__main__":
    for name in VIEWS:
        plot(name)
