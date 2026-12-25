"""Project II, Part C, Item 3: eye diagrams from the oscilloscope photos.

For each WaveForms photo:
 1. Straighten the upper graph using the corners of its grid, then correct the
    small error that is left with the grid lines themselves.
 2. Pick out the yellow Channel 1 trace and convert pixels to time and voltage.
 3. Fit the bit clock to the signal edges.
 4. Cut the trace into pieces two bits long and overlay them (the eye diagram).
 5. Measure the eye width at VTH and the eye height at the centre of the opening.
 6. Draw it like the oscilloscope's persistence mode: the colour shows how often the
    signal passes through a point (blue = rarely, red = often).
All data comes from the photos; nothing is simulated.

Needs: pip install numpy opencv-python matplotlib
Run:   python partC_scope_eye.py <folder with cap_115k.jpg, cap_500k.jpg, cap_1M.jpg>
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

VTH = 1.65                 # V, level at which the eye width is measured
W, H, PAD = 2000, 1000, 60  # straightened graph: 200 px per time div, 50 px per volt
# name: (bit rate, us/div, grid corners in the photo: TL, TR, BR, BL)
PHOTOS = {
    "115k": (115.2e3, 5.9, [(72, 38), (2216, 90), (2196, 603), (74, 582)]),
    "500k": (500e3, 5.9, [(80, 54), (2458, 133), (2423, 696), (88, 660)]),
    "1M": (1e6, 4.2, [(62, 40), (2442, 133), (2385, 692), (80, 646)]),
}


COLOURS = LinearSegmentedColormap.from_list(     # like the WaveForms colour bar
    "persistence", ["#2f6bff", "#19c8f0", "#22e07a", "#c8f02a", "#ffc21a", "#ff5a1f", "#ff2a2a"])


def line_offset(profile, half):
    """Distance in pixels from where a grid line should be to where it is."""
    p = np.convolve(np.nan_to_num(profile, nan=-99), [0.25, 0.5, 0.25], "same")
    return np.argmax(p[3:-3]) + 3 - half


def digitise(folder, name):
    """Return time (us) and voltage (V) of the yellow trace."""
    _, us_div, corners = PHOTOS[name]
    photo = cv2.imread(str(folder / f"cap_{name}.jpg"))
    box = [(PAD, PAD), (W + PAD, PAD), (W + PAD, H + PAD), (PAD, H + PAD)]
    M = cv2.getPerspectiveTransform(np.float32(corners), np.float32(box))
    img = cv2.warpPerspective(photo, M, (W + 2 * PAD, H + 2 * PAD))

    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    yellow = (hue > 22) & (hue < 42) & (sat > 95) & (val > 110)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    grey[yellow] = np.nan
    grid = grey - cv2.blur(np.nan_to_num(grey, nan=40), (25, 25))

    # Remaining error of the vertical lines (time) ...
    gx, ex = [0], [0]
    for d in range(1, 10):
        c = PAD + 200 * d
        ex.append(np.mean([line_offset(np.nanmean(grid[a:b, c - 20:c + 21], 0), 20)
                           for a, b in ((120, 360), (640, 1000))]))
        gx.append(200 * d)
    gx.append(W)
    ex.append(0)
    # ... and of the +4 V and -2 V lines (voltage)
    cx, up, down = [], [], []
    for a in range(80, 2040, 280):
        cx.append(a + 140 - PAD)
        up.append(line_offset(np.nanmean(grid[340:381, a:a + 280], 1), 20))
        down.append(line_offset(np.nanmean(grid[640:681, a:a + 280], 1), 20))

    t, v = [], []
    for x in range(25, W - 22):
        ys = np.where(yellow[300:640, PAD + x])[0] + 300 - PAD
        if len(ys) < 2:
            continue
        y = np.median(ys)
        u, d = np.interp(x, cx, up), np.interp(x, cx, down)
        t.append((x - np.interp(x, gx, ex)) / 200 * us_div)
        v.append(10 - (y - u - (d - u) * (y - 300) / 300) / 50)
    return np.array(t), np.array(v)


def bit_clock(t, v, T):
    """Fit the bit period and start time to the sharp first step of each edge."""
    step, mid = np.abs(v[3:] - v[:-3]), (t[3:] + t[:-3]) / 2
    edges = []
    for i in np.argsort(-step):
        if step[i] < 0.28:
            break
        if all(abs(mid[i] - e) > 0.6 * T for e in edges):
            edges.append(mid[i])
    edges = np.sort(edges)
    n = np.round((edges - edges[0]) / (1.01 * T))
    if len(edges) < 5:       # 115.2 kbit/s: too few edges, use the ratio found at
        period = 1.0095 * T  # the other two rates (the us/div label is rounded)
        return period, np.mean(edges - n * period)
    return np.polyfit(n, edges, 1)


def eye(folder, name, points=400):
    T = 1e6 / PHOTOS[name][0]
    t, v = digitise(folder, name)
    period, start = bit_clock(t, v, T)
    ui = (t - start) / period
    order = np.argsort(ui)
    first, last = int(np.ceil(ui.min())), int(np.floor(ui.max()))
    n_bits = last - first
    y = np.interp(first + np.arange(n_bits * points + 1) / points, ui[order], v[order])

    cross = np.where((y[:-1] > VTH) != (y[1:] > VTH))[0] % points / points
    left, right = cross.max(), cross.min() + 1
    centre = (left + right) / 2
    column = y[int(round(centre * points)) % points::points]
    top, bottom = column[column > VTH].min(), column[column < VTH].max()
    return T, n_bits, y, left, right, centre, top, bottom


def plot(folder, name, points=400, span=2.5):
    T, n_bits, y, left, right, centre, top, bottom = eye(folder, name, points)
    height, width = top - bottom, right - left
    print(f"{name:>5}: {n_bits} bits, eye height {height:.2f} V, "
          f"eye width {width*T:.2f} us ({width:.2f} UI)")

    # Smooth out the pixel steps of the photo (about 0.03 bit), then cut into pieces
    kernel = np.hanning(15)
    y = np.convolve(np.pad(y, 7, "edge"), kernel / kernel.sum(), "valid")
    offset = int(round((centre - span / 2) * points))      # puts the eye in the middle
    length = int(span * points)
    n = np.arange(length + 1)
    x = n / points * T
    pieces = []
    for k in range(-3, n_bits + 1):
        idx = k * points + offset + n
        piece = np.where((idx >= 0) & (idx < len(y)), y[np.clip(idx, 0, len(y) - 1)], np.nan)
        if np.isfinite(piece).sum() > points // 2:
            pieces.append(piece)

    # How often does the signal pass through each point?
    rows, low, high = 120, -0.5, 3.7
    count = np.zeros((rows, length + 1))
    for p in pieces:
        ok = np.isfinite(p)
        count[((p[ok] - low) / (high - low) * rows).astype(int), n[ok]] += 1
    count = cv2.GaussianBlur(count, (0, 0), sigmaX=6, sigmaY=2.2)

    white, grey = "white", "#d0d0d0"
    fig, ax = plt.subplots(figsize=(3.6, 1.85), facecolor="black")
    ax.set_facecolor("black")
    segments, level = [], []
    for p in pieces:
        for a in range(0, length, 4):
            q = slice(a, a + 5)
            if np.isfinite(p[q]).all():
                segments.append(np.column_stack([x[q], p[q]]))
                level.append(count[int((p[a + 2] - low) / (high - low) * rows), a + 2])
    level = np.sqrt(np.array(level))
    level = (level - level.min()) / (np.percentile(level, 97) - level.min())
    order = np.argsort(level)
    ax.add_collection(LineCollection([segments[i] for i in order], linewidths=1.1,
                                     colors=COLOURS(np.clip(level[order], 0, 1)),
                                     capstyle="round", zorder=3))
    for v in (1, 2, 3):
        ax.axhline(v, color=white, lw=0.5, ls=(0, (1, 2)), alpha=0.45, zorder=1)
    ax.axhline(0, color=white, lw=0.7, ls=(0, (3, 2)), alpha=0.7, zorder=1)

    arrow = dict(arrowstyle="<->", color=white, lw=1.4, mutation_scale=9, shrinkA=0, shrinkB=0)
    at = lambda u: (u - offset / points) * T
    ax.annotate("", (at(centre), top), (at(centre), bottom), arrowprops=arrow, zorder=6)
    ax.annotate("", (at(left), VTH), (at(right), VTH), arrowprops=arrow, zorder=6)
    digits = 1 if T > 5 else 2
    ax.set_title(f"Eye height {height:.1f} V,  width {width*T:.{digits}f} \u00b5s ({width:.2f} UI)",
                 fontsize=9, color=white)
    ax.set_xlim(0, span * T)
    ax.set_ylim(low, high)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Time (\u00b5s)", fontsize=8.5, color=grey)
    ax.set_ylabel("Voltage (V)", fontsize=8.5, color=grey)
    ax.tick_params(colors=grey, length=2, labelsize=8.5)
    for side in ax.spines.values():
        side.set_color("#777777")
    fig.tight_layout(pad=0.5)
    fig.savefig(folder / f"scope_eye_{name}.png", dpi=450, facecolor="black")
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    for name in PHOTOS:
        plot(folder, name)
