"""Figure style (AGU), saving, labels and annotations, and the colours shared by the figures."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap

MM_TO_IN = 1 / 25.4


def apply_agu_style(font_size=8, title_delta=1, tick_delta=0, mathtext_font='Calibri'):
    """Reset rcParams, then apply AGU submission specs: Calibri, no hairlines (AGU rejects
    lines < 0.5 pt), editable text in vector output and 300 ppi raster output.

    title_delta : added to font_size for figure titles.
    tick_delta : added to font_size for tick and legend labels.
    """
    tick_size = font_size + tick_delta
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({
        'font.size': font_size,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Calibri', 'Helvetica', 'DejaVu Sans'],
        'axes.labelsize': font_size,
        'axes.titlesize': font_size,
        'xtick.labelsize': tick_size,
        'ytick.labelsize': tick_size,
        'legend.fontsize': tick_size,
        'legend.frameon': False,
        'figure.titlesize': font_size + title_delta,
        'figure.labelsize': font_size,
        'mathtext.fontset': 'custom',
        'mathtext.rm': mathtext_font,
        'mathtext.it': f'{mathtext_font}:italic',
        'mathtext.bf': f'{mathtext_font}:bold',
        'axes.linewidth': 0.5,
        'lines.linewidth': 0.75,
        'grid.linewidth': 0.4,
        'xtick.major.width': 0.5,
        'ytick.major.width': 0.5,
        'xtick.minor.width': 0.35,
        'ytick.minor.width': 0.35,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'figure.dpi': 150,
        'savefig.dpi': 300,
    })


def save_agu_figure(fig, path_stem, formats=('png', 'pdf'), dpi=300, transparent=True):
    """Save a figure at exactly its figsize, one file per format (path_stem has no extension).

    Deliberately not bbox_inches='tight', which re-crops the figure so it no longer has the
    requested (AGU) width. Use constrained_layout instead; this warns if an artist still sticks
    out of the figure, as it would be clipped.
    """
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())   # inches
    w_in, h_in = fig.get_size_inches()
    overflow_in = {'left': -tight.x0, 'bottom': -tight.y0, 'right': tight.x1 - w_in, 'top': tight.y1 - h_in}
    overflow_mm = {k: v * 25.4 for k, v in overflow_in.items() if v * 25.4 > 0.1}
    if overflow_mm:
        print("  WARNING: content extends outside the figure and will be clipped: "
              + ", ".join(f"{k} {v:.1f} mm" for k, v in overflow_mm.items()))

    for ext in formats:
        fig.savefig(f"{path_stem}.{ext}", dpi=dpi, transparent=transparent)
    print(f"Saved {w_in * 25.4:.0f} x {h_in * 25.4:.0f} mm: {path_stem}.[{', '.join(formats)}]")


def colorbar_extend(*mappables):
    """'neither', 'min', 'max' or 'both': the colorbar gets a triangle at each end where the
    visible data fall outside the colour limits (norm.vmin / norm.vmax) of the mappables.

    Call after the axes limits are set: map faces (PolyCollection, e.g. from ugrid.plot) whose
    centre lies outside the axes view are ignored. NaN / masked values are ignored.
    """
    below = above = False
    for m in mappables:
        values = np.ma.masked_invalid(np.ma.asarray(m.get_array(), dtype=float)).ravel()
        paths = m.get_paths() if hasattr(m, 'get_paths') else []
        if m.axes is not None and len(paths) == values.size:
            (x0, x1), (y0, y1) = sorted(m.axes.get_xlim()), sorted(m.axes.get_ylim())
            centres = np.array([p.vertices.mean(axis=0) for p in paths])
            in_view = ((centres[:, 0] >= x0) & (centres[:, 0] <= x1)
                       & (centres[:, 1] >= y0) & (centres[:, 1] <= y1))
            values = values[in_view]
        values = values.compressed()
        if values.size == 0:
            continue
        vmin, vmax = m.norm.vmin, m.norm.vmax
        tol = 1e-9 * abs(vmax - vmin)
        below |= values.min() < vmin - tol
        above |= values.max() > vmax + tol
    return {(False, False): 'neither', (True, False): 'min',
            (False, True): 'max', (True, True): 'both'}[(below, above)]


def add_direct_labels(ax, curves, min_sep_frac=0.09, x_offset=6, boxed=True):
    """Label each line right of its last finite point instead of using a legend.

    curves : list of (x_data, y_data, text, color)
    min_sep_frac : minimum vertical gap between labels, as a fraction of the y-range
    x_offset : gap between line end and label [points]
    """
    entries = []
    for x_data, y_data, text, color in curves:
        finite = np.isfinite(y_data)
        if finite.any():
            entries.append([x_data[finite][-1], y_data[finite][-1], text, color])
    if not entries:
        return

    # push overlapping labels apart, then shift the stack down if it left the axes
    y_lo, y_hi = ax.get_ylim()
    min_gap = min_sep_frac * (y_hi - y_lo)
    entries.sort(key=lambda e: e[1])
    for i in range(1, len(entries)):
        if entries[i][1] - entries[i - 1][1] < min_gap:
            entries[i][1] = entries[i - 1][1] + min_gap
    y_top = y_hi - 0.5 * min_gap
    if entries[-1][1] > y_top:
        entries[-1][1] = y_top
        for i in range(len(entries) - 2, -1, -1):
            entries[i][1] = min(entries[i][1], entries[i + 1][1] - min_gap)

    bbox = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75) if boxed else None
    for x_end, y_end, text, color in entries:
        ax.annotate(text, xy=(x_end, y_end), xytext=(x_offset, 0), textcoords="offset points",
                    color=color, ha="left", va="center", bbox=bbox,
                    clip_on=False, annotation_clip=False)
    ax.set_xmargin(0.1)


def terrain_colormap():
    """Bed level: deep blue (channels) - white - yellow - green (land)."""
    colors = [
        (0.00, "#000066"), (0.10, "#0000ff"), (0.30, "#00ffff"),
        (0.40, "#00ffff"), (0.50, "#fcfcfc"), (0.60, "#f3df91"),
        (0.75, "#ffd000"), (0.90, "#228B22"), (1.00, "#006400"),
    ]
    return LinearSegmentedColormap.from_list("custom_terrain", colors)



def format_number(value):
    """'3' for 3.0, '2.5' for 2.5 (labels of R_peak and n_peaks)."""
    return str(int(value)) if value == int(value) else str(value)


def rpeak_colors(pm_values):
    """{R_peak: colour} on the Blues palette, light (lowest) to dark (highest), as in all figures."""
    pm_values = sorted(pm_values)
    n = max(len(pm_values) - 1, 1)
    return {pm: plt.cm.Blues(0.35 + 0.55 * i / n) for i, pm in enumerate(pm_values)}


def value_at(x, y, x_query):
    """y of a profile at x_query, linearly interpolated over its finite points."""
    ok = np.isfinite(y)
    return np.interp(x_query, np.asarray(x)[ok], np.asarray(y)[ok])


def label_line(ax, x, y, text, color, x_label, offset_pt, ha, fontsize):
    """Direct label of the line (x, y) at x_label, offset by offset_pt (dx, dy) [points]; a
    leader line is drawn when the offset is larger than a few points."""
    dx, dy = offset_pt
    leader = dict(arrowstyle='-', color=color, linewidth=0.6, shrinkA=1, shrinkB=0) \
        if np.hypot(dx, dy) > 8 else None
    ax.annotate(text, (x_label, value_at(x, y, x_label)), xytext=(dx, dy), textcoords='offset points',
                ha=ha, va='bottom' if dy > 0 else 'top', color=color, fontsize=fontsize,
                arrowprops=leader)


def change_arrow(ax, x_from, x_to, y, text, color, text_dy=0.05):
    """Horizontal arrow from x_from to x_to at y, with text centred just below it (on a white
    box). Returns the text artist."""
    ax.annotate('', xy=(x_to, y), xytext=(x_from, y),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=0.8, mutation_scale=6,
                                shrinkA=0, shrinkB=0), zorder=5)
    return ax.text(0.5 * (x_from + x_to), y - text_dy, text, ha='center', va='top', color=color, zorder=6,
                   bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.5))


def keep_texts_inside_axes(fig, texts, pad_px=2):
    """Shift texts horizontally so they stay inside their axes (call after the final layout)."""
    fig.canvas.draw()
    for t in texts:
        ax = t.axes
        bb, ab = t.get_window_extent(), ax.get_window_extent()
        dx_px = max(ab.x0 + pad_px - bb.x0, 0) - max(bb.x1 - (ab.x1 - pad_px), 0)
        if dx_px:
            x_disp, y_disp = ax.transData.transform(t.get_position())
            t.set_position(ax.transData.inverted().transform((x_disp + dx_px, y_disp)))


def readable_text_color(color, min_contrast=3.0):
    """color, darkened until it reaches min_contrast (WCAG) on white: for text in a line colour."""
    rgb = np.array(mcolors.to_rgb(color))
    for _ in range(20):
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        if 1.05 / (lin @ [0.2126, 0.7152, 0.0722] + 0.05) >= min_contrast:
            break
        rgb = rgb * 0.92
    return tuple(rgb)
