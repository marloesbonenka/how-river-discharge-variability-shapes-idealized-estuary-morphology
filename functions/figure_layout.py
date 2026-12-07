"""Axes placed in inches and panel labels, for the figures that are laid out at their print size."""
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

KM_FORMATTER = FuncFormatter(lambda v, pos: f"{v / 1000:g}")   # model coordinates [m] -> km


def add_axes_inches(fig, x, y, width, height, from_top=True, **kwargs):
    """Axes at x [in] from the left edge and y [in] below the top edge of the figure
    (from_top=False: y above the bottom edge)."""
    fig_w, fig_h = fig.get_size_inches()
    bottom = fig_h - y - height if from_top else y
    return fig.add_axes([x / fig_w, bottom / fig_h, width / fig_w, height / fig_h], **kwargs)


def panel_letter(ax, letter, background=False):
    """AGU panel label: lowercase letter in parentheses, top left inside the axes."""
    bbox = dict(fc="white", ec="none", alpha=0.8, pad=1.0) if background else None
    ax.text(0.015, 0.95, f"({letter})", transform=ax.transAxes, ha="left", va="top", bbox=bbox)


def panel_title(ax, letter, title):
    """Panel letter and title above the axes, left aligned."""
    ax.set_title(f"({letter})  {title}", loc='left', pad=4)


def corner_label(ax, text):
    """Text in the top right corner inside the axes."""
    ax.text(0.99, 0.95, text, transform=ax.transAxes, ha="right", va="top")


def format_map(ax, xlim, ylim, show_x, show_y=True, y_ticks=(6_000, 7_500, 9_000), x_tick_step=5_000):
    """Map axes in model coordinates [m] labelled in km; tick labels only where requested
    (fixed y ticks, so the labels of stacked maps do not clash)."""
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title("")
    ax.set_xlabel("x [km]" if show_x else "")
    ax.set_ylabel("y [km]" if show_y else "")
    ax.xaxis.set_major_locator(MultipleLocator(x_tick_step))
    ax.yaxis.set_major_locator(FixedLocator(list(y_ticks)))
    ax.xaxis.set_major_formatter(KM_FORMATTER)
    ax.yaxis.set_major_formatter(KM_FORMATTER)
    ax.tick_params(labelbottom=show_x, labelleft=show_y)
