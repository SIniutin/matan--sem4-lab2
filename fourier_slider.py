import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
from pathlib import Path
import sys

L = 3.0
MAX_N = 80
GRID_SIZE = 5000


def f(x):
    x = np.asarray(x)
    return np.where(x < 2.0, x + 1.0, 1.0)


def trapz(y, x):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    return np.trapz(y, x)


def compute_general_coef(max_n):
    t = np.linspace(0.0, L, GRID_SIZE)
    y = f(t)

    a = np.zeros(max_n + 1)
    b = np.zeros(max_n + 1)
    a[0] = 2.0 / L * trapz(y, t)

    for n in range(1, max_n + 1):
        omega = 2.0 * np.pi * n / L
        a[n] = 2.0 / L * trapz(y * np.cos(omega * t), t)
        b[n] = 2.0 / L * trapz(y * np.sin(omega * t), t)

    return a, b


def compute_cosine_coef(max_n):
    t = np.linspace(0.0, L, GRID_SIZE)
    y = f(t)

    a = np.zeros(max_n + 1)
    a[0] = 2.0 / L * trapz(y, t)

    for n in range(1, max_n + 1):
        omega = np.pi * n / L
        a[n] = 2.0 / L * trapz(y * np.cos(omega * t), t)

    return a


def compute_sine_coef(max_n):
    t = np.linspace(0.0, L, GRID_SIZE)
    y = f(t)

    b = np.zeros(max_n + 1)
    for n in range(1, max_n + 1):
        omega = np.pi * n / L
        b[n] = 2.0 / L * trapz(y * np.sin(omega * t), t)

    return b


def general_sum(x, n, a, b):
    result = np.full_like(x, a[0] / 2.0, dtype=float)
    for k in range(1, n + 1):
        omega = 2.0 * np.pi * k / L
        result += a[k] * np.cos(omega * x) + b[k] * np.sin(omega * x)
    return result


def cosine_sum(x, n, a):
    result = np.full_like(x, a[0] / 2.0, dtype=float)
    for k in range(1, n + 1):
        omega = np.pi * k / L
        result += a[k] * np.cos(omega * x)
    return result


def sine_sum(x, n, b):
    result = np.zeros_like(x, dtype=float)
    for k in range(1, n + 1):
        omega = np.pi * k / L
        result += b[k] * np.sin(omega * x)
    return result


def save_report_plots():
    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)

    general_a, general_b = compute_general_coef(MAX_N)
    cosine_a = compute_cosine_coef(MAX_N)
    sine_b = compute_sine_coef(MAX_N)

    x = np.linspace(0.0, L, 1200)
    y = f(x)
    modes = {
        "general": ("Общий ряд", lambda n: general_sum(x, n, general_a, general_b)),
        "cosine": ("Ряд по косинусам", lambda n: cosine_sum(x, n, cosine_a)),
        "sine": ("Ряд по синусам", lambda n: sine_sum(x, n, sine_b)),
    }

    for mode, (title, series) in modes.items():
        for n in (3, 10, 30):
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.plot(x, y, "k--", linewidth=2, label="f(x)")
            ax.plot(x, series(n), color="#1f77b4", linewidth=2, label=f"S_{n}(x)")
            ax.axvline(2.0, color="gray", alpha=0.35, linestyle=":")
            ax.set_title(f"{title}, N={n}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_xlim(0.0, L)
            ax.set_ylim(-0.5, 4.0)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right")
            fig.tight_layout()
            fig.savefig(images_dir / f"{mode}_N{n}.png", dpi=200)
            plt.close(fig)


general_a, general_b = compute_general_coef(MAX_N)
cosine_a = compute_cosine_coef(MAX_N)
sine_b = compute_sine_coef(MAX_N)

x = np.linspace(0.0, L, 1200)
y = f(x)

fig, ax = plt.subplots(figsize=(10, 6))
plt.subplots_adjust(left=0.12, bottom=0.27)

initial_n = 10
initial_mode = "Общий"

(function_line,) = ax.plot(x, y, "k--", linewidth=2, label="f(x)")
(sum_line,) = ax.plot(
    x,
    general_sum(x, initial_n, general_a, general_b),
    color="#1f77b4",
    linewidth=2,
    label=f"S_{initial_n}(x)",
)

ax.axvline(2.0, color="gray", alpha=0.35, linestyle=":")
ax.set_title("Частичные суммы ряда Фурье")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_xlim(0.0, L)
ax.set_ylim(-0.5, 4.0)
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right")

slider_ax = fig.add_axes((0.18, 0.12, 0.68, 0.04))
n_slider = Slider(
    ax=slider_ax,
    label="N",
    valmin=1,
    valmax=MAX_N,
    valinit=initial_n,
    valstep=1,
)

radio_ax = fig.add_axes((0.02, 0.34, 0.12, 0.18))
mode_buttons = RadioButtons(radio_ax, ("Общий", "Косинусы", "Синусы"))

def get_series_values(mode, n):
    if mode == "Общий":
        return general_sum(x, n, general_a, general_b)
    if mode == "Косинусы":
        return cosine_sum(x, n, cosine_a)
    return sine_sum(x, n, sine_b)

def update(_):
    n = int(n_slider.val)
    mode = mode_buttons.value_selected
    sum_line.set_ydata(get_series_values(mode, n))
    sum_line.set_label(f"S_{n}(x), {mode.lower()}")
    ax.legend(loc="upper right")
    fig.canvas.draw_idle()

n_slider.on_changed(update)
mode_buttons.on_clicked(update)

plt.show()
