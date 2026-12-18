import numpy as np
import matplotlib.pyplot as plt

# ---------- Задача: x' = t^3 + exp(-x), x(2) = 0 ----------
a, b = 2.0, 2.4
x0 = 0.0
steps = [0.2, 0.1, 0.05]


def f(t, x):
    x_clip = np.clip(x, -50.0, 50.0)
    return t**3 + np.exp(-x_clip)


def make_grid(a_val, b_val, h):
    n = int(round((b_val - a_val) / h))
    t = a_val + h * np.arange(n + 1)
    t[-1] = b_val
    return n, t


def rk4_step(t, x, h):
    k1 = f(t, x)
    k2 = f(t + h / 2.0, x + h * k1 / 2.0)
    k3 = f(t + h / 2.0, x + h * k2 / 2.0)
    k4 = f(t + h, x + h * k3)
    return x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def euler(h, a_val=a, b_val=b, x_init=x0):
    n, t = make_grid(a_val, b_val, h)
    x = np.zeros(n + 1, dtype=float)
    x[0] = x_init
    for i in range(n):
        hi = t[i + 1] - t[i]
        x[i + 1] = x[i] + hi * f(t[i], x[i])
    return t, x


def rk4(h, a_val=a, b_val=b, x_init=x0):
    n, t = make_grid(a_val, b_val, h)
    x = np.zeros(n + 1, dtype=float)
    x[0] = x_init
    for i in range(n):
        hi = t[i + 1] - t[i]
        x[i + 1] = rk4_step(t[i], x[i], hi)
    return t, x


def nystrom3_multistep(h, a_val=a, b_val=b, x_init=x0):
    """Классический явный 3-шаговый метод Нюстрема 3-го порядка с разгоном по RK4."""
    n, t = make_grid(a_val, b_val, h)
    x = np.zeros(n + 1, dtype=float)
    x[0] = x_init

    for i in range(min(2, n)):
        hi = t[i + 1] - t[i]
        x[i + 1] = rk4_step(t[i], x[i], hi)

    for i in range(2, n):
        hi = t[i + 1] - t[i]
        f_k = f(t[i], x[i])
        f_k1 = f(t[i - 1], x[i - 1])
        f_k2 = f(t[i - 2], x[i - 2])
        x[i + 1] = x[i - 1] + (hi / 3.0) * (7.0 * f_k - 2.0 * f_k1 + f_k2)
    return t, x


methods = {
    "Эйлер": euler,
    "Рунге-Кутта 4": rk4,
    "Нюстрем 3 (классич.)": nystrom3_multistep,
}


def reference_solution(t_eval, h_ref=1e-4):
    """Эталонное решение x_ref(t_eval), посчитанное RK4 на мелкой сетке."""
    t_max = float(np.max(t_eval))
    t_grid, x_grid = rk4(h_ref, a_val=a, b_val=t_max, x_init=x0)
    return np.interp(t_eval, t_grid, x_grid)


def residual_midpoint(t, x):
    """Разностная невязка ОДУ на середине шага: max |dx/dt - f(t_m, x_m)|."""
    dt = np.diff(t)
    slope = np.diff(x) / dt
    tm = 0.5 * (t[1:] + t[:-1])
    xm = 0.5 * (x[1:] + x[:-1])
    return np.max(np.abs(slope - f(tm, xm)))


print("Метод                | шаг   | невязка (mid) | err_ref    | finite | min        | max")
print("-" * 92)
for name, method in methods.items():
    for h in steps:
        t, x = method(h)
        err_ref = np.max(np.abs(x - reference_solution(t)))
        finite = np.isfinite(x).all()
        print(
            f"{name:20s} | {h:<5} | {residual_midpoint(t, x):12.2e} | "
            f"{err_ref:10.2e} | {str(finite):6s} | {np.nanmin(x):10.3e} | {np.nanmax(x):10.3e}"
        )

t_ref_grid = np.linspace(a, b, 400)
x_ref_grid = reference_solution(t_ref_grid)

# 1. Графики решений с разными шагами + эталон
styles_h = {
    0.2: ("o-", 1.5, 2),
    0.1: ("o--", 2.2, 4),
    0.05: ("o:", 1.8, 3),
}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, method) in zip(axes, methods.items()):
    for h in steps:
        t, x = method(h)
        fmt, lw, zo = styles_h[h]
        ax.plot(t, x, fmt, ms=4, lw=lw, zorder=zo, label=f"h = {h}")
    ax.plot(t_ref_grid, x_ref_grid, "k-", lw=2.2, zorder=6, label="Эталон (RK4, h=1e-4)")
    ax.set_title(name)
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    ax.grid(True)
    ax.legend()
plt.tight_layout()
plt.savefig("graph1_methods.png", dpi=130, bbox_inches="tight")
plt.close()

# 2. Сравнение методов при h = 0.1 + эталон
h_cmp = 0.1
method_styles = {
    "Эйлер": ("C0", "o-", 1.8, 2),
    "Рунге-Кутта 4": ("C1", "s--", 2.5, 5),
    "Нюстрем 3 (классич.)": ("C2", "^:", 2.0, 4),
}
plt.figure(figsize=(7, 5))
for name, method in methods.items():
    t, x = method(h_cmp)
    color, fmt, lw, zo = method_styles[name]
    plt.plot(t, x, fmt, color=color, ms=5, lw=lw, zorder=zo, label=name)
plt.plot(t_ref_grid, x_ref_grid, "k-", lw=2.2, zorder=6, label="Эталон (RK4, h=1e-4)")
plt.title(f"Сравнение методов, h = {h_cmp}")
plt.xlabel("t")
plt.ylabel("x")
plt.grid(True)
plt.legend()
plt.savefig("graph2_compare.png", dpi=130, bbox_inches="tight")
plt.close()

# 3. Невязка в зависимости от шага
hs = [0.2, 0.1, 0.05, 0.025, 0.0125]
plt.figure(figsize=(7, 4.5))
for name, method in methods.items():
    ress = [residual_midpoint(*method(h)) for h in hs]
    plt.loglog(hs, ress, "o-", label=name)
plt.title("Разностная невязка ОДУ (середина шага)")
plt.xlabel("h")
plt.ylabel("невязка")
plt.grid(True, which="both")
plt.legend()
plt.savefig("graph3_residual.png", dpi=130, bbox_inches="tight")
plt.close()

# 3b. Фактическая погрешность относительно эталона
plt.figure(figsize=(7, 4.5))
for name, method in methods.items():
    errs = []
    for h in hs:
        t, x = method(h)
        errs.append(np.max(np.abs(x - reference_solution(t))))
    plt.loglog(hs, errs, "o-", label=name)
plt.title("Максимальная погрешность относительно эталона")
plt.xlabel("h")
plt.ylabel("max |x - x_ref|")
plt.grid(True, which="both")
plt.legend()
plt.savefig("graph3_error_ref.png", dpi=130, bbox_inches="tight")
plt.close()

# ---------- Ряд (метод неопределённых коэффициентов) ----------
N = 12
p = [8, 12, 6, 1] + [0] * N
c = [x0]
bb = [np.exp(-x0)]
for n in range(N):
    c.append((p[n] + bb[n]) / (n + 1))
    m = n + 1
    bb.append(-sum(k * c[k] * bb[m - k] for k in range(1, m + 1)) / m)

print("\nКоэффициенты ряда c1..c6:", [round(float(v), 4) for v in c[1:7]])


def series(t, terms):
    terms = min(terms, len(c) - 1)
    u = t - a
    return sum(c[k] * (u**k) for k in range(terms + 1))


def series_residual(terms, t_end):
    terms = min(terms, len(c) - 1)
    tt = np.linspace(a, t_end, 500)
    u = tt - a
    xs = series(tt, terms)
    dxs = sum(k * c[k] * (u ** (k - 1)) for k in range(1, terms + 1))
    return np.max(np.abs(dxs - f(tt, xs)))


fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, t_end in [(axes[0], 2.25), (axes[1], 2.4)]:
    tt = np.linspace(a, t_end, 300)
    for terms in [1, 2, 3, 4, 5, 6]:
        ax.plot(tt, series(tt, terms), label=f"{terms} чл.")
    ax.plot(tt, reference_solution(tt), "k--", lw=2.2, zorder=10, label="Эталон")
    ax.set_title(f"Ряд, отрезок [2; {t_end}]")
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    ax.grid(True)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("graph4_series.png", dpi=130, bbox_inches="tight")
plt.close()

print("\nНевязка ряда на [2; 2.25]:")
for terms in [1, 2, 3, 4, 5, 6]:
    print(f"  {terms} чл.: {series_residual(terms, 2.25):.2e}")

print("\nНевязка ряда на [2; 2.4]:")
for terms in [1, 2, 3, 4, 5, 6]:
    print(f"  {terms} чл.: {series_residual(terms, 2.4):.2e}")
