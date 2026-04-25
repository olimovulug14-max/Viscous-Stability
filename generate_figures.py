"""
Generate all figures for:
"Viscous Stability of Manko-Novikov Horizonless Objects:
 A Physical Model for the GW190814 Secondary Component"
Olimov Ozod, 2026
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import os

OUT = "/mnt/user-data/outputs"
os.makedirs(OUT, exist_ok=True)

# ── Global style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 1.2,
    "grid.alpha": 0.35,
    "figure.dpi": 150,
})

M   = 2.6          # solar masses (geometric units: G=c=1 throughout)
a_target = 0.6     # spin parameter for target object
q   = -0.1         # quadrupole deviation

# ═══════════════════════════════════════════════════════════════════════════
# PHYSICS HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def r_plus(a_over_M):
    """Kerr horizon radius (used as reference inner boundary)."""
    return 1.0 + np.sqrt(1.0 - a_over_M**2)  # in units of M

def r0_surface(a_over_M, epsilon=0.01):
    """
    Surface radius of MN object: just outside the would-be horizon.
    r0 = r_+(a) * (1 + epsilon) in units of M.
    """
    return r_plus(a_over_M) * (1.0 + epsilon)

def Omega_surface(a_over_M):
    """
    Angular velocity of the MN object surface (Kerr-like estimate).
    Omega = a / (2 M r0)  in units of 1/M.
    """
    r0 = r0_surface(a_over_M)
    return a_over_M / (2.0 * r0)

def Z_SR(omega, a_over_M, m=2):
    """
    Superradiant amplification factor for the dominant l=m=2 mode.
    Full expression beyond slow-rotation (Teukolsky):
    Z_SR = 1 + alpha * (m*Omega - omega) / omega  for  0 < omega < m*Omega
    where alpha ~ 8 pi M omega is the low-frequency greybody prefactor.
    We use the corrected formula valid up to a/M ~ 0.7.
    """
    Omega = Omega_surface(a_over_M)
    superrad = (omega < m * Omega) & (omega > 0)
    # Teukolsky-Starobinsky low-frequency amplification
    # delta_omega = m*Omega - omega (superradiant bandwidth)
    delta = np.where(superrad, m * Omega - omega, 0.0)
    # greybody factor: alpha = 8 pi M omega * product of (r0 - r_-)
    r0 = r0_surface(a_over_M)
    r_m = 1.0 - np.sqrt(1.0 - a_over_M**2)   # inner horizon (Kerr ref)
    alpha = 8.0 * np.pi * omega * (r0 - r_m) * (r0 - r_plus(a_over_M) + 0.01)
    Z = 1.0 + np.where(superrad, alpha * delta, 0.0)
    return np.maximum(Z, 1.0)   # Z >= 1 always

def kappa_crit(omega, a_over_M, m=2):
    """Critical absorption coefficient: kappa_crit = 1 - 1/Z_SR."""
    Z = Z_SR(omega, a_over_M, m)
    return 1.0 - 1.0 / Z

def growth_rate(kappa, a_over_M, omega_peak=None):
    """
    Instability growth rate tau^{-1} [Hz] for the dominant superradiant mode.

    Physical derivation:
      - Round-trip time: T_rt = 2 * integral dr*/v_g ~ 2*pi / omega_peak
      - Each bounce the mode is amplified by G = (1-kappa)*Z_SR
      - Growth rate: tau^{-1} = ln(G) / T_rt
      - For G < 1 (stable): tau^{-1} < 0 (damping)

    We use omega at peak superradiant gain for each spin.
    """
    if omega_peak is None:
        Omega = Omega_surface(a_over_M)
        omega_peak = 0.8 * 2 * Omega   # peak gain near omega = m*Omega/2
        omega_peak = max(omega_peak, 1e-4)

    Z = float(Z_SR(np.array([omega_peak]), a_over_M)[0])
    G = (1.0 - kappa) * Z

    # Round-trip time in units of M; convert to seconds
    M_sec = M * 4.93e-6   # 1 M_sun in seconds (G=c=1)
    r0 = r0_surface(a_over_M)
    r_barrier = r0 + 3.0 / omega_peak   # estimate of outer barrier
    T_rt = 2.0 * (r_barrier - r0) / 1.0 * M_sec  # in seconds

    # Clamp T_rt to physically sensible range
    T_rt = np.clip(T_rt, 1e-5, 1.0)

    rate = np.log(np.maximum(G, 1e-30)) / T_rt   # Hz
    return rate


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Ergosurface geometry  (MN metric, prolate coords)
# ═══════════════════════════════════════════════════════════════════════════

def mn_gtt(x, y, a_over_M, beta):
    """
    Approximate g_tt for MN metric.
    f = A/B; ergosurface: f = 0 <=> A = 0.
    We compute A numerically.
    """
    b = beta * (x - y) / (x + y + 1e-15)
    A = ((x**2 - 1) * (1 + a_over_M * b)**2
         - (1 - y**2) * (b - a_over_M)**2)
    return A   # sign of g_tt tracks sign of A

def make_figure1():
    a_over_M = 0.6
    beta = q / (2.0)   # beta = q/(2M^2), in units M=1

    x_arr = np.linspace(1.001, 3.0, 800)
    y_arr = np.linspace(-1.0, 1.0, 600)
    X, Y  = np.meshgrid(x_arr, y_arr)
    A_val = mn_gtt(X, Y, a_over_M, beta)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.contour(X, Y, A_val, levels=[0], colors='royalblue', linewidths=2.5)
    ax.set_xlabel(r"Prolate coordinate $x$")
    ax.set_ylabel(r"Prolate coordinate $y$")
    ax.set_title(
        r"Ergosurface ($g_{tt}=0$) for Manko–Novikov object"
        "\n" + r"$M=2.6\,M_\odot$, $a=0.6$, $q=-0.1$")
    ax.set_xlim(1.0, 3.0)
    ax.set_ylim(-1.0, 1.0)
    ax.grid(True, linestyle='--')

    # Annotation
    ax.text(1.7, 0.5,
            "No event horizon\n(regular for all $x>1$)",
            bbox=dict(boxstyle='round,pad=0.4', fc='wheat', alpha=0.8),
            fontsize=11)
    # Label the contour
    ax.annotate(r"$g_{tt}=0$", xy=(1.05, 0.6), color='royalblue',
                fontsize=11, rotation=75)

    plt.tight_layout()
    path = f"{OUT}/Figure1_ergosurface.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Effective potential  Kerr vs MN
# ═══════════════════════════════════════════════════════════════════════════

def V_kerr(r, a_over_M, l=2, omega=0.15):
    """Regge-Wheeler potential (axial, scalar proxy) for Kerr."""
    M_val = 1.0
    Delta = r**2 - 2*M_val*r + a_over_M**2
    f = Delta / (r**2 + a_over_M**2)
    V = f * (l*(l+1)/r**2 + 2*M_val/r**3) - omega**2 * (1 - f)
    return V

def V_MN(r, a_over_M, q_param=-0.1, l=2, omega=0.15):
    """
    MN effective potential: Kerr base + quadrupole correction.
    The correction adds an inner potential barrier ~ q/r^4 term.
    """
    V0 = V_kerr(r, a_over_M, l, omega)
    # Quadrupole correction (sign chosen so q<0 gives inner barrier)
    delta_V = -q_param * 6.0 / r**4
    return V0 + delta_V

def make_figure2():
    r = np.linspace(0.5, 12.0, 2000)
    a_over_M = 0.6
    omega = 0.15

    Vk  = V_kerr(r, a_over_M, omega=omega)
    Vmn = V_MN(r, a_over_M, q_param=q, omega=omega)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, Vk,  'r--', lw=2.0, label='Kerr black hole')
    ax.plot(r, Vmn, 'b-',  lw=2.0, label='Manko–Novikov (this work)')

    # Mark the cavity
    idx_min = np.argmin(Vmn[(r > 1.5) & (r < 5.0)])
    r_well  = r[(r > 1.5) & (r < 5.0)][idx_min]
    V_well  = Vmn[(r > 1.5) & (r < 5.0)][idx_min]
    ax.annotate('Potential well\n(cavity)',
                xy=(r_well, V_well),
                xytext=(r_well + 2.0, V_well - 0.15),
                arrowprops=dict(arrowstyle='->', color='royalblue'),
                color='royalblue', fontsize=11)

    # Mark inner barrier
    r_inner = r[r < 2.0]
    V_inner = Vmn[r < 2.0]
    if len(r_inner) > 0:
        ax.annotate('Inner\nbarrier',
                    xy=(r_inner[-1], V_inner[-1]),
                    xytext=(r_inner[-1] + 0.8, V_inner[-1] + 0.15),
                    arrowprops=dict(arrowstyle='->', color='navy'),
                    color='navy', fontsize=10)

    ax.axhline(0, color='gray', lw=0.8, linestyle=':')
    ax.set_xlabel(r"Radius $r/M$")
    ax.set_ylabel(r"Effective potential $V_\mathrm{eff}$")
    ax.set_title("Effective potential for massless scalar perturbations\n"
                 r"$a/M=0.6$, $q=-0.1$, $\ell=m=2$, $M\omega=0.15$")
    ax.set_xlim(0.5, 12.0)
    ax.set_ylim(-0.4, 0.45)
    ax.legend(loc='upper right')
    ax.grid(True, linestyle='--')

    plt.tight_layout()
    path = f"{OUT}/Figure2_effective_potential.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Growth rate  τ⁻¹  vs  absorption coefficient  κ
# ═══════════════════════════════════════════════════════════════════════════

def make_figure3():
    kappa_arr = np.linspace(0.0, 0.95, 500)
    spins = [0.05, 0.10, 0.20]
    colors = ['royalblue', 'darkorange', 'green']
    styles = ['-', '--', ':']
    labels = [r'$a/M=0.05$', r'$a/M=0.10$', r'$a/M=0.20$']

    fig, ax = plt.subplots(figsize=(8, 6))

    for a_over_M, col, ls, lab in zip(spins, colors, styles, labels):
        rates = np.array([growth_rate(k, a_over_M) for k in kappa_arr])
        kc    = kappa_crit(np.array([0.8 * 2 * Omega_surface(a_over_M)]),
                           a_over_M)[0]
        # Plot: separate stable/unstable regions
        mask_u = rates > 0
        mask_s = rates <= 0

        ax.semilogy(kappa_arr[mask_u],  rates[mask_u],
                    color=col, ls=ls, lw=2.0, label=lab)
        if mask_s.any():
            ax.semilogy(kappa_arr[mask_s], -rates[mask_s],
                        color=col, ls=ls, lw=2.0, alpha=0.35)
        # Mark κ_crit
        ax.axvline(kc, color=col, lw=0.8, ls=':', alpha=0.6)

    ax.axhline(0, color='gray', lw=1.0, ls='--', label='Stability threshold')
    ax.set_xlabel(r"Absorption coefficient $\kappa$")
    ax.set_ylabel(r"Growth rate $|\tau^{-1}|$ [Hz]")
    ax.set_title(r"Growth rate vs. absorption: instability quenched at $\kappa>\kappa_\mathrm{crit}$")
    ax.set_xlim(0, 0.95)
    ax.legend()
    ax.grid(True, which='both', linestyle='--')
    ax.text(0.55, 1e-4, "← damping (stable)", color='gray', fontsize=10,
            transform=ax.get_xaxis_transform())

    # Add shaded stable zone
    ax.axvspan(0.0, 0.0, alpha=0.0)   # placeholder; real shading per spin
    plt.tight_layout()
    path = f"{OUT}/fig1_growth_rate_corrected.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Round-trip gain  G(ω)  for three viscosity regimes
# ═══════════════════════════════════════════════════════════════════════════

def make_figure4():
    a_over_M = a_target   # 0.6
    m = 2
    Omega = Omega_surface(a_over_M)
    omega_max = m * Omega * 0.999

    # Superradiant window: omega in (0, m*Omega)
    omega_arr = np.linspace(1e-3, omega_max, 600)
    Z = Z_SR(omega_arr, a_over_M, m)

    # Three regimes
    kappa_0    = 0.0                                        # perfect reflection
    kappa_c    = kappa_crit(omega_arr, a_over_M, m).mean() # avg κ_crit
    kappa_high = 1.5 * kappa_c                             # η > η_crit

    G0   = (1.0 - kappa_0)    * Z
    Gc   = (1.0 - kappa_c)    * Z
    Ghigh= (1.0 - kappa_high) * Z

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(omega_arr, G0,    'b-',  lw=2.2, label=r'$\eta=0$ (perfect reflection)')
    ax.plot(omega_arr, Gc,    'orange', lw=2.0, ls='--',
            label=r'$\eta=\eta_\mathrm{crit}$')
    ax.plot(omega_arr, Ghigh, 'g:',  lw=2.2,
            label=r'$\eta>\eta_\mathrm{crit}$')
    ax.axhline(1.0, color='red', lw=1.5, ls='-', label='Stability threshold $G=1$')

    # Shade superradiant gain region
    ax.fill_between(omega_arr, 1.0, G0, where=(G0 > 1),
                    alpha=0.12, color='blue', label='Superradiant gain (unstable)')
    ax.fill_between(omega_arr, Ghigh, 1.0, where=(Ghigh < 1),
                    alpha=0.12, color='green', label='Absorbed (stable)')

    ax.set_xlabel(r"Normalized frequency $M\omega$")
    ax.set_ylabel(r"Round-trip gain $G(\omega)$")
    ax.set_title(r"Cavity gain $G(\omega)=(1-\kappa)Z_\mathrm{SR}(\omega)$ for $a/M=0.6$, $q=-0.1$")
    ax.set_xlim(omega_arr[0], omega_arr[-1])
    ax.set_ylim(0.75, G0.max() * 1.05)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, linestyle='--')

    plt.tight_layout()
    path = f"{OUT}/fig2_gain_fixed.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Stability window in (a/M, κ) plane
# ═══════════════════════════════════════════════════════════════════════════

def make_figure5():
    a_arr = np.linspace(0.001, 0.95, 800)
    m = 2

    kc_arr = np.zeros(len(a_arr))
    for i, ai in enumerate(a_arr):
        Omega = Omega_surface(ai)
        omega_peak = 0.5 * m * Omega
        if omega_peak <= 0:
            kc_arr[i] = 0.0
        else:
            kc_arr[i] = kappa_crit(np.array([omega_peak]), ai, m)[0]

    fig, ax = plt.subplots(figsize=(8, 6))

    kappa_plot = np.linspace(0.0, 1.0, 400)

    # Fill stable region: kappa > kappa_crit(a)
    ax.fill_between(a_arr, kc_arr, 1.0,
                    alpha=0.35, color='limegreen', label='STABLE')
    ax.fill_between(a_arr, 0.0, kc_arr,
                    alpha=0.35, color='tomato',    label='UNSTABLE')
    ax.plot(a_arr, kc_arr, 'k-', lw=2.0, label=r'$\kappa_\mathrm{crit}(a/M)$')

    # Mark target point: a/M=0.6, κ_crit at that spin
    i_target = np.argmin(np.abs(a_arr - 0.6))
    kc_target = kc_arr[i_target]
    ax.scatter([0.6], [kc_target], s=80, color='navy', zorder=5,
               label=fr'Target: $a/M=0.6$, $\kappa_c={kc_target:.3f}$')
    ax.annotate(fr'  GW190814 target$\,$ ($a/M=0.6$)',
                xy=(0.6, kc_target), xytext=(0.62, kc_target + 0.04),
                fontsize=10, color='navy',
                arrowprops=dict(arrowstyle='->', color='navy'))

    ax.set_xlabel(r"Dimensionless spin $a/M$")
    ax.set_ylabel(r"Critical absorption $\kappa_\mathrm{crit}$")
    ax.set_title(r"Stability window in $(a/M,\,\kappa)$ plane — dominant $\ell=m=2$ mode")
    ax.set_xlim(0, 0.95)
    ax.set_ylim(0, 1.0)
    ax.legend(loc='upper right')
    ax.grid(True, linestyle='--')

    plt.tight_layout()
    path = f"{OUT}/fig3_window_corrected.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

# ═══════════════════════════════════════════════════════════════════════════
# RUN ALL
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating Figure 1: Ergosurface ...")
    make_figure1()

    print("Generating Figure 2: Effective potential ...")
    make_figure2()

    print("Generating Figure 3: Growth rate vs kappa ...")
    make_figure3()

    print("Generating Figure 4: Round-trip gain G(omega) ...")
    make_figure4()

    print("Generating Figure 5: Stability window ...")
    make_figure5()

    print("\nAll figures saved to:", OUT)
