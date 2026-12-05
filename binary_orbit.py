"""Shared code for the circumbinary-planet stability study (restricted three-body problem).

Every function here is taken unchanged from the notebooks, where it is explained. The notebooks
import from this module so that each one can be run on its own.
"""
import os, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from types import SimpleNamespace
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, zoom
from IPython.display import Image, display


class params:
  M1 = 1.9e30 # kg
  M2 = 0.5 * M1 # kg
  a = 1.49e11 # m
  G = 6.67e-11 # Gravitation constant, m^3 kg^-1 s^-2

# Classification settings
R_STAR = 0.05 * 1.49e11   # m, collision radius around each star (fixed in metres, deliberately exaggerated)
R_ESC  = 10 * 1.49e11     # m, escape radius used in the single-trajectory runs (10 a for the default binary)
STABLE, ESCAPE, COLLISION = 0, 1, 2


def ang_freq(params=params):
  return np.sqrt(params.G*(params.M1+params.M2)/params.a**3)


def orb_period(params=params):
  return 2*np.pi/ang_freq(params)


def star_positions(t, params=params):
  omega = ang_freq(params)

  r1 = params.M2/(params.M1+params.M2) * params.a
  r2 = params.M1/(params.M1+params.M2) * params.a

  theta = omega * t

  r1_vec = -r1 * np.array([np.cos(theta), np.sin(theta)])
  r2_vec =  r2 * np.array([np.cos(theta), np.sin(theta)])

  return r1_vec, r2_vec


def gravitational_acceleration(rp, r1, r2, params=params):
  # rp can be a single position (2,) or many planets (N, 2)
  d1 = rp - r1
  d2 = rp - r2

  distance_1 = np.linalg.norm(d1, axis=-1, keepdims=True)
  distance_2 = np.linalg.norm(d2, axis=-1, keepdims=True)

  a1 = - (params.G * params.M1 / distance_1**3) * d1
  a2 = - (params.G * params.M2 / distance_2**3) * d2

  return a1 + a2


def derivatives(t, Y, params=params):
  x, y, vx, vy = Y[..., 0], Y[..., 1], Y[..., 2], Y[..., 3]

  rp = np.stack([x, y], axis=-1)

  r1, r2 = star_positions(t, params)
  ap = gravitational_acceleration(rp, r1, r2, params)

  return np.stack([vx, vy, ap[..., 0], ap[..., 1]], axis=-1)


def rk4(derivatives, t0, Y0, dt, params=params):

    k1 = derivatives(t0, Y0, params)
    k2 = derivatives(t0 + dt/2, Y0 + dt*k1/2, params)
    k3 = derivatives(t0 + dt/2, Y0 + dt*k2/2, params)
    k4 = derivatives(t0 + dt, Y0 + dt*k3, params)

    Y1 = Y0 + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

    return Y1


def euler(derivatives, t0, Y0, dt, params=params):
    return Y0 + dt * derivatives(t0, Y0, params)


def leapfrog(derivatives, t0, Y0, dt, params=params):
    pos, vel = Y0[..., :2], Y0[..., 2:]
    acc0 = derivatives(t0, Y0, params)[..., 2:]
    vel_half = vel + 0.5 * dt * acc0
    pos_new = pos + dt * vel_half
    Y_mid = np.concatenate([pos_new, vel_half], axis=-1)
    acc1 = derivatives(t0 + dt, Y_mid, params)[..., 2:]
    vel_new = vel_half + 0.5 * dt * acc1
    return np.concatenate([pos_new, vel_new], axis=-1)


def specific_energy(Y, r1, r2, params=params):
    rp = Y[..., :2]
    vx, vy = Y[..., 2], Y[..., 3]
    d1 = np.linalg.norm(rp - r1, axis=-1)
    d2 = np.linalg.norm(rp - r2, axis=-1)
    kinetic = 0.5 * (vx**2 + vy**2)
    potential = -params.G * params.M1 / d1 - params.G * params.M2 / d2
    return kinetic + potential


def jacobi(Y, r1, r2, params=params):
    omega = ang_freq(params)
    Lz = Y[..., 0] * Y[..., 3] - Y[..., 1] * Y[..., 2]
    return specific_energy(Y, r1, r2, params) - omega * Lz


def circular_ic(r0, sense, params=params):
    v = np.sqrt(params.G * (params.M1 + params.M2) / r0)
    return np.array([r0, 0.0, 0.0, sense * v])


def simulate(Y0, t_final, dt, params=params, stepper=rk4, R_coll=None, r_esc=None):

    n = int(round(t_final / dt))
    dt = t_final / n

    t_arr = np.zeros(n + 1)
    Y_arr = np.zeros((n + 1, 4)); Y_arr[0] = Y0
    s1 = np.zeros((n + 1, 2)); s2 = np.zeros((n + 1, 2))
    s1[0], s2[0] = star_positions(0.0, params)

    Y = np.array(Y0, dtype=float)
    outcome, last = "stable", n
    for i in range(1, n + 1):
        Y = stepper(derivatives, (i - 1) * dt, Y, dt, params)
        t = i * dt
        t_arr[i] = t; Y_arr[i] = Y
        s1[i], s2[i] = star_positions(t, params)
        if R_coll is not None and min(np.linalg.norm(Y[:2] - s1[i]), np.linalg.norm(Y[:2] - s2[i])) < R_coll:
            outcome, last = "collision", i; break
        if r_esc is not None and np.hypot(Y[0], Y[1]) > r_esc:
            outcome, last = "escape", i; break

    sl = slice(0, last + 1)
    t_arr, Y_arr, s1, s2 = t_arr[sl], Y_arr[sl], s1[sl], s2[sl]
    return dict(t=t_arr, Y=Y_arr, s1=s1, s2=s2, outcome=outcome,
                r=np.linalg.norm(Y_arr[:, :2], axis=1),
                d1=np.linalg.norm(Y_arr[:, :2] - s1, axis=1),
                d2=np.linalg.norm(Y_arr[:, :2] - s2, axis=1),
                E=specific_energy(Y_arr, s1, s2, params),
                C=jacobi(Y_arr, s1, s2, params))


def classify(Y0s, params, t_final, dt, R_coll=R_STAR, r_esc=None):
    if r_esc is None:
        r_esc = 10 * params.a          # scales with the binary separation
    N = len(Y0s)
    status = np.full(N, STABLE, dtype=int)
    idx = np.arange(N)
    Y = np.array(Y0s, dtype=float)
    n = int(round(t_final / dt)); dt = t_final / n
    for i in range(1, n + 1):
        if len(idx) == 0: break
        Y = rk4(derivatives, (i - 1) * dt, Y, dt, params)
        t = i * dt
        s1, s2 = star_positions(t, params)
        rp = Y[:, :2]
        bad = ~np.isfinite(Y).all(axis=1)
        d1 = np.linalg.norm(rp - s1, axis=1); d2 = np.linalg.norm(rp - s2, axis=1)
        coll = bad | (np.minimum(d1, d2) < R_coll)
        esc = ~coll & (np.linalg.norm(rp, axis=1) > r_esc)
        done = coll | esc
        if done.any():
            status[idx[coll]] = COLLISION
            status[idx[esc]] = ESCAPE
            keep = ~done
            idx, Y = idx[keep], Y[keep]
    # survivors that are unbound, outward-moving and far out will never return
    if len(idx):
        r = np.linalg.norm(Y[:, :2], axis=1)
        v2 = (Y[:, 2:]**2).sum(axis=1)
        rdotv = (Y[:, :2] * Y[:, 2:]).sum(axis=1)
        unbound = (0.5*v2 - params.G*(params.M1+params.M2)/r > 0) & (rdotv > 0) & (r > 3*params.a)
        status[idx[unbound]] = ESCAPE
    return status


def stability_map(params, sense, r_over_a, v_over_vc, t_final, dt):
    R, V = np.meshgrid(r_over_a, v_over_vc)                 # shape (n_v, n_r)
    r0 = R.ravel() * params.a
    vc = np.sqrt(params.G * (params.M1 + params.M2) / r0)
    Y0s = np.zeros((r0.size, 4))
    Y0s[:, 0] = r0
    Y0s[:, 3] = sense * V.ravel() * vc
    return classify(Y0s, params, t_final, dt).reshape(R.shape)


def holman_wiegert(mu, e=0.0):
    # e is the eccentricity of the BINARY
    return 1.60 + 5.10*e - 2.22*e**2 + 4.12*mu - 4.27*e*mu - 5.09*mu**2 + 4.61*e**2*mu**2


def smooth_boundary(ax, xg, yg, mask, color="white", lw=1.3, f=4, sigma=0.8):
    """Draw the smoothed 0.5-contour of a boolean mask (visual guide only)."""
    fine = zoom(gaussian_filter(mask.astype(float), sigma), f, order=3)
    xf = np.linspace(xg[0], xg[-1], fine.shape[1]); yf = np.linspace(yg[0], yg[-1], fine.shape[0])
    ax.contour(xf, yf, fine, levels=[0.5], colors=color, linewidths=lw)


def critical_radius(params, sense, r_over_a, t_final, dt):
    r0 = r_over_a * params.a
    Y0s = np.array([circular_ic(r, sense, params) for r in r0])
    status = classify(Y0s, params, t_final, dt)
    unstable = np.where(status != STABLE)[0]
    if len(unstable) == 0: return r_over_a[0], status
    if unstable[-1] == len(r_over_a) - 1: return np.nan, status
    return r_over_a[unstable[-1] + 1], status


def make_params(q, a_m=1.49e11, M1=1.9e30):
    return SimpleNamespace(M1=M1, M2=q*M1, a=a_m, G=6.67e-11)


def pchip_guide(ax, x, y, **kw):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() >= 3:
        xs = np.linspace(x[ok].min(), x[ok].max(), 200)
        ax.plot(xs, PchipInterpolator(x[ok], y[ok])(xs), **kw)


def elliptical_ic(a_p, e, sense, params=params, where="pericentre"):
    GM = params.G * (params.M1 + params.M2)
    if where == "pericentre":
        r0 = a_p * (1 - e); v0 = np.sqrt(GM * (1 + e) / r0)
    else:
        r0 = a_p * (1 + e); v0 = np.sqrt(GM * (1 - e) / r0)
    return np.array([r0, 0.0, 0.0, sense * v0])


def ecc_map(params, sense, ap_over_a, e_vals, t_final, dt):
    AP, E = np.meshgrid(ap_over_a, e_vals)                  # shape (n_e, n_ap)
    Y0s = np.array([elliptical_ic(ap*params.a, e, sense, params) for ap, e in zip(AP.ravel(), E.ravel())])
    # escape radius 30a: orbits with a_p(1+e) > 10a are still bound and must not be flagged as escapes
    return classify(Y0s, params, t_final, dt, r_esc=30*params.a).reshape(AP.shape)


def critical_semimajor(params, sense, e, ap_over_a, t_final, dt):
    Y0s = np.array([elliptical_ic(ap*params.a, e, sense, params) for ap in ap_over_a])
    status = classify(Y0s, params, t_final, dt, r_esc=30*params.a)
    unstable = np.where(status != STABLE)[0]
    if len(unstable) == 0: return ap_over_a[0]
    if unstable[-1] == len(ap_over_a) - 1: return np.nan
    return ap_over_a[unstable[-1] + 1]


# Constants of the default binary, used by make_gif (as in the notebooks)
a = params.a
T = orb_period()


def make_gif(Y0, n_periods, lim, title, fname, frames=150, trail=9000, dpi=70):
    R = simulate(Y0, n_periods*T, T/1500, params, rk4)
    t, Y, s1, s2 = R["t"], R["Y"], R["s1"], R["s2"]
    KE = 0.5*(Y[:, 2]**2 + Y[:, 3]**2); E = R["E"]; PE = E - KE
    dC = (R["C"] - R["C"][0]) / abs(R["C"][0])
    idx = np.linspace(0, len(t)-1, frames).astype(int)

    fig = plt.figure(figsize=(13, 6.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.35, wspace=0.22)
    ax = fig.add_subplot(gs[:, 0]); ax.set_facecolor("black")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("x / a"); ax.set_ylabel("y / a"); ax.set_title("Motion (inertial frame)")
    ax.grid(color="white", alpha=0.12)
    ax.plot(s1[:, 0]/a, s1[:, 1]/a, color="#ffd54a", lw=0.4, alpha=0.25)
    ax.plot(s2[:, 0]/a, s2[:, 1]/a, color="#ff8a3d", lw=0.4, alpha=0.25)
    lc = LineCollection([], linewidths=1.4); ax.add_collection(lc)
    st1, = ax.plot([], [], "o", color="#ffd54a", ms=16, mec="white", mew=0.4)
    st2, = ax.plot([], [], "o", color="#ff8a3d", ms=11, mec="white", mew=0.4)
    pl,  = ax.plot([], [], "o", color="#4fd8ff", ms=6)
    txt = ax.text(0.03, 0.96, "", transform=ax.transAxes, color="white", va="top", fontsize=10)

    axE = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[1, 1], sharex=axE)
    axE.set_xlim(0, t[-1]/T)
    axE.set_ylim(PE.min()*1.05 if PE.min() < 0 else 0, KE.max()*1.1)
    axE.set_ylabel("specific energy (J/kg)"); axE.grid(alpha=0.3); axE.set_title("Energy of the planet")
    lKE, = axE.plot([], [], color="tab:red", label="kinetic")
    lPE, = axE.plot([], [], color="tab:blue", label="potential")
    lE,  = axE.plot([], [], color="k", lw=2, label="total E")
    axE.legend(loc="center right", fontsize=8)
    pad = max(np.abs(dC).max(), 1e-16) * 1.3
    axC.set_ylim(-pad, pad); axC.grid(alpha=0.3)
    axC.set_ylabel("(C - C0)/|C0|"); axC.set_xlabel("t / T")
    axC.set_title("Jacobi constant (conserved: integration error)")
    lC, = axC.plot([], [], color="tab:green")
    dotE, = axE.plot([], [], "ko", ms=5); dotC, = axC.plot([], [], "o", color="tab:green", ms=5)

    def update(f):
        i = idx[f]; j0 = max(0, i - trail)
        pts = np.column_stack([Y[j0:i+1, 0]/a, Y[j0:i+1, 1]/a])
        if len(pts) > 1:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            col = np.zeros((len(segs), 4)); col[:] = (0.31, 0.85, 1.0, 1.0)
            col[:, 3] = np.linspace(0.05, 1.0, len(segs))
            lc.set_segments(segs); lc.set_color(col)
        pl.set_data([Y[i, 0]/a], [Y[i, 1]/a])
        st1.set_data([s1[i, 0]/a], [s1[i, 1]/a]); st2.set_data([s2[i, 0]/a], [s2[i, 1]/a])
        txt.set_text(f"t = {t[i]/T:5.2f} T")
        tt = t[:i+1]/T
        lKE.set_data(tt, KE[:i+1]); lPE.set_data(tt, PE[:i+1]); lE.set_data(tt, E[:i+1]); lC.set_data(tt, dC[:i+1])
        dotE.set_data([tt[-1]], [E[i]]); dotC.set_data([tt[-1]], [dC[i]])
        return []
    fig.suptitle(title, fontsize=13)
    ani = FuncAnimation(fig, update, frames=frames, blit=False)
    ani.save(fname, writer=PillowWriter(fps=20), dpi=dpi)
    plt.close(fig)
    print(fname, "->", R["outcome"], f"({os.path.getsize(fname)/1e6:.1f} MB)")
