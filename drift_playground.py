#!/usr/bin/env python3
"""
Drift Playground -- a charged-particle sandbox rendered with a Boris pusher.
Built for a "predict-then-reveal" classroom flow.

FIELD SCENARIOS
  Uniform B      pure gyration (+/- opposite senses; heavy = 2x radius)
  E x B          drift identical for every charge & mass
  Gradient B     grad-B drift: + and - opposite -> a current
  Curvature      curved field lines (wire field): curvature + grad-B drift,
                 which points PERPENDICULAR to the board (shown as a depth cue)
  Current sheet  Bz reverses; orbits meander & drift along the sheet
  Magnetic well  |B| grows outward: azimuthal drift (a ring current)
  Magnetic mirror converging field: particles bounce, or escape the loss cone
  Magnetic islands Fadeev-type island chain: trapping around O-points, X-points
  E only         no confinement; E accelerates + and - opposite ways

The last three (and Curvature) are TRUE 3D: motion goes in/out of the board.
A particle drawn LARGER is nearer you (z>0); SMALLER is farther (z<0).

CONTROLS
  Left  click-drag   aim & launch a POSITIVE particle (red)
  Right click-drag   aim & launch a NEGATIVE particle (blue)
      arrow length sets launch SPEED, clamped to [0.05 V, 5 V]
  [1]/[2] light/heavy   [Tab] cycle field   [D] drift hint
  [Space] pause   [C] clear   [Esc] quit

UNITS: pixels + arbitrary field units. V_UNIT sets px/s per "V".
Light:heavy mass ratio is 2:1 (deliberately NOT the real e:p ratio).
"""

import sys
import numpy as np

# --------------------------------------------------------------------------- #
WIDTH, HEIGHT = 1500, 900
TOPBAR        = 58
FPS           = 60
SUBSTEPS      = 3
MAX_PARTICLES = 60
TRAIL_LEN     = 110
ZDEPTH        = 230           # px of z that maps to the full depth cue

B0            = 4.0
E0            = 320.0
GRAV          = 240.0         # gravitational acceleration (same for every particle)
MASS_LIGHT    = 1.0
MASS_HEAVY    = 2.0

V_UNIT        = 90.0
V_MIN, V_MAX  = 0.05, 5.0
MAX_DRAG_PX   = 260

BG        = (14, 16, 22)
POS_COL   = (240, 96, 74)
NEG_COL   = (74, 150, 240)
SYM_COL   = (150, 162, 185)
E_COL     = (120, 170, 128)
GRAV_COL  = (196, 180, 120)
LINE_COL  = (70, 82, 104)
UI_BG     = (24, 27, 36)
UI_EDGE   = (54, 60, 76)
TXT       = (208, 214, 228)
TXT_DIM   = (132, 140, 158)
HINT_COL  = (245, 210, 96)
TINT_OUT  = (30, 54, 40)
TINT_IN   = (48, 36, 62)
TINT_MAG  = (26, 66, 78)      # single-hue tint for |B| in field-line views

CX, CY  = WIDTH * 0.5, TOPBAR + 0.5 * (HEIGHT - TOPBAR)
Y_SHEET = CY
R_REF   = 0.42 * (HEIGHT - TOPBAR)
MIR_X0  = 0.42 * WIDTH
MIR_A   = 3.0 / (MIR_X0 ** 2)         # mirror ratio ~4 at the throats
WIRE_K  = B0 * 130.0                  # |B| = WIRE_K / r
ISL_K   = 6.0 * np.pi / WIDTH         # ~3 islands across the screen
ISL_EPS = 0.6
GVEC    = np.array([0.0, GRAV, 0.0])  # gravity points "down" the screen (+y)
DIP_K    = 4.0 * 200.0 ** 3           # dipole strength (B_dip * R_dip^3)
DIP_RMIN = 42.0                       # "planet" radius / core softening

# --------------------------------------------------------------------------- #
#  Field configs.  fn: (N,3) positions -> (E (N,3), B (N,3)), screen coords.
# --------------------------------------------------------------------------- #
def _z(n): return np.zeros((n, 3))

def f_uniform_B(P):
    B = _z(len(P)); B[:, 2] = B0; return _z(len(P)), B

def f_ExB(P):
    E = _z(len(P)); E[:, 0] = E0
    B = _z(len(P)); B[:, 2] = B0; return E, B

def f_gradB(P):
    B = _z(len(P)); B[:, 2] = B0 * (0.30 + 2.40 * P[:, 0] / WIDTH); return _z(len(P)), B

def f_current_sheet(P):
    B = _z(len(P)); B[:, 2] = B0 * np.tanh((P[:, 1] - Y_SHEET) / 70.0); return _z(len(P)), B

def f_mag_well(P):
    r = np.hypot(P[:, 0] - CX, P[:, 1] - CY)
    B = _z(len(P)); B[:, 2] = B0 * (0.35 + 1.30 * np.clip(r / R_REF, 0, 1.7)); return _z(len(P)), B

def f_E_only(P):
    E = _z(len(P)); E[:, 0] = E0; return E, _z(len(P))

def f_wire(P):
    # field of a current filament along z through (CX,CY): B_phi = K/r, curved lines
    dx = P[:, 0] - CX; dy = P[:, 1] - CY
    r2 = np.maximum(dx * dx + dy * dy, 25.0 ** 2)
    B = _z(len(P))
    B[:, 0] = -WIRE_K * dy / r2
    B[:, 1] =  WIRE_K * dx / r2
    return _z(len(P)), B

def f_mirror(P):
    # paraxial magnetic mirror, axis along x through (CX,CY,0). div B = 0.
    x = P[:, 0] - CX; y = P[:, 1] - CY; z = P[:, 2]
    B = _z(len(P))
    B[:, 0] = B0 * (1.0 + MIR_A * x * x)
    B[:, 1] = -B0 * MIR_A * x * y
    B[:, 2] = -B0 * MIR_A * x * z
    return _z(len(P)), B

def f_islands(P):
    # Fadeev-type island chain from psi = ln(cosh(k dy) + eps cos(k dx))
    dx = P[:, 0] - CX; dy = P[:, 1] - CY
    D = np.cosh(ISL_K * dy) + ISL_EPS * np.cos(ISL_K * dx)
    D = np.where(np.abs(D) < 1e-6, 1e-6, D)
    B = _z(len(P))
    B[:, 0] = B0 * np.sinh(ISL_K * dy) / D          #  dpsi/dy
    B[:, 1] = B0 * ISL_EPS * np.sin(ISL_K * dx) / D # -dpsi/dx
    return _z(len(P)), B

def f_dipole(P):
    # point magnetic dipole (moment along +y) at the "planet" centre (CX,CY).
    # Field lines loop pole-to-pole; trapped particles bounce between the poles.
    rx = P[:, 0] - CX; ry = P[:, 1] - CY; rz = P[:, 2]
    r2 = np.maximum(rx * rx + ry * ry + rz * rz, DIP_RMIN ** 2)
    r = np.sqrt(r2); r3 = r2 * r; r5 = r2 * r3
    md = ry                                          # m . r,  with m = (0,1,0)
    B = _z(len(P))
    B[:, 0] = DIP_K * (3.0 * md * rx) / r5
    B[:, 1] = DIP_K * (3.0 * md * ry / r5 - 1.0 / r3)
    B[:, 2] = DIP_K * (3.0 * md * rz) / r5
    return _z(len(P)), B

def make_turbulence(nmodes=26, seed=7):
    # random-phase Fourier modes for a flux function psi; B = grad(psi) x z_hat,
    # so B is divergence-free 2D turbulence with a red (large-scale-heavy) spectrum.
    rng = np.random.default_rng(seed)
    kmin = 2 * np.pi / (0.90 * WIDTH); kmax = 2 * np.pi / (0.11 * WIDTH)
    kmag = kmin * (kmax / kmin) ** rng.random(nmodes)
    ang  = rng.uniform(0, 2 * np.pi, nmodes)
    M = np.stack([kmag * np.cos(ang), kmag * np.sin(ang),
                  kmag ** (-1.5), rng.uniform(0, 2 * np.pi, nmodes)], axis=1)
    xs = np.linspace(0, WIDTH, 80); ys = np.linspace(TOPBAR, HEIGHT, 50)
    XX, YY = np.meshgrid(xs, ys)
    th = np.outer(XX.ravel(), M[:, 0]) + np.outer(YY.ravel(), M[:, 1]) + M[:, 3]
    c = np.cos(th)
    Bx = (c * (M[:, 2] * M[:, 1])).sum(1); By = -(c * (M[:, 2] * M[:, 0])).sum(1)
    M[:, 2] *= (B0 * 1.3) / max(np.sqrt(np.mean(Bx * Bx + By * By)), 1e-9)  # rms |B| ~ B0
    return M

TURB = {"modes": make_turbulence()}

def f_noise(P):
    M = TURB["modes"]; X = P[:, 0]; Y = P[:, 1]
    c = np.cos(np.outer(X, M[:, 0]) + np.outer(Y, M[:, 1]) + M[:, 3])
    B = _z(len(P))
    B[:, 0] =  (c * (M[:, 2] * M[:, 1])).sum(axis=1)
    B[:, 1] = -(c * (M[:, 2] * M[:, 0])).sum(axis=1)
    return _z(len(P)), B

CONFIGS = [
    dict(name="Uniform B",      fn=f_uniform_B,     view="perp",
         blurb="Pure gyration. + and - orbit in OPPOSITE senses. Heavy = 2x the radius."),
    dict(name="E only",         fn=f_E_only,        view="perp",
         blurb="No B, no confinement: E just accelerates + and - opposite ways off-screen."),
    dict(name="E x B",          fn=f_ExB,           view="perp",
         blurb="E x B drift: EVERY particle drifts the same way -- charge & mass don't matter."),
    dict(name="Gravity x B",    fn=f_uniform_B,     view="perp", g=GVEC,
         blurb="Gravity accelerates every particle the SAME, yet + and - drift opposite ways (drift ~ m/q; heavy = faster). The mirror image of E x B."),
    dict(name="Gradient B",     fn=f_gradB,         view="perp",
         blurb="grad-B drift: + and - drift OPPOSITE ways -> a current."),
    dict(name="Curvature",      fn=f_wire,          view="lines",
         blurb="Curved field lines: the particle races along them and drifts OUT of the board."),
    dict(name="Current sheet",  fn=f_current_sheet, view="perp",
         blurb="B reverses across the sheet. Launch near it: orbits meander & drift ALONG it."),
    dict(name="Magnetic well",  fn=f_mag_well,      view="perp",
         blurb="|B| grows outward: guiding centres drift AROUND the centre (a ring current)."),
    dict(name="Magnetic mirror",fn=f_mirror,        view="lines",
         blurb="Converging field. Steep launch = trapped & bouncing; too shallow = escapes the throat."),
    dict(name="Magnetic dipole",fn=f_dipole,        view="lines",
         blurb="A planet's dipole. Trapped particles ZIP between the poles and drift around it -- the Van Allen belts."),
    dict(name="Magnetic islands",fn=f_islands,      view="lines",
         blurb="A Fadeev island chain: guiding centres are trapped around O-points, leak at X-points."),
    dict(name="2D turbulence",  fn=f_noise,         view="lines",
         blurb="A synthetic turbulent field -- what cosmic rays really cross. They scatter and wander. Press [N] for a new realization."),
]

# --------------------------------------------------------------------------- #
#  3D Boris pusher (vectorised)
# --------------------------------------------------------------------------- #
def boris_step(pos, vel, q, m, field_fn, dt, g=None):
    E, B = field_fn(pos)
    qm = (q / m)[:, None]; half = 0.5 * dt
    a = qm * E                        # E-force: depends on charge & mass
    if g is not None:
        a = a + g                     # gravity: SAME acceleration for every particle
    v_minus = vel + a * half
    t = -qm * B * half                # screen y points DOWN: negate so B out of page
    s = 2.0 * t / (1.0 + np.sum(t * t, axis=1, keepdims=True))   # (dot) gives + clockwise
    v_prime = v_minus + np.cross(v_minus, t)
    v_plus  = v_minus + np.cross(v_prime, s)
    v_new   = v_plus + a * half
    return pos + v_new * dt, v_new

# --------------------------------------------------------------------------- #
#  in-plane grad-B drift direction (for the perp-view hints)
# --------------------------------------------------------------------------- #
def gradB_drift_dir(cfg, xy, q):
    x, y = xy
    def Bz(px, py):
        _, b = cfg["fn"](np.array([[px, py, 0.0]])); return b[0, 2]
    e = 1.0
    gx = (abs(Bz(x + e, y)) - abs(Bz(x - e, y))) / (2 * e)
    gy = (abs(Bz(x, y + e)) - abs(Bz(x, y - e))) / (2 * e)
    bz = Bz(x, y)
    return -np.array([-bz * gy, bz * gx]) / q    # sign matches the y-down pusher

def drift_hints(cfg):
    n = cfg["name"]
    if n == "Uniform B":
        return [(np.array([0.0, 0.0]), HINT_COL, "no net drift -- pure gyration")]
    if n == "E x B":
        E, B = cfg["fn"](np.array([[CX, CY, 0.0]]))
        vd = np.array([-E[0, 1] / B[0, 2], E[0, 0] / B[0, 2]])
        return [(vd, HINT_COL, "E x B  (same for + and -, light & heavy)")]
    if n == "Gravity x B":
        _, B = cfg["fn"](np.array([[CX, CY, 0.0]])); Bz = B[0, 2]
        vd = -np.cross(cfg["g"], [0.0, 0.0, Bz])[:2] / (Bz * Bz)
        return [(vd,  POS_COL, "+  g x B drift"),
                (-vd, NEG_COL, "-  opposite (heavy drifts faster)")]
    if n == "Gradient B":
        return [(gradB_drift_dir(cfg, (CX, CY), +1), POS_COL, "+  grad-B drift"),
                (gradB_drift_dir(cfg, (CX, CY), -1), NEG_COL, "-  grad-B drift")]
    if n == "Current sheet":
        p = (CX, Y_SHEET - 150)
        return [(gradB_drift_dir(cfg, p, +1), POS_COL, "+  drifts along the sheet"),
                (gradB_drift_dir(cfg, p, -1), NEG_COL, "-  drifts the other way")]
    if n == "Magnetic well":
        p = (CX + 200, CY)
        return [(gradB_drift_dir(cfg, p, +1), POS_COL, "+  drift (azimuthal)"),
                (gradB_drift_dir(cfg, p, -1), NEG_COL, "-  drift (azimuthal)")]
    if n == "E only":
        return [(np.array([1.0, 0.0]),  POS_COL, "+  accelerates along E"),
                (np.array([-1.0, 0.0]), NEG_COL, "-  accelerates against E")]
    return []

HINT_CAPTIONS = {
    "Curvature": ["It streams along the curved line and drifts PERPENDICULAR to the board,",
                  "+ and - in OPPOSITE directions. (grad-B + curvature; fast launch -> mostly curvature.)"],
    "Magnetic mirror": ["Steep launch (large v_perp): trapped, bouncing between the throats.",
                        "Too field-aligned (inside the loss cone): it escapes straight out the end."],
    "Magnetic islands": ["Guiding centres are trapped circling the O-points, leaking through X-points.",
                         "The drift off an O-point again points out of the board."],
    "Magnetic dipole": ["Trapped particles bounce pole-to-pole (mirroring in the strong field near the planet)",
                        "and slowly drift around it, out of the board. That's the Van Allen belt motion."],
    "2D turbulence": ["Every drift you've seen at once, in a random multi-scale field: particles scatter,",
                      "trap in structures, and wander across field lines -- this random walk sets how cosmic rays diffuse."],
}

# --------------------------------------------------------------------------- #
#  Self-test:  python3 drift_playground.py --selftest
# --------------------------------------------------------------------------- #
def selftest():
    dt, steps = 1.0 / 240.0, 6000
    def integ(qv, ffn, v0, start, n=steps, mass=1.0, g=None):
        pos = np.array([list(start)], float); vel = np.array([list(v0)], float)
        q, m = np.array([float(qv)]), np.array([float(mass)]); tr = np.empty((n, 3))
        for i in range(n):
            pos, vel = boris_step(pos, vel, q, m, ffn, dt, g=g); tr[i] = pos[0]
        return tr
    def vmean(tr, start):
        return (tr[-1] - np.array(start)) / (steps * dt)

    S = (CX, CY, 0.0)
    tp = integ(+1, f_ExB, (0, 0, 0), S); tn = integ(-1, f_ExB, (0, 0, 0), S)
    exp = np.array([0.0, E0 / B0, 0.0])
    assert np.allclose(vmean(tp, S), exp, atol=4) and np.allclose(vmean(tn, S), exp, atol=4)
    assert np.allclose(vmean(tp, S), vmean(tn, S), atol=1)

    # gyration sense: + in B out of page (drawn as a dot) must rotate CLOCKWISE on the
    # y-down screen, so a particle launched along +x curves toward +y (downward).
    gyro = integ(+1, f_uniform_B, (V_UNIT * 2, 0, 0), S, n=60)
    assert gyro[20, 1] > CY, "B out of page: + should rotate clockwise on screen"

    gp = vmean(integ(+1, f_gradB, (V_UNIT * 2, 0, 0), S), S)
    gn = vmean(integ(-1, f_gradB, (V_UNIT * 2, 0, 0), S), S)
    assert np.sign(gp[1]) == -np.sign(gn[1]) and abs(gp[1]) > 0.5

    # gravity x B: drift ~ (m/q)(g x B)/B^2 -- charge- & mass-dependent, and
    # perpendicular to gravity (it drifts sideways, not down)
    vp = vmean(integ(+1, f_uniform_B, (0, 0, 0), S, g=GVEC), S)
    vn = vmean(integ(-1, f_uniform_B, (0, 0, 0), S, g=GVEC), S)
    vh = vmean(integ(+1, f_uniform_B, (0, 0, 0), S, mass=2.0, g=GVEC), S)
    assert np.sign(vp[0]) == -np.sign(vn[0]) and abs(vp[0]) > 5 * abs(vp[1])
    assert abs(vh[0]) > 1.6 * abs(vp[0]), "heavy should drift faster under gravity"

    # curvature (wire): tangential launch -> opposite out-of-plane (z) drift for +/-
    W = (CX + 200, CY, 0.0)
    zp = integ(+1, f_wire, (0, V_UNIT * 3, 0), W)[-1, 2]
    zn = integ(-1, f_wire, (0, V_UNIT * 3, 0), W)[-1, 2]
    assert np.sign(zp) == -np.sign(zn) and abs(zp) > 20, (zp, zn)

    # mirror: steep launch stays trapped (bounded x); shallow launch escapes
    trap = integ(+1, f_mirror, (V_UNIT * 0.7, V_UNIT * 2.5, 0), S)
    esc  = integ(+1, f_mirror, (V_UNIT * 4.0, V_UNIT * 0.6, 0), S)
    assert np.max(np.abs(trap[:, 0] - CX)) < 0.60 * WIDTH, "mirror should trap steep launch"
    assert np.max(np.abs(esc[:, 0] - CX)) > 0.60 * WIDTH, "mirror should release shallow launch"

    # islands: a launch near an O-point stays finite/bounded
    isl = integ(+1, f_islands, (V_UNIT, V_UNIT, 0), (CX + 60, CY + 20, 0.0))
    assert np.all(np.isfinite(isl))

    # dipole: a trapped equatorial launch bounces (samples both hemispheres) & stays finite
    dip = integ(+1, f_dipole, (V_UNIT * 0.7, -V_UNIT * 2, 0), (CX + 175, CY, 0.0))
    assert np.all(np.isfinite(dip)) and np.max(np.abs(dip)) < 1e5
    assert dip[:, 1].max() > CY and dip[:, 1].min() < CY, "dipole should sample both hemispheres"

    # turbulence: field is divergence-free and the motion stays finite
    pts = np.array([[400., 300., 0.], [900., 500., 0.], [700., 420., 0.]])
    e = 0.5
    def Bxy(Q): return f_noise(Q)[1][:, :2]
    div = ((Bxy(pts + [[e, 0, 0]])[:, 0] - Bxy(pts - [[e, 0, 0]])[:, 0]) +
           (Bxy(pts + [[0, e, 0]])[:, 1] - Bxy(pts - [[0, e, 0]])[:, 1])) / (2 * e)
    bmag = np.hypot(Bxy(pts)[:, 0], Bxy(pts)[:, 1])
    assert np.all(np.abs(div) < 0.02 * bmag), ("turbulence not divergence-free", div)
    assert np.all(np.isfinite(integ(+1, f_noise, (V_UNIT * 2, 0, 0), (700, 420, 0.0))))

    print("selftest OK")
    print(f"  E x B    (+){vmean(tp,S).round(2)} (-){vmean(tn,S).round(2)} exp {exp.round(2)}")
    print(f"  grad-B   (+){gp.round(2)} (-){gn.round(2)}")
    print(f"  gravity  (+){vp.round(2)} (-){vn.round(2)} heavy(+){vh.round(2)}")
    print(f"  curv z   (+){zp:.1f} (-){zn:.1f}")
    print(f"  mirror   trapped|x|max {np.max(np.abs(trap[:,0]-CX)):.0f}  "
          f"escaped|x|max {np.max(np.abs(esc[:,0]-CX)):.0f}")

# --------------------------------------------------------------------------- #
#  Interactive app
# --------------------------------------------------------------------------- #
def main():
    import pygame, pygame.surfarray
    from collections import deque

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Drift Playground  --  drag to launch charged particles")
    clock = pygame.time.Clock()
    font  = pygame.font.SysFont("consolas,menlo,monospace", 17)
    fontS = pygame.font.SysFont("consolas,menlo,monospace", 14)
    fontB = pygame.font.SysFont("consolas,menlo,monospace", 15, bold=True)

    class Pt:
        __slots__ = ("pos", "vel", "q", "m", "trail")
        def __init__(s, pos, vel, q, m):
            s.pos = np.array(pos, float); s.vel = np.array(vel, float)
            s.q, s.m = q, m; s.trail = deque(maxlen=TRAIL_LEN)
    particles = []
    state = dict(cfg=0, mass=MASS_LIGHT, paused=False, show_hint=False, depth_cue=True)
    drag  = dict(active=False, anchor=(0, 0), q=1.0, btn=1)
    hm_cache, line_cache = {}, {}

    def spawn(pos, vel, q):
        if len(particles) >= MAX_PARTICLES:
            particles.pop(0)
        particles.append(Pt([pos[0], pos[1], 0.0], [vel[0], vel[1], 0.0], q, state["mass"]))

    def drag_to_velocity(anchor, cursor):
        d = np.array(cursor, float) - np.array(anchor, float); L = np.hypot(*d)
        cL = min(L, MAX_DRAG_PX); frac = cL / MAX_DRAG_PX
        speed = (V_MIN + frac * (V_MAX - V_MIN)) * V_UNIT
        direction = d / L if L > 1e-3 else np.array([0.0, -1.0])
        return direction * speed, speed / V_UNIT, cL, direction

    def cycle_cfg():   state["cfg"] = (state["cfg"] + 1) % len(CONFIGS); particles.clear()
    def toggle_mass(): state["mass"] = MASS_HEAVY if state["mass"] == MASS_LIGHT else MASS_LIGHT
    def toggle_hint(): state["show_hint"] = not state["show_hint"]
    def toggle_depth():state["depth_cue"] = not state["depth_cue"]
    def toggle_pause():state["paused"] = not state["paused"]
    def clear_all():   particles.clear()
    buttons = [
        dict(w=134, get=lambda: f"Mass: {'Heavy' if state['mass']==MASS_HEAVY else 'Light'}", act=toggle_mass),
        dict(w=248, get=lambda: f"Field: {CONFIGS[state['cfg']]['name']}",                     act=cycle_cfg),
        dict(w=150, get=lambda: f"Drift hint: {'ON' if state['show_hint'] else 'off'}",        act=toggle_hint),
        dict(w=168, get=lambda: f"Depth cue: {'on' if state['depth_cue'] else 'off'}",         act=toggle_depth),
        dict(w=104, get=lambda: "Resume" if state["paused"] else "Pause",                      act=toggle_pause),
        dict(w=84,  get=lambda: "Clear",                                                       act=clear_all),
    ]
    x = 10
    for b in buttons:
        b["rect"] = pygame.Rect(x, 10, b["w"], TOPBAR - 20); x += b["w"] + 8

    def draw_button(b):
        r = b["rect"]; hov = r.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(screen, (34, 39, 52) if hov else UI_BG, r, border_radius=7)
        pygame.draw.rect(screen, UI_EDGE, r, width=1, border_radius=7)
        t = fontB.render(b["get"](), True, TXT); screen.blit(t, t.get_rect(center=r.center))

    def heatmap(idx):
        if idx in hm_cache: return hm_cache[idx]
        cfg = CONFIGS[idx]; cols, rows = 150, 90
        xs = np.linspace(0, WIDTH, cols); ys = np.linspace(TOPBAR, HEIGHT, rows)
        XX, YY = np.meshgrid(xs, ys)
        P = np.column_stack([XX.ravel(), YY.ravel(), np.zeros(cols * rows)])
        _, B = cfg["fn"](P)
        base = np.array(BG, float)
        if cfg["view"] == "perp":
            Bz = B[:, 2].reshape(rows, cols)
            t = np.clip(Bz / max(np.max(np.abs(Bz)), 1e-6), -1, 1)[..., None]
            out, inn = np.array(TINT_OUT, float), np.array(TINT_IN, float)
            img = base + (out - base) * np.clip(t, 0, 1) + (inn - base) * np.clip(-t, 0, 1)
        else:
            mag = np.hypot(B[:, 0], B[:, 1]).reshape(rows, cols)
            t = np.clip(mag / max(np.percentile(mag, 96), 1e-6), 0, 1)[..., None]
            img = base + (np.array(TINT_MAG, float) - base) * t
        surf = pygame.surfarray.make_surface(np.transpose(img.astype(np.uint8), (1, 0, 2)))
        surf = pygame.transform.smoothscale(surf, (WIDTH, HEIGHT - TOPBAR))
        hm_cache[idx] = surf; return surf

    def field_lines(idx):
        if idx in line_cache: return line_cache[idx]
        cfg = CONFIGS[idx]; polylines = []
        for sx in np.arange(90, WIDTH, 140):
            for sy in np.arange(TOPBAR + 90, HEIGHT, 140):
                pts = []
                for sign in (-1, 1):
                    p = np.array([sx, sy], float); seg = []
                    for _ in range(70):
                        _, B = cfg["fn"](np.array([[p[0], p[1], 0.0]]))
                        b = B[0, :2]; n = np.hypot(*b)
                        if n < 1e-9: break
                        p = p + sign * 7.0 * b / n
                        if not (0 <= p[0] <= WIDTH and TOPBAR <= p[1] <= HEIGHT): break
                        seg.append((p[0], p[1]))
                    pts += seg[::-1] if sign < 0 else seg
                if len(pts) >= 2: polylines.append(pts)
        line_cache[idx] = polylines; return polylines

    SYMS = np.array([(px, py, 0.0) for py in np.arange(TOPBAR + 75, HEIGHT, 150)
                                   for px in np.arange(75, WIDTH, 150)])
    EARR = np.array([(px, py, 0.0) for py in np.arange(TOPBAR + 115, HEIGHT, 230)
                                   for px in np.arange(115, WIDTH, 230)])

    def arrow(x0, y0, vec, col, width=3, head=8):
        n = np.hypot(vec[0], vec[1])
        if n < 1e-9:
            pygame.draw.circle(screen, col, (int(x0), int(y0)), 5, 2); return
        tip = (x0 + vec[0], y0 + vec[1]); d = np.array(vec) / n
        pygame.draw.line(screen, col, (x0, y0), tip, width)
        perp = np.array([-d[1], d[0]])
        for sgn in (1, -1):
            b = np.array(tip) - d * head * 1.6 + perp * head * sgn
            pygame.draw.line(screen, col, tip, b, width)

    def draw_perp_symbols(cfg):
        _, B = cfg["fn"](SYMS); Bz = B[:, 2]; ref = max(np.max(np.abs(Bz)), 1e-6)
        for (px, py, _), bz in zip(SYMS, Bz):
            inten = abs(bz) / ref
            if inten < 0.14: continue
            col = tuple(int(c * (0.45 + 0.55 * inten)) for c in SYM_COL); R = 11
            if bz >= 0:
                pygame.draw.circle(screen, col, (int(px), int(py)), R, 2)
                pygame.draw.circle(screen, col, (int(px), int(py)), 3)
            else:
                o = int(R * 0.72)
                pygame.draw.line(screen, col, (px - o, py - o), (px + o, py + o), 2)
                pygame.draw.line(screen, col, (px - o, py + o), (px + o, py - o), 2)
        E, _ = cfg["fn"](EARR)
        for (px, py, _), e in zip(EARR, E):
            if np.hypot(e[0], e[1]) > 1e-6:
                arrow(px, py, e[:2] / np.hypot(e[0], e[1]) * 30, E_COL, 3, 7)
        g = cfg.get("g")
        if g is not None and np.hypot(g[0], g[1]) > 1e-6:
            gd = g[:2] / np.hypot(g[0], g[1]) * 28
            for (px, py, _) in EARR:
                arrow(px, py, gd, GRAV_COL, 3, 7)

    def draw_legend(view, depth_cue):
        w, h = 244, 96; x0, y0 = WIDTH - w - 14, TOPBAR + 14
        panel = pygame.Surface((w, h), pygame.SRCALPHA); panel.fill((20, 23, 31, 210))
        screen.blit(panel, (x0, y0)); pygame.draw.rect(screen, UI_EDGE, (x0, y0, w, h), 1, border_radius=6)
        cx0 = x0 + 22
        if view == "perp":
            pygame.draw.circle(screen, SYM_COL, (cx0, y0 + 22), 9, 2)
            pygame.draw.circle(screen, SYM_COL, (cx0, y0 + 22), 3)
            screen.blit(fontS.render("B out of page", True, TXT), (x0 + 42, y0 + 14))
            pygame.draw.line(screen, SYM_COL, (cx0 - 7, y0 + 43), (cx0 + 7, y0 + 57), 2)
            pygame.draw.line(screen, SYM_COL, (cx0 - 7, y0 + 57), (cx0 + 7, y0 + 43), 2)
            screen.blit(fontS.render("B into page", True, TXT), (x0 + 42, y0 + 42))
            arrow(x0 + 14, y0 + 78, np.array([18.0, 0.0]), E_COL, 3, 6)
            screen.blit(fontS.render("E field", True, TXT), (x0 + 42, y0 + 70))
        else:
            pygame.draw.line(screen, LINE_COL, (x0 + 12, y0 + 22), (x0 + 34, y0 + 22), 3)
            screen.blit(fontS.render("field lines", True, TXT), (x0 + 42, y0 + 14))
            screen.blit(fontS.render("brighter = stronger |B|", True, TXT), (x0 + 12, y0 + 42))
            last = "bigger = toward you (out)" if depth_cue else "depth hidden -- pure xy view"
            screen.blit(fontS.render(last, True, TXT), (x0 + 12, y0 + 70))

    running = True
    while running:
        cfg = CONFIGS[state["cfg"]]; view = cfg["view"]
        base_is_light = state["mass"] == MASS_LIGHT
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if ev.pos[1] <= TOPBAR:
                    for b in buttons:
                        if b["rect"].collidepoint(ev.pos): b["act"](); break
                elif ev.button in (1, 3) and not drag["active"]:
                    drag.update(active=True, anchor=ev.pos, q=(1.0 if ev.button == 1 else -1.0), btn=ev.button)
            elif ev.type == pygame.MOUSEBUTTONUP:
                if drag["active"] and ev.button == drag["btn"]:
                    vel, *_ = drag_to_velocity(drag["anchor"], ev.pos)
                    spawn(drag["anchor"], vel, drag["q"]); drag["active"] = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if   k == pygame.K_ESCAPE: running = False
                elif k == pygame.K_1: state["mass"] = MASS_LIGHT
                elif k == pygame.K_2: state["mass"] = MASS_HEAVY
                elif k == pygame.K_TAB: cycle_cfg()
                elif k == pygame.K_d: toggle_hint()
                elif k == pygame.K_z: toggle_depth()
                elif k == pygame.K_n and CONFIGS[state["cfg"]]["name"] == "2D turbulence":
                    TURB["modes"] = make_turbulence(seed=None)
                    hm_cache.pop(state["cfg"], None); line_cache.pop(state["cfg"], None)
                    particles.clear()
                elif k == pygame.K_SPACE: toggle_pause()
                elif k == pygame.K_c: clear_all()

        if not state["paused"] and particles:
            pos = np.array([p.pos for p in particles]); vel = np.array([p.vel for p in particles])
            q = np.array([p.q for p in particles]); m = np.array([p.m for p in particles])
            sdt = (1.0 / FPS) / SUBSTEPS
            gvec = cfg.get("g")
            for _ in range(SUBSTEPS):
                pos, vel = boris_step(pos, vel, q, m, cfg["fn"], sdt, g=gvec)
            for i, p in enumerate(particles):
                p.pos, p.vel = pos[i], vel[i]; p.trail.append((pos[i, 0], pos[i, 1]))
            particles[:] = [p for p in particles if 0 <= p.pos[0] <= WIDTH
                            and TOPBAR <= p.pos[1] <= HEIGHT and np.isfinite(p.pos).all()]

        screen.fill(BG)
        screen.blit(heatmap(state["cfg"]), (0, TOPBAR))
        if view == "perp":
            draw_perp_symbols(cfg)
        else:
            for poly in field_lines(state["cfg"]):
                pygame.draw.aalines(screen, LINE_COL, False, poly)
            if cfg["name"] == "Magnetic dipole":
                pygame.draw.line(screen, (84, 96, 118), (int(CX), int(CY - DIP_RMIN - 20)),
                                 (int(CX), int(CY + DIP_RMIN + 20)), 1)
                pygame.draw.circle(screen, (52, 68, 92), (int(CX), int(CY)), int(DIP_RMIN))
                pygame.draw.circle(screen, (92, 118, 150), (int(CX), int(CY)), int(DIP_RMIN), 2)
                for lab, dy in (("N", -DIP_RMIN - 12), ("S", DIP_RMIN + 12)):
                    t = fontS.render(lab, True, (150, 172, 205))
                    screen.blit(t, t.get_rect(center=(int(CX), int(CY + dy))))

        for p in particles:
            base = POS_COL if p.q > 0 else NEG_COL
            f = float(np.clip(p.pos[2] / ZDEPTH, -1, 1)) if state["depth_cue"] else 0.0
            if f >= 0:  col = tuple(int(base[j] + (255 - base[j]) * 0.4 * f) for j in range(3))
            else:       col = tuple(int(base[j] * (1 + 0.45 * f)) for j in range(3))
            pts = p.trail
            for i in range(1, len(pts)):
                g = i / len(pts)
                tc = tuple(int(BG[j] + (base[j] - BG[j]) * g) for j in range(3))
                pygame.draw.line(screen, tc, pts[i - 1], pts[i], 2)
            r0 = 5 if p.m == MASS_LIGHT else 7
            r = max(2, int(round(r0 * (1 + 0.7 * f))))
            pygame.draw.circle(screen, col, (int(p.pos[0]), int(p.pos[1])), r)
            s = fontS.render("+" if p.q > 0 else "-", True, BG)
            screen.blit(s, s.get_rect(center=(int(p.pos[0]), int(p.pos[1]))))

        if drag["active"]:
            cur = pygame.mouse.get_pos()
            _, vmag, cL, direction = drag_to_velocity(drag["anchor"], cur)
            col = POS_COL if drag["q"] > 0 else NEG_COL; ax, ay = drag["anchor"]
            arrow(ax, ay, direction * cL, col, 3, 10)
            pygame.draw.circle(screen, col, (int(ax), int(ay)), 4)
            screen.blit(fontS.render(f"{vmag:.2f} V", True, col), (cur[0] + 12, cur[1] - 8))

        if state["show_hint"]:
            if view == "lines":
                lines = HINT_CAPTIONS.get(cfg["name"], [])
                for i, ln in enumerate(lines):
                    t = fontS.render(ln, True, HINT_COL)
                    screen.blit(t, t.get_rect(center=(WIDTH * 0.5, HEIGHT - 96 + i * 20)))
            else:
                hints = drift_hints(cfg); n = len(hints); hx, hy = WIDTH * 0.5, HEIGHT - 78
                for idx, (vec, col, lab) in enumerate(hints):
                    ox = hx + (idx - (n - 1) / 2) * 210
                    mag = np.hypot(vec[0], vec[1])
                    arrow(ox, hy, (vec / mag * 46) if mag > 1e-9 else vec, col, 3, 9)
                    t = fontS.render(lab, True, col)
                    screen.blit(t, t.get_rect(center=(ox, hy + 34)))

        pygame.draw.rect(screen, (18, 20, 28), (0, 0, WIDTH, TOPBAR))
        pygame.draw.line(screen, UI_EDGE, (0, TOPBAR), (WIDTH, TOPBAR), 1)
        for b in buttons: draw_button(b)
        screen.blit(fontS.render("drag to launch  |  left = +   right = -   |  [Tab] field   [D] hint   [Z] depth   [N] new noise   [Space] pause",
                                 True, TXT_DIM), (12, TOPBAR + 8))
        draw_legend(view, state["depth_cue"])
        screen.blit(font.render(cfg["blurb"], True, TXT), (12, HEIGHT - 28))
        stt = fontS.render(f"particles {len(particles):>2}/{MAX_PARTICLES}   "
                           f"{'PAUSED' if state['paused'] else 'running'}", True, TXT_DIM)
        screen.blit(stt, (WIDTH - stt.get_width() - 14, HEIGHT - 26))

        pygame.display.flip(); clock.tick(FPS)
    pygame.quit()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
