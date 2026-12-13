#!/usr/bin/env python3
"""Sculpt the Broski figures, Adam and Eve, in the coordinate system of Head.usdz.

Run with Python 3, numpy, scipy, scikit-image, and Apple's usdcat / usdzip:
    python3 scripts/make-body.py
Adam is marched from his field. Eve is a morph target on Adam's mesh (same vertices in the
same order), so the app can blend between the two shapes.
The field joins transverse anatomical sections into one continuous skin. Each
section describes the right side; bilateral structures mirror across x = 0.

Including the head, Adam is 9.36 units tall and Eve is 8.61. The renderer uses
these proportions to keep both figures on the same floor during the morph.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from skimage.measure import marching_cubes


ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "Packages/BroskiPersona/Sources/BroskiPersona/Resources"
STEP = 0.021   # fine enough for the hands and feet
SOLE_Y = -8.74  # Adam's crown is at +.62, eight 1.17-unit heads above the sole.


def profile(stations, interpolator=PchipInterpolator):
    """Interpolate x center, z center, half-width and half-depth by elevation."""
    rows = np.array(sorted(stations), dtype=float)
    return interpolator(rows[:, 0], rows[:, 1:], extrapolate=False)


# Block Adam on an eight-part figure grid (1.17 units per division). The
# shoulders span 2⅓ divisions, the chest sits at 2, elbows at 3 and pelvis
# at 4 down from the crown. Add chest volume in depth. Negative z is back.
adam_trunk = profile([
    (-4.04, 0, -.044, .09, .11),
    (-3.90, 0, -.044, .27, .23),
    (-3.70, 0, -.038, .53, .34),
    (-3.48, 0, -.030, .640, .392),
    (-3.26, 0, -.022, .668, .398),
    (-3.04, 0, -.012, .646, .392),
    (-2.86, 0, -.008, .629, .390),
    (-2.62, 0, -.012, .658, .422),
    (-2.32, 0, -.020, .746, .482),
    (-2.06, 0, -.026, .805, .534),
    (-1.84, 0, -.030, .861, .556),
    (-1.58, 0, -.032, .912, .557),
    (-1.32, 0, -.042, .903, .502),
    (-1.16, 0, -.052, .882, .444),
    (-1.04, 0, -.060, .800, .382),
    (-.92,  0, -.066, .600, .334),
    (-.80,  0, -.070, .402, .298),
    (-.68,  0, -.070, .312, .278),
    (-.56,  0, -.070, .286, .274),
    (-.44,  0, -.074, .272, .274),
    (-.34,  0, -.080, .258, .276),
    (-.22,  0, -.098, .238, .278),
    (-.10,  0, -.120, .206, .270),
    (.02,   0, -.130, .162, .220),
])

# Keep the relaxed forearm inside the shoulder line. The elbow sits slightly
# behind the rib cage's center and the hand hangs just forward of the hip.
adam_arm = profile([
    (-4.43, 1.174, .156, .015, .015),
    (-4.33, 1.160, .145, .064, .058),
    (-4.22, 1.144, .132, .122, .110),
    (-4.00, 1.126, .099, .145, .143),
    (-3.72, 1.112, .038, .176, .186),
    (-3.42, 1.099, -.021, .223, .244),
    (-3.19, 1.090, -.068, .235, .264),
    (-2.89, 1.076, -.116, .181, .210),
    (-2.68, 1.080, -.091, .205, .262),
    (-2.35, 1.096, -.040, .254, .342),
    (-2.12, 1.111, -.041, .242, .326),
    (-1.94, 1.122, -.044, .207, .294),
    (-1.77, 1.097, -.016, .255, .334),
    (-1.55, 1.048, -.012, .349, .383),
    (-1.34, .999,  -.018, .348, .367),
    (-1.18, .930,  -.036, .292, .315),
    (-1.06, .800,  -.052, .199, .212),
    (-.97,  .588,  -.064, .090, .096),
    (-.91,  .348,  -.066, .035, .042),
])

adam_leg = profile([
    (-8.66, .472, -.082, .085, .080),
    (-8.46, .472, -.102, .142, .136),
    (-8.24, .472, -.120, .152, .150),
    (-8.04, .474, -.120, .160, .168),
    (-7.74, .480, -.112, .184, .202),
    (-7.34, .484, -.128, .250, .272),
    (-6.96, .484, -.166, .305, .336),
    (-6.68, .470, -.136, .284, .298),
    (-6.40, .451, -.074, .226, .234),
    (-6.14, .444, -.012, .224, .246),
    (-5.82, .446, -.004, .270, .302),
    (-5.38, .452, -.014, .350, .404),
    (-4.88, .454, -.036, .404, .456),
    (-4.38, .441, -.060, .410, .448),
    (-3.96, .426, -.080, .389, .410),
    (-3.58, .402, -.088, .366, .374),
    (-3.26, .358, -.078, .311, .308),
    (-2.98, .310, -.064, .226, .198),
    (-2.72, .225, -.050, .062, .068),
], CubicSpline)


# Eve. Use the same vertical grid until the final height adjustment.
# The arch of the lower back follows the inward curve of the waist.
eve_trunk = profile([
    (-3.92, 0, -.046, .10, .11),
    (-3.78, 0, -.048, .32, .24),
    (-3.60, 0, -.052, .67, .35),
    (-3.40, 0, -.054, .785, .406),
    (-3.18, 0, -.044, .741, .390),
    (-2.96, 0, -.018, .672, .356),
    (-2.72, 0, +.008, .560, .324),
    (-2.54, 0, +.020, .522, .310),
    (-2.32, 0, +.006, .574, .336),
    (-2.02, 0, -.024, .730, .392),
    (-1.74, 0, -.048, .828, .418),
    (-1.46, 0, -.058, .850, .416),
    (-1.28, 0, -.062, .822, .382),
    (-1.16, 0, -.064, .762, .336),
    (-1.04, 0, -.066, .616, .286),
    (-.92,  0, -.066, .394, .248),
    (-.80,  0, -.066, .270, .230),
    (-.68,  0, -.066, .228, .226),
    (-.56,  0, -.068, .220, .226),
    (-.44,  0, -.072, .212, .232),
    (-.34,  0, -.078, .206, .238),
    (-.22,  0, -.096, .198, .248),
    (-.10,  0, -.116, .182, .246),
    (.02,   0, -.126, .150, .202),
])

eve_arm = profile([
    (-4.06, 1.394, .072, .014, .014),
    (-3.96, 1.382, .066, .052, .044),
    (-3.85, 1.366, .058, .092, .076),
    (-3.65, 1.328, .034, .112, .102),
    (-3.36, 1.278, -.004, .137, .134),
    (-3.02, 1.220, -.038, .172, .170),
    (-2.82, 1.188, -.060, .177, .174),
    (-2.54, 1.148, -.074, .144, .152),
    (-2.20, 1.104, -.056, .192, .210),
    (-1.88, 1.060, -.062, .196, .208),
    (-1.62, 1.038, -.062, .256, .260),
    (-1.44, .982,  -.062, .270, .268),
    (-1.28, .880,  -.064, .216, .222),
    (-1.15, .704,  -.064, .128, .138),
    (-1.06, .516,  -.064, .060, .076),
    (-1.02, .310,  -.064, .030, .036),
])

# Place the widest point below the pelvis, then turn the contour in gradually
# toward the knee. Keep the inner thigh clear of the center line.
eve_leg = profile([
    (-8.66, .372, -.082, .070, .068),
    (-8.46, .372, -.100, .116, .114),
    (-8.24, .372, -.116, .122, .126),
    (-8.04, .374, -.116, .130, .138),
    (-7.72, .378, -.108, .154, .166),
    (-7.30, .390, -.126, .212, .222),
    (-6.86, .398, -.152, .256, .264),
    (-6.58, .386, -.128, .230, .236),
    (-6.30, .366, -.086, .190, .194),
    (-6.02, .356, -.032, .194, .208),
    (-5.72, .366, -.022, .236, .250),
    (-5.28, .394, -.032, .316, .340),
    (-4.78, .426, -.052, .382, .406),
    (-4.30, .452, -.078, .426, .438),
    (-3.94, .472, -.100, .450, .446),
    (-3.66, .480, -.104, .460, .446),
    (-3.42, .459, -.094, .437, .418),
    (-3.20, .405, -.080, .367, .354),
    (-2.94, .330, -.064, .260, .214),
    (-2.68, .225, -.048, .062, .068),
], CubicSpline)


def softened(shape, sigma, ends=.18):
    """Resample a profile and gently blur along its length so outlines flow smoothly while
    preserving authored anatomical landmarks and tapered ends."""
    ys = np.arange(shape.x[0], shape.x[-1], .01)
    rows = shape(ys)
    blurred = gaussian_filter1d(rows, sigma / .01, axis=0, mode="nearest")
    keep = np.clip(np.minimum(ys - ys[0], ys[-1] - ys) / ends, 0, 1)[:, None]
    rows = rows + (blurred - rows) * keep
    return PchipInterpolator(ys, rows, extrapolate=False)


def smooth_join(a, b, radius):
    overlap = np.maximum(radius - np.abs(a - b), 0)
    return np.minimum(a, b) - overlap * overlap / (4 * radius)


def bell(x, y, center_x, center_y, width, height):
    return np.exp(-((x - center_x) / width)**2 - ((y - center_y) / height)**2)


def asym_bell(x, y, cx, cy, wx_in, wx_out, wy_down, wy_up, power=2.0):
    """Smooth asymmetric bell for broad sculptural plates (pectorals, lats, core)."""
    dx = x - cx
    dy = y - cy
    wx = np.where(dx >= 0, wx_out, wx_in)
    wy = np.where(dy >= 0, wy_up, wy_down)
    r2 = (np.abs(dx) / wx)**power + (np.abs(dy) / wy)**power
    return np.exp(-r2)


def smoothstep(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def adam_relief(x, y):
    """Wrap the chest around the ribs and carry its outer edge up under the deltoid."""
    # A gently tilted face turns under at the sternum. Only the outer
    # portion of the lower border rises towards the arm.
    edge = -1.71 + .17 * smoothstep(.50, .91, x) + .050 * np.exp(-(x / .16)**2)
    pec = .230 * asym_bell(x, y - edge, .55, 0, .64, .50, .249, .52, power=2.5)
    collar = .050 * bell(x, y - .17 * x, .56, -1.39, .43, .165)
    sternum = -.036 * bell(x, y, 0, -1.65, .080, .29)
    core = (.048 * bell(x, y, .170, -2.24, .185, .238)
            + .042 * bell(x, y, .164, -2.61, .180, .25)
            + .028 * bell(x, y, .135, -3.02, .185, .35))
    flank = .040 * bell(x - .26 * (y + 2.60), y, .44, -2.60, .146, .49)
    front = pec + collar + sternum + core + flank

    upper_back = .071 * bell(x, y, .425, -1.52, .40, .43)
    lats = .080 * bell(x - .32 * (y + 2.07), y, .51, -2.07, .33, .56)
    spine_band = smoothstep(-3.28, -2.76, y) * (1.0 - smoothstep(-1.26, -.92, y))
    spine = -.046 * np.exp(-(x / .16)**2) * spine_band
    cleft = -.032 * np.exp(-(x / .095)**2) * bell(0, y, 0, -3.58, 1, .34)
    rear = upper_back + lats + spine + cleft
    return front, rear


def eve_relief(x, y):
    """Keep the planes of the collar and abdomen softer than the chest and hip curves."""
    collar = .024 * bell(x, y - .10 * x, .44, -1.29, .34, .11)
    core = .022 * bell(x, y, .156, -2.52, .165, .52)
    lower_belly = .014 * bell(x, y, 0, -3.22, .40, .32)
    front = collar + core + lower_belly

    upper_back = .036 * bell(x, y, .33, -1.48, .31, .36)
    spine_band = smoothstep(-3.16, -2.58, y) * (1.0 - smoothstep(-1.24, -.94, y))
    spine = -.044 * np.exp(-(x / .14)**2) * spine_band
    cleft = -.042 * np.exp(-(x / .105)**2) * bell(0, y, 0, -3.48, 1, .38)
    rear = upper_back + spine + cleft
    return front, rear


def soft_ramp(t):
    """Round the turn from a vertical tangent into a sloped surface."""
    return .5 * (t + np.hypot(t, .12))


def adam_forms(field, x, y, z):
    if -4.30 <= y <= -2.58:
        dx = x - 0.280
        dy = y - (-3.50)
        dz = z - (-0.230)
        dz_adj = dz - .14 * soft_ramp(dy)
        ry = .46 if dy >= 0 else .43
        g = (np.sqrt((dx / .326)**2 + (dy / ry)**2 + (dz_adj / .310)**2) - 1.0) * .310
        r_join = 0.16 + 0.08 * smoothstep(-3.78, -3.18, y)
        field = smooth_join(field, g, r_join)
    return field


def eve_forms(field, x, y, z):
    """Turn the chest slightly outward and blend the hips into the lower back."""
    if -2.30 <= y <= -.88:
        bx, by, bz = .314, -1.73, .284
        px, py, pz = x - bx, y - by, z - bz
        ang = np.radians(14.0)
        ca, sa = np.cos(ang), np.sin(ang)
        lx = ca * px - sa * pz
        lz = sa * px + ca * pz
        ly = py
        lz_t = lz + .24 * soft_ramp(ly)
        ry = .406 if ly >= 0 else .286
        rx = np.where(lx >= 0, .364, .284)
        rz = .318
        bust = (np.sqrt((lx / rx)**2 + (ly / ry)**2 + (lz_t / rz)**2) - 1.0) * 0.266
        r_bust = .138 + .124 * smoothstep(-1.92, -1.34, y)
        field = smooth_join(field, bust, r_bust)

    if -4.36 <= y <= -2.40:
        gx, gy, gz = .324, -3.51, -.274
        px, py, pz = x - gx, y - gy, z - gz
        ang = np.radians(8.0)
        ca, sa = np.cos(ang), np.sin(ang)
        lx = ca * px + sa * pz
        lz = -sa * px + ca * pz
        ly = py
        lz_t = lz - .20 * soft_ramp(ly)
        ry = .568 if ly >= 0 else .514
        rx = np.where(lx >= 0, .404, .329)
        rz = .420
        glute = (np.sqrt((lx / rx)**2 + (ly / ry)**2 + (lz_t / rz)**2) - 1.0) * 0.296
        r_glute = 0.140 + 0.095 * smoothstep(-3.74, -3.06, y)
        field = smooth_join(field, glute, r_glute)

    return field


def eve_morph_hint(x, y):
    bust_hint = .25 * asym_bell(x, y, .314, -1.73, .28, .36, .28, .40)
    glute_hint = .25 * asym_bell(x, y, .324, -3.51, .33, .40, .51, .56)
    return bust_hint, glute_hint


def adam_morph_hint(x, y):
    glute_hint = .12 * asym_bell(x, y, .280, -3.50, .30, .33, .43, .46)
    return 0.0, glute_hint


def torso_exponent(y, peak_exp):
    """Subtle superellipse broadening in the chest/upper torso (stronger for Adam),
    pure smooth ellipse at the neck and lower pelvis."""
    band = smoothstep(-2.68, -1.88, y) * (1.0 - smoothstep(-1.18, -.86, y))
    return 2.0 + (peak_exp - 2.0) * band


def section(x, y, z, shape, relief=0, rear=0, exp=2.0):
    if not shape.x[0] <= y <= shape.x[-1]:
        return np.full(np.broadcast_shapes(x.shape, z.shape), 3.0)
    cx, cz, width, depth = shape(y)
    wall = np.maximum(np.where(z > cz, depth + relief, depth + rear), 0.04)
    if exp == 2.0:
        norm = np.hypot((x - cx) / width, (z - cz) / wall)
    else:
        norm = (np.abs((x - cx) / width)**exp + np.abs((z - cz) / wall)**exp)**(1.0 / exp)
    return (norm - 1.0) * min(width, depth)


def torso_field(x, y, z):
    # Round the meeting line of mirrored volumes without narrowing the leg gap.
    mirrored = np.hypot(x, .050)
    front, rear = F["relief"](mirrored, y)
    exp = torso_exponent(y, F["trunk_exp"])
    # Close each end with a rounded cap. Keep distances continuous across
    # the last section so projection and normals agree at the neck and pelvis.
    trunk = F["trunk"]
    bottom, top = trunk.x[0], trunk.x[-1]
    d = section(x, np.clip(y, bottom, top), z, trunk, front, rear, exp=exp)
    d = -smooth_join(-d, min(y - bottom, top - y), .075)
    return F["forms"](d, mirrored, y, z)


def ellipsoid(x, y, z, center, axes):
    return (np.sqrt(((x-center[0])/axes[0])**2 + ((y-center[1])/axes[1])**2
                    + ((z-center[2])/axes[2])**2) - 1) * min(axes)


def round_box(u, a, t, center, half, r):
    qu = np.abs(u - center[0]) - half[0] + r
    qa = np.abs(a - center[1]) - half[1] + r
    qt = np.abs(t - center[2]) - half[2] + r
    outside = np.sqrt(np.maximum(qu, 0)**2 + np.maximum(qa, 0)**2 + np.maximum(qt, 0)**2)
    return outside + np.minimum(np.maximum(qu, np.maximum(qa, qt)), 0) - r


def segment(u, a, t, p, q, r0, r1):
    d = np.subtract(q, p)
    h = np.clip(((u-p[0])*d[0] + (a-p[1])*d[1] + (t-p[2])*d[2]) / np.dot(d, d), 0, 1)
    dist = np.sqrt((u-p[0]-h*d[0])**2 + (a-p[1]-h*d[1])**2 + (t-p[2]-h*d[2])**2)
    return dist - (r0 + (r1 - r0) * h)


# Hand frame: hangs naturally along the relaxed lower forearm axis, palm turned softly
# inward toward the thigh so the back of the hand faces outward and slightly forward.
DOWN = np.array([.14, -1, 0]) / np.hypot(.14, 1)
_back = np.array([np.cos(np.radians(26)), 0, np.sin(np.radians(26))])
BACK = _back - DOWN * np.dot(_back, DOWN)
BACK /= np.linalg.norm(BACK)
ACROSS = np.cross(DOWN, BACK)        # pinky (-) to index & thumb (+)

# Continuous ergonomic hand profile along u (wrist -> palm -> gently curled sculpted fingers):
# (u, lateral center ca, half-width half_a, curl offset t_center, half-thickness half_t).
# Smoothly matches the forearm at the wrist (zero horizontal wrist crease), flows across a
# softly contoured palm, and tapers organically into a rounded ergonomic finger silhouette
# (neither a blunt paddle nor a sharp fin).
hand_sections = profile([
    (-.08,  .000, .060,  .000, .055),
    ( .00,  .000, .098,  .002, .078),
    ( .12,  .002, .134,  .006, .064),
    ( .24,  .004, .156,  .005, .058),
    ( .36,  .006, .162, -.004, .055),
    ( .48,  .008, .158, -.024, .049),
    ( .60,  .014, .148, -.058, .043),
    ( .70,  .022, .130, -.098, .037),
    ( .77,  .029, .102, -.130, .031),
    ( .815, .034, .062, -.152, .024),
    ( .838, .037, .026, -.164, .018),
])
_hand_dt_du = hand_sections.derivative()


def hand_field(x, y, z, wrist):
    px, py, pz = x - wrist[0], y - wrist[1], z - wrist[2]
    u = px*DOWN[0] + py*DOWN[1] + pz*DOWN[2]
    a = px*ACROSS[0] + py*ACROSS[1] + pz*ACROSS[2]
    t = px*BACK[0] + py*BACK[1] + pz*BACK[2]

    uc = np.clip(u, hand_sections.x[0], hand_sections.x[-1])
    ca, ha, tc, ht = np.moveaxis(hand_sections(uc), -1, 0)
    # Divide normal offset by sec(slope) so thickness stays uniform as the fingers curl.
    dt_du = _hand_dt_du(uc)[..., 2]
    tn = (t - tc) / np.hypot(1.0, dt_du)

    # Gently domed dorsum (+t) and subtle ergonomic palm hollow (-t) across the metacarpals.
    palm_band = np.exp(-((uc - .28) / .18)**2)
    a_norm = np.clip((a - ca) / np.maximum(ha, 1e-4), -1.0, 1.0)
    dome = .012 * (1.0 - a_norm * a_norm) * np.exp(-((uc - .30) / .28)**2)
    hollow = -.012 * np.exp(-((a + .01) / .095)**2) * palm_band
    ht_eff = np.maximum(np.where(tn >= 0, ht + dome, ht + hollow), 0.014)

    # Smooth rounded-stadium cross-section in (a, tn) + rounded 3D closure at wrist & tip.
    r = np.minimum(ha, ht_eff) * .96
    qa = np.abs(a - ca) - ha + r
    qt = np.abs(tn) - ht_eff + r
    sect = np.hypot(np.maximum(qa, 0), np.maximum(qt, 0)) + np.minimum(np.maximum(qa, qt), 0) - r
    ends = np.maximum(hand_sections.x[0] - u, u - hand_sections.x[-1])
    blade = np.hypot(np.maximum(sect, 0), np.maximum(ends, 0)) + np.minimum(np.maximum(sect, ends), 0)

    # Soft thenar thumb-base pad blending seamlessly out of the palm.
    thenar = ellipsoid(u, a, t, (.19, .108, -.026), (.155, .078, .060))
    hand = smooth_join(blade, thenar, .072)

    # Ergonomic, gracefully tapered thumb curving naturally alongside the index edge.
    t1 = segment(u, a, t, (.09, .114, -.014), (.28, .190, -.056), .052, .043)
    t2 = segment(u, a, t, (.28, .190, -.056), (.468, .184, -.104), .043, .031)
    thumb = smooth_join(t1, t2, .052)
    return smooth_join(hand, thumb, .054)


# Ergonomic generic foot last (no separate toes): compact rounded heel, natural sweeping
# instep/dorsum arch (not a flat flipper), sculpted midfoot waist & medial arch, smooth
# asymmetric forefoot/toe-box curving gently toward the big-toe side, grounded flat sole.
_foot_rel = [
    (-.255,  .000, .034, .118, .042),
    (-.215,  .000, .096, .225, .004),
    (-.130,  .000, .128, .295, .000),
    (-.020,  .004, .136, .358, .000),
    ( .120,  .012, .144, .325, .000),
    ( .260,  .014, .162, .272, .000),
    ( .400,  .008, .190, .218, .000),
    ( .540,  .000, .212, .176, .000),
    ( .660, -.008, .212, .152, .000),
    ( .760, -.022, .198, .134, .000),
    ( .845, -.042, .166, .116, .000),
    ( .905, -.062, .118, .094, .002),
    ( .942, -.078, .062, .068, .005),
    ( .958, -.086, .022, .044, .008),
]
foot_sections = profile([(f, cl, hw, SOLE_Y + top, SOLE_Y + bot) for f, cl, hw, top, bot in _foot_rel])


def foot_field(x, y, z, foot_center, toe_out_deg):
    rad = np.radians(toe_out_deg)
    c, s = np.cos(rad), np.sin(rad)
    dx, dz = x - foot_center[0], z - foot_center[2]
    lateral = c * dx - s * dz
    forward = s * dx + c * dz
    f = np.clip(forward, foot_sections.x[0], foot_sections.x[-1])
    cl, hw, top, bottom = np.moveaxis(foot_sections(f), -1, 0)
    hh = (top - bottom) / 2
    r = np.minimum(hw, hh) * .90
    qa = np.abs(lateral - cl) - hw + r
    qy = np.abs(y - (top + bottom) / 2) - hh + r
    sect = np.hypot(np.maximum(qa, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qa, qy), 0) - r
    ends = np.maximum(foot_sections.x[0] - forward, forward - foot_sections.x[-1])
    foot = np.hypot(np.maximum(sect, 0), np.maximum(ends, 0)) + np.minimum(np.maximum(sect, ends), 0)
    # Clean, grounded flat sole under heel, lateral edge, and forefoot with an ergonomic
    # medial longitudinal arch lifted smoothly under the inner instep.
    arch = .062 * np.exp(-((lateral + .115) / .110)**2 - ((forward - .21) / .22)**2)
    return np.maximum(foot, SOLE_Y + arch - y)


def scaled(field, center, k, x, y, z, *args):
    return field(center[0] + (x - center[0]) / k, center[1] + (y - center[1]) / k,
                 center[2] + (z - center[2]) / k, *args) * k


def figure_field(x, y, z):
    field = torso_field(x, y, z)
    arm, leg = F["arm"], F["leg"]
    wrist = F["wrist"]
    if arm.x[0] <= y <= arm.x[-1]:
        # Let the shoulder blend fade completely before the arm profile ends.
        top_r, low_r = F["arm_blend"]
        radius = low_r + (top_r - low_r) * smoothstep(-1.74, -1.24, y)
        radius *= smoothstep(arm.x[-1], arm.x[-1] - .24, y)
        field = smooth_join(field, section(x, y, z, arm), max(radius, .005))
    if wrist[1] - 1.05 < y < wrist[1] + 0.45:
        # Tight, flush wrist join (zero swollen cuff puff, zero horizontal crease).
        r_wh = 0.055 * smoothstep(arm.x[0], arm.x[0] + 0.20, y) * (1.0 - smoothstep(wrist[1] + 0.04, wrist[1] + 0.22, y))
        field = smooth_join(field, scaled(hand_field, wrist, F["hand"], x, y, z, wrist), max(r_wh, 0.005))
    if leg.x[0] <= y <= leg.x[-1]:
        # Broaden the blend over the pelvis, then taper it away above the hip.
        crotch_y = F["crotch_y"]
        radius = (.080 + .043 * smoothstep(crotch_y, crotch_y + .50, y)) * smoothstep(-2.68, -3.46, y)
        field = smooth_join(field, section(x, y, z, leg), max(radius, 0.005))
    if y < SOLE_Y + 0.72:
        fc = F["foot_center"]
        field = smooth_join(field, scaled(foot_field, fc, F["foot"], x, y, z, fc, F["toe_out"]), .18)
    return field


FIGURES = {
    "Adam": dict(
        trunk=softened(adam_trunk, .095),
        arm=softened(adam_arm, .085),
        leg=softened(adam_leg, .13),
        relief=adam_relief,
        forms=adam_forms,
        morph_hint=adam_morph_hint,
        trunk_exp=2.62,
        arm_blend=(.24, .050),
        crotch_y=-3.98,
        wrist=np.array([1.145, -4.23, .134]),
        hand=1.09,
        foot_center=np.array([.472, SOLE_Y, -.095]),
        toe_out=16.0,
        foot=1.00,
        height=1.00,
    ),
    "Eve": dict(
        trunk=softened(eve_trunk, .095),
        arm=softened(eve_arm, .088),
        leg=softened(eve_leg, .13),
        relief=eve_relief,
        forms=eve_forms,
        morph_hint=eve_morph_hint,
        trunk_exp=2.04,
        arm_blend=(.26, .085),
        crotch_y=-3.86,
        wrist=np.array([1.368, -3.86, .059]),
        hand=.87,
        foot_center=np.array([.372, SOLE_Y, -.095]),
        toe_out=13.0,
        foot=.88,
        # 91.3% below neck (-0.40) -> sole at -8.014; with 0.98x head (+0.599), total height
        # is 8.61 units = 92.0% of Adam's 9.36 units (~5'6.5" / 169 cm beside 6'0.5" / 184 cm).
        height=.913,
    ),
}
F = FIGURES["Adam"]

NECK = (0, -.40, 0)


def body_field(x, y, z):
    k = F["height"]
    if k == 1:
        return figure_field(x, y, z)
    return figure_field(x / k, NECK[1] + (y - NECK[1]) / k, z / k) * k


def usd_array(rows, item_format):
    return ", ".join(item_format % tuple(row) for row in rows)


XS = np.arange(-2.24, 2.24 + STEP/2, STEP)
YS = np.arange(SOLE_Y - 0.14, .12, STEP)
ZS = np.arange(-.92, 1.06, STEP)


def sample(name):
    """The figure's field on the grid (bounds in model units, so STEP can change freely)."""
    global F
    F = FIGURES[name]
    x, z = np.abs(XS[:, None]), ZS[None, :]
    volume = np.stack([body_field(x, y, z) for y in YS], axis=1).astype(np.float32)
    # Polish the joined surfaces in 3D before extracting vertices and normals.
    # Fade above the wrists and inner thighs to preserve the small clearances.
    k = F["height"]
    local_y = NECK[1] + (YS - NECK[1]) / k
    start = np.searchsorted(local_y, -3.80)
    upper = volume[:, start:, :]
    weight = smoothstep(-3.80, -3.42, local_y[start:])
    smooth = gaussian_filter(upper, sigma=.028 * k / STEP, mode="nearest")
    upper += (smooth - upper) * weight[None, :, None]
    return volume


def build_neighbors(n_verts, faces):
    edges = np.vstack([
        faces[:, [0, 1]], faces[:, [1, 0]],
        faces[:, [1, 2]], faces[:, [2, 1]],
        faces[:, [2, 0]], faces[:, [0, 2]],
    ])
    src, dst = edges[:, 0], edges[:, 1]
    deg = np.bincount(src, minlength=n_verts).astype(np.float64)
    return src, dst, np.maximum(deg, 1.0)[:, None]


def laplacian_avg(verts, src, dst, deg):
    acc = np.zeros_like(verts, dtype=np.float64)
    np.add.at(acc, src, verts[dst])
    return acc / deg


def volume_project(points, volume, steps=4, max_step=0.02, tangent_relax=0.0, neighbors=None):
    grid = (XS, YS, ZS)
    field = RegularGridInterpolator(grid, volume, bounds_error=False, fill_value=1.0)
    gradient = [RegularGridInterpolator(grid, g, bounds_error=False, fill_value=0.0)
                for g in np.gradient(volume, STEP)]
    p = points.astype(np.float64).copy()
    for _ in range(steps):
        f = field(p)
        g = np.column_stack([gi(p) for gi in gradient])
        g2 = np.maximum((g * g).sum(1), 1e-8)
        step = (f / g2)[:, None] * g
        length = np.linalg.norm(step, axis=1, keepdims=True)
        p -= step * np.minimum(1.0, max_step / np.maximum(length, 1e-9))
        if tangent_relax > 0 and neighbors is not None:
            src, dst, deg = neighbors
            avg = laplacian_avg(p, src, dst, deg)
            n = g / np.sqrt(g2)[:, None]
            delta = avg - p
            delta -= (delta * n).sum(1, keepdims=True) * n
            p += tangent_relax * delta
    return p


def volume_normals(points, volume):
    grid = (XS, YS, ZS)
    gradient = [RegularGridInterpolator(grid, g, bounds_error=False, fill_value=0.0)
                for g in np.gradient(volume, STEP)]
    g = np.column_stack([gi(points) for gi in gradient])
    length = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-10)
    return g / length


def march(volume):
    vertices, faces, _, _ = marching_cubes(volume, level=0, spacing=(STEP,)*3,
                                           allow_degenerate=False)
    vertices = vertices.astype(np.float64) + (XS[0], YS[0], ZS[0])
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    if np.sum(triangles[:,0] * face_normals) < 0:
        faces = faces[:, ::-1]
    neighbors = build_neighbors(len(vertices), faces)
    vertices = volume_project(vertices, volume, steps=4, max_step=0.015,
                              tangent_relax=0.22, neighbors=neighbors)
    vertices = volume_project(vertices, volume, steps=2, max_step=0.015)
    return vertices, faces, neighbors


def section_points(x, y, z, shape):
    rows = shape(np.clip(y, shape.x[0], shape.x[-1]))
    cx, cz, width, depth = rows.T
    d = (np.hypot((x - cx) / width, (z - cz) / depth) - 1) * np.minimum(width, depth)
    return np.where((y < shape.x[0]) | (y > shape.x[-1]), 3.0, d)


def morph_target(vertices, faces, neighbors, source, target, volume):
    """Carry each vertex of the source figure onto the target figure's surface, keeping
    the source topology, so the app can blend the two shapes vertex for vertex."""
    a, b = FIGURES[source], FIGURES[target]
    x, y, z = vertices.T
    side, ax = np.sign(x) + (x == 0), np.abs(x)

    def rows(shape, yy):
        return shape(np.clip(yy, shape.x[0], shape.x[-1])).T

    def warp_y_torso(yy):
        t = smoothstep(-0.40, a["crotch_y"], yy)
        shift = (b["crotch_y"] - a["crotch_y"]) * t * (1.0 - smoothstep(a["crotch_y"], SOLE_Y, yy))
        return yy + shift

    def remap_torso(px, yy, pz):
        yb = warp_y_torso(yy)
        cxa, cza, wa, da = rows(a["trunk"], yy)
        cxb, czb, wb, db = rows(b["trunk"], yb)
        tx = cxb + (px - cxa) * wb / wa
        fa, ra = a["relief"](px, yy)
        ha_f, ha_r = a["morph_hint"](px, yy)
        fb, rb = b["relief"](np.abs(tx), yb)
        hb_f, hb_r = b["morph_hint"](np.abs(tx), yb)
        wall_a = np.maximum(np.where(pz > cza, da + fa + ha_f, da + ra + ha_r), 0.04)
        wall_b = np.maximum(np.where(pz > cza, db + fb + hb_f, db + rb + hb_r), 0.04)
        tz = czb + (pz - cza) * wall_b / wall_a
        return tx, yb, tz

    sigmoid = lambda v: 1 / (1 + np.exp(np.clip(v / .08, -50, 50)))
    torso_d = section_points(ax, y, z, a["trunk"])
    wa_pos, wb_pos = a["wrist"], b["wrist"]
    # Below the pelvis the forearm and thigh share elevations. Separate
    # them across the empty space between the outer thigh and the palm.
    arm_side = smoothstep(.88, .94, ax)
    in_arm = (y >= a["arm"].x[0]) & (y <= a["arm"].x[-1])
    arm_w = sigmoid(section_points(ax, y, z, a["arm"]) - torso_d) * in_arm
    arm_w += (arm_side - arm_w) * smoothstep(-3.60, -3.78, y)
    leg_w = np.maximum(sigmoid(section_points(ax, y, z, a["leg"]) - torso_d),
                       smoothstep(-4.02, -4.38, y))
    leg_w *= 1 - arm_w
    torso_w = 1 - arm_w - leg_w

    tx, ty, tz = remap_torso(ax, y, z)

    arm_t = np.clip((y - (-1.10)) / (wa_pos[1] - (-1.10)), 0.0, 1.0)
    ay_b = y + (wb_pos[1] - wa_pos[1]) * arm_t
    cxa, cza, wa, da = rows(a["arm"], y)
    cxb, czb, wb, db = rows(b["arm"], ay_b)
    rx = cxb + (ax - cxa) * wb / wa
    rz = czb + (z - cza) * db / da
    k = b["hand"] / a["hand"]
    hand_w = smoothstep(wa_pos[1] + 0.28, wa_pos[1] - 0.04, y)
    hx = wb_pos[0] + (ax - wa_pos[0]) * k
    hy = wb_pos[1] + (y  - wa_pos[1]) * k
    hz = wb_pos[2] + (z  - wa_pos[2]) * k
    arm_x = rx + (hx - rx) * hand_w
    arm_y = ay_b + (hy - ay_b) * hand_w
    arm_z = rz + (hz - rz) * hand_w

    ly_b = warp_y_torso(y)
    cxa, cza, wa, da = rows(a["leg"], y)
    cxb, czb, wb, db = rows(b["leg"], ly_b)
    lx = cxb + (ax - cxa) * wb / wa
    lz = czb + (z - cza) * db / da
    fa_pos, fb_pos = a["foot_center"], b["foot_center"]
    kf = b["foot"] / a["foot"]
    d_ang = np.radians(b["toe_out"] - a["toe_out"])
    cd, sd = np.cos(d_ang), np.sin(d_ang)
    fdx, fdz = (ax - fa_pos[0]) * kf, (z - fa_pos[2]) * kf
    fx = fb_pos[0] + cd * fdx + sd * fdz
    fy = fb_pos[1] + (y - fa_pos[1]) * kf
    fz = fb_pos[2] - sd * fdx + cd * fdz
    foot_w = smoothstep(SOLE_Y + 0.64, SOLE_Y + 0.34, y)
    leg_x = lx + (fx - lx) * foot_w
    leg_y = ly_b + (fy - ly_b) * foot_w
    leg_z = lz + (fz - lz) * foot_w

    qx = torso_w * tx + arm_w * arm_x + leg_w * leg_x
    qy = torso_w * ty + arm_w * arm_y + leg_w * leg_y
    qz = torso_w * tz + arm_w * arm_z + leg_w * leg_z

    kh = b["height"] / a["height"]
    p = np.column_stack([side * qx * kh, NECK[1] + (qy - NECK[1]) * kh, qz * kh])

    p = volume_project(p, volume, steps=26, max_step=0.022, tangent_relax=0.25, neighbors=neighbors)
    p = volume_project(p, volume, steps=8, max_step=0.015, tangent_relax=0.12, neighbors=neighbors)
    p = volume_project(p, volume, steps=4, max_step=0.012)

    grid = (XS, YS, ZS)
    field = RegularGridInterpolator(grid, volume, bounds_error=False, fill_value=1.0)
    err = np.abs(field(p))
    e01 = np.linalg.norm(p[faces[:, 1]] - p[faces[:, 0]], axis=1)
    e12 = np.linalg.norm(p[faces[:, 2]] - p[faces[:, 1]], axis=1)
    e20 = np.linalg.norm(p[faces[:, 0]] - p[faces[:, 2]], axis=1)
    emax = np.maximum(e01, np.maximum(e12, e20))
    print(f"Morph {source}->{target} SDF residual: median={np.median(err):.5f}, "
          f"p99={np.percentile(err, 99):.5f}, max={err.max():.5f} | "
          f"max edge={emax.max():.4f}, tris>0.06={(emax > 0.06).sum()}")
    return p


def write_usdz(name, vertices, faces, volume):
    asset = RESOURCES / f"{name}.usdz"
    normals = volume_normals(vertices, volume)
    with TemporaryDirectory() as temp:
        work = Path(temp)
        source = work / f"{name}.usda"
        source.write_text('''#usda 1.0
(
    defaultPrim = "%s"
    metersPerUnit = 1
    upAxis = "Y"
)
def Mesh "%s" {
    uniform token subdivisionScheme = "none"
    uniform token orientation = "rightHanded"
    int[] faceVertexCounts = [%s]
    int[] faceVertexIndices = [%s]
    point3f[] points = [%s]
    normal3f[] normals = [%s] (interpolation = "vertex")
}
''' % (name, name, ", ".join(["3"] * len(faces)), usd_array(faces,"%d, %d, %d"),
       usd_array(vertices,"(%.5f, %.5f, %.5f)"), usd_array(normals,"(%.5f, %.5f, %.5f)")))
        subprocess.run(["usdcat", "--flatten", source.name, "-o", f"{name}.usdc"], cwd=work, check=True)
        subprocess.run(["usdzip", f"{name}.usdz", f"{name}.usdc"], cwd=work, check=True)
        (work / f"{name}.usdz").replace(asset)
    print(f"{asset.name}: {len(vertices):,} vertices, {len(faces):,} triangles")


if __name__ == "__main__":
    adam_volume = sample("Adam")
    vertices, faces, neighbors = march(adam_volume)
    write_usdz("Adam", vertices, faces, adam_volume)
    eve_volume = sample("Eve")
    eve = morph_target(vertices, faces, neighbors, "Adam", "Eve", eve_volume)
    write_usdz("Eve", eve, faces, eve_volume)
    F = FIGURES["Adam"]
