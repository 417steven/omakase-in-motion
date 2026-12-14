"""Ball-sushi lattice and bond law, numpy only (no simulator), shared by the MuJoCo env
(omakase/balls.py) and the Isaac Sim port (omakase_isaac/isaac/balls_isaac.py).
Split out of balls.py on 2026-12-09; see balls.py for the model and its calibration."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

# team press test, 2026-12-07 (force-deformation.csv); one specimen, three loadings
REAL_DIMS = (0.0517, 0.025, 0.024)     # m: length, width, height
REAL_MASS = 0.0172                     # kg


@dataclass
class BallMaterial:
    """Macroscopic bond material, Pa (see module doc). Defaults are replaced by the press-test fit."""
    E: float = 8.0e4          # elastic (unloading) modulus
    sy0: float = 100.0        # compressive yield at zero compaction
    sy1: float = 4.0e3        # hardening, linear in the bond's plastic compaction
    sy2: float = 8.0e3        # hardening, quadratic
    st: float = 3.0e3         # tensile strength: a bond breaks above this
    syt: float = 1.0e12       # tensile yield (2026-12-10): a bond pulled above this lengthens for good
                              # (rice spread sideways stays spread); 1e12 = off, the old model
    rt: float = 0.0           # hardening tensile yield (2026-12-10): rt x the compressive yield law, in
                              # the bond's plastic stretch, so spreading sideways gets harder the more it
                              # spreads (a constant syt lets the block shear flat at no force); 0 = off
    w_face: float = 0.5       # face-diagonal bonds relative to axial
    w_body: float = 0.25      # body-diagonal bonds
    zeta: float = 0.3         # bond damping ratio (numerical, not a material property)

    def scaled(self, k=1.0, y=1.0, t=1.0):
        """per-episode variation: stiffness x k, yield x y, tensile strength x t"""
        return replace(self, E=self.E * k, sy0=self.sy0 * y, sy1=self.sy1 * y, sy2=self.sy2 * y, st=self.st * t)


def graded_cells(L, fine, coarse, mode, band=0.0, ratio=1.5, exact_band=False):
    """Cell sizes (m) that split [-L/2, L/2] along one axis; the ball sits at each cell's centre.
    mode "ends": fine cells at both faces growing (x ratio) to coarse in the middle (width: the
    faces the pads squeeze); "center": a fine band of width `band` in the middle growing to coarse
    towards both ends (length: where the pads grip); "none": uniform cells of about `coarse`."""
    if mode == "none" or fine >= coarse:
        n = max(1, int(round(L / coarse)))
        return np.full(n, L / n)
    grow, h = [], (fine * ratio if exact_band else fine)   # exact_band: the band alone is fine
    while h < coarse:
        grow.append(h)
        h *= ratio
    if mode == "ends":
        rem = L - 2 * sum(grow)
        while rem < 0.5 * coarse and grow:               # thin block: drop the coarsest growth cells
            rem += 2 * grow.pop()
        nm = max(1, int(round(rem / coarse)))
        mid = rem / nm
        half = sorted(grow + [mid] * (nm // 2))          # face inwards, never shrinking
        cells = half + [mid] * (nm % 2) + half[::-1]
    elif mode == "center":
        nb = max(1, int(round(band / fine)))
        side = (L - nb * fine) / 2
        while sum(grow) > side - 0.5 * coarse and grow:
            grow.pop()
        rem = side - sum(grow)
        nm = max(1, int(round(rem / coarse)))
        out = sorted(grow + [rem / nm] * nm)             # from the band outwards, never shrinking
        cells = out[::-1] + [fine] * nb + out
    else:
        raise ValueError(mode)
    cells = np.array(cells, float)
    return cells * (L / cells.sum())


class BallLattice:
    """Ball positions (sushi frame: x length, y width, z up, origin at the block centre) and bonds.

    grade=None: the uniform nx x ny x nz grid used up to 2026-12-09 (bond scale = mean spacing s).
    grade=(fine_mm, coarse_mm, band_mm, nz): locally refined grid (2026-12-09). Small balls where the
    pads touch the sushi - both width faces (y) and a band of `band_mm` around the middle of the
    length (x), where the gripper closes - and large balls elsewhere; nz uniform layers in height.
    Each ball stands for the box cell around it (mass = cell volume share, radius = half the cell
    size along the faces it sits on), and every bond is scaled by its own cell sizes so the same
    macroscopic material (Pa) applies: axial k = E * A / L (A = cross-section the bond carries),
    diagonal k = E * w * g (g = geometric mean of the spans), force limits = sigma * A (or g^2)."""

    def __init__(self, n=(6, 3, 3), dims=REAL_DIMS, grade=None, plan=4.0):
        """plan: nigiri with exp < 0 only - plan-view superellipse exponent (2 = ellipse, larger = boxier)"""
        self.dims, self.grade = tuple(float(v) for v in dims), (None if grade is None else tuple(grade))
        self.plan = float(plan)
        self.collide, self.core = False, 0.0
        if grade is not None and grade[0] == "nigiri":
            self._build_nigiri(*grade[1:])
            return
        if grade is None:
            n = tuple(int(v) for v in n)
            cells = [np.full(n[a], self.dims[a] / n[a]) for a in range(3)]
        else:
            fine, coarse, band, nz = grade
            cells = [graded_cells(self.dims[0], fine / 1e3, coarse / 1e3, "center", band / 1e3),
                     graded_cells(self.dims[1], fine / 1e3, coarse / 1e3, "ends"),
                     np.full(int(nz), self.dims[2] / int(nz))]
        self.cells = cells
        self.n = tuple(len(c) for c in cells)
        nx, ny, nz = self.n
        ctr = [np.cumsum(c) - c / 2 - L / 2 for c, L in zip(cells, self.dims)]
        self.d = np.array([c.mean() for c in cells])                       # mean spacing per axis
        self.s = float(self.d.mean())                                       # mean spacing (uniform bond scaling)
        idx = np.array([(i, j, k) for i in range(nx) for j in range(ny) for k in range(nz)])
        self.idx = idx
        self.pos = np.stack([ctr[0][idx[:, 0]], ctr[1][idx[:, 1]], ctr[2][idx[:, 2]]], 1)   # (N, 3)
        self.N = len(idx)
        h = np.stack([cells[0][idx[:, 0]], cells[1][idx[:, 1]], cells[2][idx[:, 2]]], 1)  # cell size per ball
        vol = h.prod(1)
        self.mfrac = vol / vol.sum()                                        # mass share per ball
        if grade is None:
            self.radii = np.full(self.N, 0.5 * float(self.d.min()))
        else:                                                               # flush with the faces it lies on
            edge = (idx == 0) | (idx == np.array(self.n) - 1)
            hb = np.where(edge, h, np.inf)
            self.radii = 0.5 * np.where(edge.any(1), hb.min(1), h.min(1))
        self.r = float(self.radii.min())
        lookup = {tuple(v): a for a, v in enumerate(idx)}
        pairs, kinds = [], []
        for a, (i, j, k) in enumerate(idx):
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        b = lookup.get((i + di, j + dj, k + dk))
                        if b is None or b <= a:
                            continue
                        pairs.append((a, b)); kinds.append(abs(di) + abs(dj) + abs(dk) - 1)
        self.bonds = np.array(pairs)                                        # (B, 2)
        self.kind = np.array(kinds)                                         # 0 axial, 1 face, 2 body
        self.L0 = np.linalg.norm(self.pos[self.bonds[:, 1]] - self.pos[self.bonds[:, 0]], axis=1)
        # per-bond scales: k = E * w * bond_ks, force limits = sigma * w * bond_area
        if grade is None:
            self.bond_ks = np.full(len(self.bonds), self.s)
            self.bond_area = np.full(len(self.bonds), self.s * self.s)
        else:
            a, b = self.bonds[:, 0], self.bonds[:, 1]
            span = np.abs(self.pos[b] - self.pos[a])                        # centre distance per axis
            thick = np.minimum(h[a], h[b])                                  # carried thickness per axis
            moving = (idx[b] != idx[a])
            ext = np.where(moving, span, thick)
            g = np.cbrt(ext.prod(1))
            ax = self.kind == 0
            A = np.where(moving, 1.0, thick).prod(1)                        # product of the two other axes
            L = np.where(moving, span, 0.0).sum(1)
            self.bond_ks = np.where(ax, A / np.maximum(L, 1e-12), g)
            self.bond_area = np.where(ax, A, g * g)
        # width rows: chains of axial bonds along y, one per (x, z) column of the grid
        dvec = idx[self.bonds[:, 1]] - idx[self.bonds[:, 0]]
        self.ybond = (self.kind == 0) & (dvec[:, 1] != 0)
        self.xbond = (self.kind == 0) & (dvec[:, 0] != 0)
        row_of = {}
        for b in np.flatnonzero(self.ybond):
            i, _, k = idx[self.bonds[b, 0]]
            row_of.setdefault((i, k), []).append(b)
        self.rows = [np.array(v) for v in row_of.values()]
        # the two end balls of each width row (j = 0 and j = ny - 1)
        self.row_ends = np.array([(lookup[(i, 0, k)], lookup[(i, ny - 1, k)]) for (i, k) in row_of])
        self.rest_span = float(ctr[1][-1] - ctr[1][0])                     # centre-to-centre, end balls
        self.row_r = self.radii[self.row_ends].sum(1)                     # end-ball radii per row
        self.row_rest = np.full(len(self.row_ends), self.rest_span) + self.row_r
        self.width0 = float(self.row_rest.max())

    # ------------------------------------------------------------------ nigiri (2026-12-09)
    def _build_nigiri(self, fine=2.5, coarse=5.0, band=20.0, exp=3.0, collide=1, core=0.0, ratio=1.5, step=0.0, *side):
        """Rice block of a nigiri: flat bottom, rounded top and ends, the extents of the measured
        sushi (dims). Inside: superellipsoid (|x|/a)^e + (|y|/b)^e + (z'/H)^e <= 1, z' from the bottom
        (exp 0 = the plain box). Small balls only in the middle `band` mm of the length (where the
        pads grip), over the whole cross-section; growing (x1.5 per slab) to `coarse` mm towards both
        ends. Each slab along x is a near-cubic grid of its own spacing; slabs of different spacing
        meet non-conformingly, so bonds come from box contacts: every ball owns a box cell, and two
        cells that touch on a face / edge / corner get an axial / face / body bond (weights w as the
        uniform grid). Scales: face k = E A / L (A = shared face area), edge / corner k = E w g with
        g = cbrt(product of the spans), force limits = sigma A or sigma g^2; on a uniform grid this
        is exactly the old model. collide=1: balls collide with balls they are not bonded to.
        core > 0: hard core - a bond pressed below core x its rest length pushes back elastically
        (no yield), so two bonded balls cannot be squeezed through each other (BondModel.forces).
        ratio: growth per slab from the band outwards (1.2 = gentle, e.g. 2.5 -> 3.0 -> 3.6 -> 4 mm).
        step > 0 (mm): instead, slabs from the band outwards go fine*ratio, +step, ... up to coarse, then
        coarse until the end; the band keeps whatever is left (>= band), in cells of about `fine`
        (e.g. 2.5 / 4 / 20 / ratio 1.2 / step 0.5: 3.0, 3.5, 4.0, 4.0 mm per side, band 22.5 mm).
        side (mm, from the band outwards, e.g. 3.0 3.0 3.5 3.75): the slabs of each side given
        explicitly; the band is the rest of the length in cells of about `fine` (coarse, band, ratio,
        step are then unused).
        exp < 0 (2026-12-09, "loaf"): smooth shape instead of the superellipsoid, q = -exp:
        rho = ((|x|/a)^p + (|y|/b)^p)^(1/p) (plan view, p = self.plan), inside if rho^q + (z'/H)^q <= 1
        (flat bottom, domed top whose roundness is q: 2 = elliptic dome, larger = flatter top and
        steeper sides). The whole box grid is deformed onto that shape (_morph), so the outline is
        smooth, not stair-stepped, and every layer of the grid is kept."""
        L, W, H = self.dims
        self.collide, self.core = bool(collide), float(core)
        if side:
            side = [float(v) for v in side]
            nb = max(1, int(round((L * 1e3 - 2 * sum(side)) / fine)))
            xc = np.array(side[::-1] + [fine] * nb + side, float) / 1e3
            xc *= L / xc.sum()
        elif step > 0:
            side, h, room = [], fine * ratio, (L * 1e3 - band) / 2       # mm, per side
            while sum(side) + min(h, coarse) <= room + 1e-9:
                side.append(min(h, coarse)); h += step
            nb = max(1, int(round((L * 1e3 - 2 * sum(side)) / fine)))
            xc = np.array(side[::-1] + [fine] * nb + side, float) / 1e3
            xc *= L / xc.sum()
        else:
            xc = graded_cells(L, fine / 1e3, coarse / 1e3, "center", band / 1e3, ratio=float(ratio), exact_band=True)
        x_lo = np.concatenate([[0.0], np.cumsum(xc)[:-1]]) - L / 2
        lo, hi, ijk = [], [], []
        for i, hx in enumerate(xc):
            ny, nz = max(1, int(round(W / hx))), max(1, int(round(H / hx)))
            hy, hz = W / ny, H / nz
            for j in range(ny):
                for k in range(nz):
                    c = np.array([x_lo[i] + hx / 2, -W / 2 + (j + 0.5) * hy, -H / 2 + (k + 0.5) * hz])
                    if exp > 0 and ((abs(c[0]) / (L / 2)) ** exp + (abs(c[1]) / (W / 2)) ** exp
                                    + ((c[2] + H / 2) / H) ** exp) > 1.0:
                        continue
                    lo.append(c - [hx / 2, hy / 2, hz / 2]); hi.append(c + [hx / 2, hy / 2, hz / 2]); ijk.append((i, j, k))
        lo, hi, idx = np.array(lo), np.array(hi), np.array(ijk)
        self.cells = [xc]
        self.idx, self.N = idx, len(idx)
        self.pos = (lo + hi) / 2
        h = hi - lo
        self.d = h.mean(0)
        self.s = float(self.d.mean())
        vol = h.prod(1)
        self.mfrac = vol / vol.sum()
        self.radii = 0.5 * h.min(1)
        self.n = (len(xc), int(idx[:, 1].max()) + 1, int(idx[:, 2].max()) + 1)
        # box contacts: gap per axis (< 0 = overlap length), all gaps <= tol -> touching
        tol = 1e-7
        A, B = np.triu_indices(self.N, 1)
        gap = np.maximum(lo[A], lo[B]) - np.minimum(hi[A], hi[B])
        touch = (gap <= tol).all(1)
        A, B, gap = A[touch], B[touch], gap[touch]
        ov = gap < -tol                                                     # axes with overlap
        dim = ov.sum(1)                                                     # 2 face, 1 edge, 0 corner
        keep = dim < 3
        A, B, gap, ov, dim = A[keep], B[keep], gap[keep], ov[keep], dim[keep]
        self.bonds = np.stack([A, B], 1)
        self.kind = 2 - dim                                                 # 0 axial (face), 1 face diag, 2 body diag
        span = np.abs(self.pos[B] - self.pos[A])
        self.L0 = np.linalg.norm(self.pos[B] - self.pos[A], axis=1)
        area = np.where(ov, -gap, 1.0).prod(1)                              # face: shared area
        g = np.cbrt(np.where(ov, -gap, span).prod(1))                       # edge/corner: overlap x spans
        face = self.kind == 0
        self.bond_ks = np.where(face, area / self.L0, g)
        self.bond_area = np.where(face, area, g * g)
        if exp < 0:
            self._morph(-exp, h, A, B, face, area, g)
        self.r = float(self.radii.min())
        # x / y bonds (yaw, width rows): face bonds mostly along that axis
        main = np.argmax(span, 1)
        self.xbond = face & (main == 0)
        self.ybond = face & (main == 1)
        rows = {}
        for a, (i, j, k) in enumerate(idx):
            rows.setdefault((i, k), []).append((j, a))
        self.rows, ends = [], []
        bond_of = {(int(a), int(b)): t for t, (a, b) in enumerate(self.bonds)}
        for key, v in rows.items():
            v.sort()
            if len(v) < 2:
                continue
            chain = [bond_of.get((min(p, q), max(p, q))) for (_, p), (_, q) in zip(v[:-1], v[1:])]
            if any(c is None for c in chain):
                continue
            self.rows.append(np.array(chain)); ends.append((v[0][1], v[-1][1]))
        self.row_ends = np.array(ends)
        self.row_r = self.radii[self.row_ends].sum(1)
        self.row_rest = np.linalg.norm(self.pos[self.row_ends[:, 1]] - self.pos[self.row_ends[:, 0]], axis=1) + self.row_r
        self.width0 = float(self.row_rest.max())
        self.rest_span = float(self.width0 - self.row_r.max())

    def _loaf(self, P, q):
        """loaf shape function (<= 1 inside) at points P (N, 3), block frame"""
        L, W, H = self.dims
        p = self.plan
        rho = ((np.abs(P[:, 0]) / (L / 2)) ** p + (np.abs(P[:, 1]) / (W / 2)) ** p) ** (1 / p)
        zb = np.clip((P[:, 2] + H / 2) / H, 0.0, None)
        return rho ** q + zb ** q

    def _map(self, P, q):
        """box -> loaf: scale every point about the bottom centre by r_box / r_loaf, where r_box is
        its box 'radius' max(|u|, |v|, w) and r_loaf its loaf radius (u, v, w = x / a, y / b, height / H),
        so the box faces land on the loaf surface, the bottom stays flat and the inside follows smoothly"""
        L, W, H = self.dims
        p = self.plan
        u, v, w = P[:, 0] / (L / 2), P[:, 1] / (W / 2), (P[:, 2] + H / 2) / H
        rb = np.maximum(np.maximum(np.abs(u), np.abs(v)), w)
        rl = ((np.abs(u) ** p + np.abs(v) ** p) ** (q / p) + w ** q) ** (1 / q)
        f = np.where(rl > 1e-12, rb / np.maximum(rl, 1e-12), 1.0)
        return np.stack([u * f * L / 2, v * f * W / 2, w * f * H - H / 2], 1)

    def _morph(self, q, h, A, B, face, area, g):
        """deform the whole box grid onto the loaf (every layer kept; no ball moved on its own: moving
        only the outer balls onto the surface, the first try of 2026-12-09, made short oblique bonds
        and the block caved in at 9.5 mm of the press test). Cell sizes scale with the local scale
        s = cbrt(det J): mass ~ s^3, radius and edge/corner bond lengths ~ s, face areas ~ s^2"""
        P0 = self.pos
        eps = 1e-5
        J = np.stack([(self._map(P0 + e, q) - self._map(P0 - e, q)) / (2 * eps) for e in np.eye(3) * eps], 2)
        sc = np.cbrt(np.abs(np.linalg.det(J)))
        self.morph_scale = sc
        self.pos = self._map(P0, q)
        vol = h.prod(1) * sc ** 3
        self.mfrac = vol / vol.sum()
        self.radii = 0.5 * h.min(1) * sc
        sb = 0.5 * (sc[A] + sc[B])
        self.L0 = np.linalg.norm(self.pos[B] - self.pos[A], axis=1)
        self.bond_ks = np.where(face, area * sb ** 2 / self.L0, g * sb)
        self.bond_area = np.where(face, area * sb ** 2, (g * sb) ** 2)

    def world(self, centre, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return np.asarray(centre) + self.pos @ R.T


class BondModel:
    """Bond forces, plastic compaction and tensile breaking. Vectorised over bonds; call
    forces(P, V) once per physics step with ball positions / velocities (N x 3, world)."""

    def __init__(self, lat: BallLattice, mat: BallMaterial, ball_mass: float):
        self.lat = lat
        self.i, self.j = lat.bonds[:, 0], lat.bonds[:, 1]
        self.N = lat.N                                  # F = sum over bonds of +-f*u (bincount, not a dense N x B matrix)
        self._ij = np.concatenate([self.i, self.j])
        self.set_material(mat, ball_mass)
        self.reset()

    def set_material(self, mat: BallMaterial, ball_mass: float):
        self.mat = mat
        lat = self.lat
        w = np.array([1.0, mat.w_face, mat.w_body])[lat.kind]
        ks, A = lat.bond_ks * w, lat.bond_area * w
        self.k = mat.E * ks
        self.fy = (mat.sy0 * A, mat.sy1 * A, mat.sy2 * A)
        self.ft = mat.st * A
        self.fyt = mat.syt * A
        # ball_mass: per ball (array) or the uniform-grid ball mass (scalar = total / N)
        mb = np.asarray(ball_mass, float)
        mb = mb if mb.ndim else float(mb) * lat.N * lat.mfrac
        m_red = mb[self.i] * mb[self.j] / (mb[self.i] + mb[self.j])
        self.c = 2.0 * mat.zeta * np.sqrt(self.k * m_red)

    def reset(self):
        self.Lp = self.lat.L0.copy()                    # plastic rest length
        self.alive = np.ones(len(self.Lp), bool)
        self.n_broken = 0
        self.changed = False

    def forces(self, P, V):
        dv = P[self.j] - P[self.i]
        L = np.sqrt((dv * dv).sum(1)) + 1e-9
        u = dv / L[:, None]
        ep = np.maximum(1.0 - self.Lp / self.lat.L0, 0.0)   # plastic compaction (0 = none; a stretched bond
                                                    # does not get a lower compressive yield)
        fy = self.fy[0] + self.fy[1] * ep + self.fy[2] * ep * ep
        f = self.k * (L - self.Lp)                      # > 0 tension, < 0 compression
        yl = f < -fy
        if yl.any():                                    # compressive yield: compaction is permanent
            self.Lp[yl] = L[yl] + fy[yl] / self.k[yl]
            f[yl] = -fy[yl]
        fyt = self.fyt
        if self.mat.rt > 0:                             # hardening tensile yield, same law as compression
            es = np.maximum(self.Lp / self.lat.L0 - 1.0, 0.0)
            fyt = np.minimum(fyt, self.mat.rt * (self.fy[0] + self.fy[1] * es + self.fy[2] * es * es))
        yt = f > fyt
        if yt.any():                                    # tensile yield: stretching is permanent too
            self.Lp[yt] = L[yt] - fyt[yt] / self.k[yt]
            f[yt] = fyt[yt]
        br = self.alive & (f > self.ft)
        if br.any():                                    # tensile break
            self.alive[br] = False
            self.n_broken += int(br.sum())
            self.changed = True
        if self.lat.core > 0:                           # hard core: elastic, never yields
            f = f - self.k * np.maximum(self.lat.core * self.lat.L0 - L, 0.0)
        self.min_ratio = float((L / self.lat.L0).min())
        f = (f + self.c * ((V[self.j] - V[self.i]) * u).sum(1)) * self.alive
        fu = np.concatenate([f[:, None] * u, -f[:, None] * u])
        return np.stack([np.bincount(self._ij, fu[:, c], minlength=self.N) for c in range(3)], 1)

    # ---------------------------------------------------------------- measures
    def width_set(self):
        """largest permanent width loss over the width rows, m (rows with a broken bond are skipped)"""
        lat, worst = self.lat, 0.0
        for row in lat.rows:
            if self.alive[row].all():
                worst = max(worst, float(lat.L0[row].sum() - self.Lp[row].sum()))
        return worst

    def pieces(self):
        """number of connected pieces through intact bonds"""
        N = self.lat.N
        parent = list(range(N))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a, b in self.lat.bonds[self.alive]:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
        return len({find(a) for a in range(N)})
