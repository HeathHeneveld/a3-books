#!/usr/bin/env python3
"""
Generate a printable STL for a square + hex drive toy wrench.

The wrench is an L shape that lies flat on the print bed (no supports needed):
  * a long arm and a short arm, both with a chunky square cross-section handle
  * a HEX drive tip on the end of the long arm
  * a SQUARE drive tip on the end of the short arm

Everything is built from simple convex solids (boxes and a hex prism) whose
outward-facing triangles are all emitted into one STL. Each solid is closed
and manifold, and slicers (Cura / PrusaSlicer / Bambu) union overlapping
closed volumes cleanly, so the result prints as one solid part.

Run:  python3 square_hex_drive_wrench.py
Out:  square_hex_drive_wrench.stl
"""

import math

# ---------------------------------------------------------------------------
# Parameters (millimetres). Tweak these and re-run to resize the wrench.
# ---------------------------------------------------------------------------
HANDLE = 12.0        # square handle cross-section (side length), sits on bed 0..HANDLE in Z
LONG_ARM = 85.0      # length of the long arm (measured from the inside corner)
SHORT_ARM = 45.0     # length of the short arm
HEX_AF = 10.0        # hex drive tip: across-flats size
HEX_LEN = 14.0       # hex drive tip: how far it sticks out
SQ_SIZE = 8.0        # square drive tip: side length
SQ_LEN = 14.0        # square drive tip: how far it sticks out

# ---------------------------------------------------------------------------
# STL helpers
# ---------------------------------------------------------------------------
_triangles = []  # list of (v0, v1, v2) with outward winding


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def add_tri(a, b, c, inside):
    """Add a triangle, flipping winding so its normal points away from `inside`."""
    n = _cross(_sub(b, a), _sub(c, a))
    centroid = ((a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0)
    if _dot(n, _sub(centroid, inside)) < 0:
        b, c = c, b
    _triangles.append((a, b, c))


def add_quad(a, b, c, d, inside):
    add_tri(a, b, c, inside)
    add_tri(a, c, d, inside)


def box(x0, x1, y0, y1, z0, z1):
    """Axis-aligned box as 12 outward triangles."""
    cx = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    p = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
             (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]
    for a, b, c, d in faces:
        add_quad(p[a], p[b], p[c], p[d], cx)


def hex_prism_x(x0, x1, cy, cz, across_flats):
    """Hexagonal prism extruded along +X, centred on (cy, cz) in the YZ plane."""
    r = across_flats / math.sqrt(3.0)          # circumradius from across-flats
    # vertices with a flat facing down (pointy sides), 6 corners in the YZ plane
    verts = []
    for k in range(6):
        ang = math.radians(60 * k + 30)
        verts.append((cy + r * math.cos(ang), cz + r * math.sin(ang)))
    cx = ((x0 + x1) / 2, cy, cz)
    # side walls
    for i in range(6):
        y0, z0 = verts[i]
        y1, z1 = verts[(i + 1) % 6]
        add_quad((x0, y0, z0), (x1, y0, z0), (x1, y1, z1), (x0, y1, z1), cx)
    # end caps (triangle fan)
    for cap_x in (x0, x1):
        for i in range(1, 5):
            a = (cap_x, verts[0][0], verts[0][1])
            b = (cap_x, verts[i][0], verts[i][1])
            c = (cap_x, verts[i + 1][0], verts[i + 1][1])
            add_tri(a, b, c, cx)


# ---------------------------------------------------------------------------
# Build the wrench (inside corner of the L is at the origin, on the bed Z=0)
# ---------------------------------------------------------------------------
h = HANDLE
half = h / 2.0

# Long arm: runs along +X.  Y centred on 0, Z 0..h.
box(0.0, LONG_ARM, -half, half, 0.0, h)

# Short arm: runs along +Y.  X centred on 0, Z 0..h.
box(-half, half, 0.0, SHORT_ARM, 0.0, h)

# Hex drive tip on the end of the long arm (sticks out in +X, centred on the handle)
hex_prism_x(LONG_ARM, LONG_ARM + HEX_LEN, 0.0, half, HEX_AF)

# Square drive tip on the end of the short arm (sticks out in +Y, centred on the handle)
box(-SQ_SIZE / 2, SQ_SIZE / 2, SHORT_ARM, SHORT_ARM + SQ_LEN, half - SQ_SIZE / 2, half + SQ_SIZE / 2)


# ---------------------------------------------------------------------------
# Write ASCII STL
# ---------------------------------------------------------------------------
def write_stl(path, name="square_hex_drive_wrench"):
    lines = [f"solid {name}"]
    for a, b, c in _triangles:
        n = _cross(_sub(b, a), _sub(c, a))
        m = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
        n = (n[0] / m, n[1] / m, n[2] / m)
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        lines.append("    outer loop")
        for v in (a, b, c):
            lines.append(f"      vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "square_hex_drive_wrench.stl")
    write_stl(out)
    print(f"Wrote {out}  ({len(_triangles)} triangles)")
