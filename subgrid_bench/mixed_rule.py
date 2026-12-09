"""Which cells are standard in a mixed mesh (#508; bench rule of 2026-12-09, for steep_valley.py mixed).

A subgrid cell has one level, so where the ground falls across a cell by a good part of the water's depth the levels
step from cell to cell (steep_edgetrace.py). A standard cell does not have the step, but it knows only a plane. So a cell
is standard when its ground is a plane and steep for its size, both measured against a design depth h_d set before the run:

    fall group    F = (fall of the cell's fitted plane across the cell) / h_d      >= fall_min
    plane group   R = (largest departure of the cell's ground from that plane) / h_d  <= rough_max

R small also means the cell is wet from wall to wall at the design depth (wet width / cell width 1): a stream narrower than
its cell is a departure from the plane and keeps the cell subgrid.
"""
import numpy as np


def groups(nodes, tris, bed, design_depth, m=400):
    """F and R of every cell, and the fitted plane (level at the centroid, gradient)."""
    from ditch_plane import halton
    from mixed_cells import fit_planes
    plane_c, plane = fit_planes(nodes, tris, bed, m=m)
    V = nodes[tris]
    cen = V.mean(axis=1)
    rise = np.einsum("kvj,kj->kv", V - cen[:, None, :], plane)
    u, v = halton(m, 2), halton(m, 3)
    flip = u + v > 1.0
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    A, B, C = V[:, 0], V[:, 1], V[:, 2]
    x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
    y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
    res = bed(x, y) - (plane_c[:, None] + plane[:, 0:1] * (x - cen[:, 0:1]) + plane[:, 1:2] * (y - cen[:, 1:2]))
    return (rise.max(axis=1) - rise.min(axis=1)) / design_depth, np.abs(res).max(axis=1) / design_depth, plane_c, plane


def switch(nodes, tris, bed, design_depth, fall_min, rough_max):
    F, R, plane_c, plane = groups(nodes, tris, bed, design_depth)
    return (F >= fall_min) & (R <= rough_max), F, R, plane_c, plane
