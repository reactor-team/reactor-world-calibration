"""Franka Panda poses for the DROID features.

fk is the forward kinematics along the URDF chain panda_link0 -> panda_link8 (joints 1-7 revolute about +z, then the
fixed flange 0.107 m along z): the flange pose in the robot base frame, which is DROID's cartesian_position.

A pose is written as 10 numbers: its position (3, metres, base frame), the first two columns of its rotation matrix
(6) and the gripper (0 open, 1 closed, DROID's convention). The features of a step (blocks) are 17 numbers relative to
the start pose (p_0, R_0) = fk(the joints at t0): p_s - p_0 (base frame), the first two columns of R_0^T R_s, the
gripper, and the joint changes q_s - q_0 (NaN when the joints are unknown).
"""
from __future__ import annotations

import numpy as np

URDF_CHAIN = (                      # (origin xyz, origin rpy, revolute about +z)
    ((0.0, 0.0, 0.333), (0.0, 0.0, 0.0), True),
    ((0.0, 0.0, 0.0), (-1.57079632679, 0.0, 0.0), True),
    ((0.0, -0.316, 0.0), (1.57079632679, 0.0, 0.0), True),
    ((0.0825, 0.0, 0.0), (1.57079632679, 0.0, 0.0), True),
    ((-0.0825, 0.384, 0.0), (-1.57079632679, 0.0, 0.0), True),
    ((0.0, 0.0, 0.0), (1.57079632679, 0.0, 0.0), True),
    ((0.088, 0.0, 0.0), (1.57079632679, 0.0, 0.0), True),
    ((0.0, 0.0, 0.107), (0.0, 0.0, 0.0), False),
)


def _origin(xyz, rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = xyz
    return T


CHAIN = tuple((_origin(xyz, rpy), rev) for xyz, rpy, rev in URDF_CHAIN)


def fk(q) -> np.ndarray:
    """Joint angles [..., 7] -> flange poses [..., 4, 4]."""
    q = np.asarray(q, np.float64)
    shape = q.shape[:-1]
    q = q.reshape(-1, 7)
    n = len(q)
    T = np.tile(np.eye(4), (n, 1, 1))
    k = 0
    for To, rev in CHAIN:
        T = T @ To
        if rev:
            c, s = np.cos(q[:, k]), np.sin(q[:, k])
            Rz = np.tile(np.eye(4), (n, 1, 1))
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = c, -s, s, c
            T = T @ Rz
            k += 1
    return T.reshape(*shape, 4, 4)


def rot6d_to_mat(r6) -> np.ndarray:
    """[..., 6] (two columns) -> [..., 3, 3] by Gram-Schmidt."""
    r6 = np.asarray(r6, np.float64)
    shape = r6.shape[:-1]
    r6 = r6.reshape(-1, 6)
    a, b = r6[:, :3], r6[:, 3:6]
    c0 = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b - (c0 * b).sum(1, keepdims=True) * c0
    c1 = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.stack([c0, c1, np.cross(c0, c1)], axis=-1).reshape(*shape, 3, 3)


def pose10(T, grip) -> np.ndarray:
    """Poses [..., 4, 4] and gripper [...] -> [..., 10]."""
    T = np.asarray(T, np.float64)
    return np.concatenate([T[..., :3, 3], T[..., :3, 0], T[..., :3, 1], np.asarray(grip, np.float64)[..., None]], -1)


def mat(p10) -> np.ndarray:
    """[..., 10] -> poses [..., 4, 4] (the rotation's third column the cross product of the first two)."""
    p10 = np.asarray(p10, np.float64)
    T = np.zeros(p10.shape[:-1] + (4, 4))
    c0, c1 = p10[..., 3:6], p10[..., 6:9]
    T[..., :3, 0], T[..., :3, 1], T[..., :3, 2] = c0, c1, np.cross(c0, c1)
    T[..., :3, 3] = p10[..., :3]
    T[..., 3, 3] = 1.0
    return T


def blocks(T, T0, grip, q=None, q0=None) -> np.ndarray:
    """Poses [..., 4, 4] with gripper [...] (and joints [..., 7]) relative to the start pose T0 and joints q0 -> [..., 17]."""
    T = np.asarray(T, np.float64)
    dxyz = T[..., :3, 3] - T0[:3, 3]
    Rrel = np.einsum("ij,...ik->...jk", T0[:3, :3], T[..., :3, :3])
    rot6 = np.concatenate([Rrel[..., :, 0], Rrel[..., :, 1]], -1)
    dq = np.full(dxyz.shape[:-1] + (7,), np.nan) if q is None else np.asarray(q, np.float64) - q0
    return np.concatenate([dxyz, rot6, np.asarray(grip, np.float64)[..., None], dq], -1)


def joint_blocks(q8, state8) -> np.ndarray:
    """Absolute joints and gripper [..., 8] -> [..., 17] relative to the start (state8: the joints and gripper at t0)."""
    q8, s8 = np.asarray(q8, np.float64), np.asarray(state8, np.float64)
    return blocks(fk(q8[..., :7]), fk(s8[:7]), q8[..., 7], q8[..., :7], s8[:7])


def pose_blocks(p10, state8) -> np.ndarray:
    """Absolute poses [..., 10] -> [..., 17] relative to the start (joint changes NaN)."""
    p10 = np.asarray(p10, np.float64)
    return blocks(mat(p10), fk(np.asarray(state8, np.float64)[:7]), p10[..., 9])


def state17(state8) -> np.ndarray:
    """The robot state context: the joints and gripper at t0, then the start pose's position and first two columns."""
    s8 = np.asarray(state8, np.float64)
    T0 = fk(s8[:7])
    return np.concatenate([s8, T0[:3, 3], T0[:3, 0], T0[:3, 1]])
