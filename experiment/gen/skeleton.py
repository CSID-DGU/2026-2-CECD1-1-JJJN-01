"""Mixamo skeleton in numpy: load the Blender dump and do forward kinematics (Blender pose-bone semantics).

  pose_bone.matrix[b] = pose_bone.matrix[parent] @ inv(rest[parent]) @ rest[b] @ basis[b]     (root: rest[b] @ basis[b])
  basis = T(loc) @ R(quat) @ S(scale)
  world head = arm_world @ pose_bone.matrix[b] @ (0,0,0,1)

Valid for bones with inherit_rotation=True and inherit_scale='FULL' (checked on load; true for Air Squat.fbx).
Quaternions are (w, x, y, z), like Blender.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC_NPZ = HERE.parent / "data" / "source" / "air_squat_src.npz"
P = "mixamorig:"
# the 25 joints exp1 exports (joints/<name>_joints.npz)
JOINTS = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "HeadTop_End",
          "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
          "RightShoulder", "RightArm", "RightForeArm", "RightHand",
          "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "LeftToe_End",
          "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "RightToe_End"]


def quat_to_mat(q):
    """[..., 4] (w,x,y,z) -> [..., 3, 3]"""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


@dataclass
class Skeleton:
    names: list
    parent: np.ndarray          # [B]
    rest: np.ndarray            # [B,4,4] bone.matrix_local (armature space)
    arm_world: np.ndarray       # [4,4]
    order: list                 # bones sorted parents-first

    @classmethod
    def load(cls, path=SRC_NPZ):
        z = np.load(path)
        assert z["inherit_rotation"].all() and set(map(str, z["inherit_scale"])) == {"FULL"}
        parent = z["parent"]
        order, seen = [], set()
        while len(order) < len(parent):
            for b, p in enumerate(parent):
                if b not in seen and (p < 0 or p in seen):
                    order.append(b); seen.add(b)
        return cls([str(n) for n in z["bone_names"]], parent, z["rest_local"], z["arm_world"], order)

    def index(self, name):
        return self.names.index(name if name.startswith(P) else P + name)

    def fk(self, quat, loc, scale=None):
        """quat [N,B,4], loc [N,B,3], scale [N,B,3] or None -> pose matrices [N,B,4,4] (armature space)."""
        quat = np.asarray(quat, float); loc = np.asarray(loc, float)
        N, B = quat.shape[:2]
        basis = np.zeros((N, B, 4, 4)); basis[..., 3, 3] = 1
        R = quat_to_mat(quat)
        if scale is not None:
            R = R * np.asarray(scale, float)[..., None, :]
        basis[..., :3, :3] = R
        basis[..., :3, 3] = loc
        inv_rest = np.linalg.inv(self.rest)
        M = np.zeros_like(basis)
        for b in self.order:
            p = self.parent[b]
            if p < 0:
                M[:, b] = self.rest[b] @ basis[:, b]
            else:
                M[:, b] = M[:, p] @ (inv_rest[p] @ self.rest[b]) @ basis[:, b]
        return M

    def heads_world(self, M):
        """pose matrices [N,B,4,4] -> world head positions [N,B,3] (metres, Z up)."""
        h = np.einsum("ij,nbj->nbi", self.arm_world, M[..., :, 3])
        return h[..., :3]

    def joints(self, M, names=JOINTS):
        """world head positions of the named joints [N,J,3] (metres)."""
        idx = [self.index(n) for n in names]
        return self.heads_world(M)[:, idx]
