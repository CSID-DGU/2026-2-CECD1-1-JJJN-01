"""Dump Air Squat.fbx (Mixamo Remy) to numpy, once. No rendering.

Usage:
  blender -b --factory-startup -P extract/dump_fbx.py -- <fbx> <out.npz> [--keep-scale]
  (--keep-scale: skip the height normalisation; for Bench Press.fbx and Deadlift.fbx)

Same import + height normalisation as squat_anime/exp1/build_exp1.py (character 1.75 m tall, feet on z=0),
so world coordinates here match exp1/joints/*.npz.

Writes (B bones in pose-bone order, F action frames, world = metres, Z up):
  bone_names [B], parent [B] (-1 = root), rest_local [B,4,4] (bone.matrix_local, armature space),
  inherit_rotation [B], inherit_scale [B] (as str), arm_world [4,4] (armature matrix_world after normalisation),
  frames [F] (Blender frame numbers), src_fps,
  rot_quat [F,B,4] (w,x,y,z local pose rotation), loc [F,B,3], scale [F,B,3]   <- what gen/ edits
  head_world [F,B,3], tail_world [F,B,3], pose_matrix [F,B,4,4] (pose_bone.matrix, armature space)  <- FK check
"""
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
FBX, OUT = argv[0], argv[1]
KEEP_SCALE = "--keep-scale" in argv[2:]     # Bench Press / Deadlift: already 1.75 m. Frame 1 of the bench press
                                            # is lying down, so its mesh height is not the body height
TARGET_HEIGHT = 1.75

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=FBX)
scn = bpy.context.scene
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
act = arm.animation_data.action
pbones = list(arm.pose.bones)
names = [pb.name for pb in pbones]
modes = {pb.rotation_mode for pb in pbones}
assert modes == {'QUATERNION'}, modes

# ---- height normalisation (identical to build_exp1.py)
scn.frame_set(1)
dg = bpy.context.evaluated_depsgraph_get()
zs = []
for o in bpy.data.objects:
    if o.type == 'MESH':
        e = o.evaluated_get(dg)
        zs += [(e.matrix_world @ v.co).z for v in e.data.vertices]
zmin, zmax = min(zs), max(zs)
k = 1.0 if KEEP_SCALE else TARGET_HEIGHT / (zmax - zmin)
if not KEEP_SCALE:
    arm.scale = arm.scale * k
    arm.location.z = -zmin * k
    bpy.context.view_layer.update()

bones = arm.data.bones
parent = np.array([names.index(bones[n].parent.name) if bones[n].parent else -1 for n in names])
rest_local = np.array([np.array(bones[n].matrix_local) for n in names])
inherit_rotation = np.array([bones[n].use_inherit_rotation for n in names])
inherit_scale = np.array([bones[n].inherit_scale for n in names])

f0, f1 = (int(round(x)) for x in act.frame_range)
frames = np.arange(f0, f1 + 1)
F, B = len(frames), len(names)
rot = np.zeros((F, B, 4)); loc = np.zeros((F, B, 3)); scl = np.zeros((F, B, 3))
head = np.zeros((F, B, 3)); tail = np.zeros((F, B, 3)); pmat = np.zeros((F, B, 4, 4))
mw = arm.matrix_world.copy()
for i, f in enumerate(frames):
    scn.frame_set(int(f))
    for b, pb in enumerate(pbones):
        rot[i, b] = pb.rotation_quaternion[:]
        loc[i, b] = pb.location[:]
        scl[i, b] = pb.scale[:]
        head[i, b] = (mw @ pb.head)[:]
        tail[i, b] = (mw @ pb.tail)[:]
        pmat[i, b] = np.array(pb.matrix)

np.savez_compressed(
    OUT, bone_names=np.array(names), parent=parent, rest_local=rest_local,
    inherit_rotation=inherit_rotation, inherit_scale=inherit_scale, arm_world=np.array(mw),
    frames=frames, src_fps=float(scn.render.fps) / scn.render.fps_base,
    rot_quat=rot, loc=loc, scale=scl, head_world=head, tail_world=tail, pose_matrix=pmat,
    action_name=act.name, height_scale=k, mesh_zmin=zmin, mesh_zmax=zmax)
print(f"DUMPED {OUT}: action {act.name!r} frames {f0}-{f1} ({F}), bones {B}, "
      f"fps {scn.render.fps / scn.render.fps_base}, scale k {k:.5f}, inherit_scale {set(inherit_scale)}")
