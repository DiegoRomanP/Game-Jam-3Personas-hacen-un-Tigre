"""Builds the campus characters in Blender: skin-modifier anatomy, sculpted head, clothing regions,
accessories and a Cycles ambient-occlusion bake stored as OBJ vertex colors.

Usage: blender -b --factory-startup --python tools/blender/build_characters.py -- assets/models
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector, noise

OUT = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path("assets/models")
FACE_BUDGET = 5000
SKIN_TONE = (0.78, 0.56, 0.43)
NECKLINE = 0.115

STAND = {
    "pelvis": (0.0, 0.0, 0.97), "spine": (0.0, 0.0, 1.16), "chest": (0.0, 0.0, 1.33), "neck": (0.0, 0.0, 1.49),
    "hip": (0.095, 0.0, 0.93), "knee": (0.105, -0.01, 0.52), "ankle": (0.11, 0.02, 0.09), "toe": (0.115, -0.11, 0.035),
    "shoulder": (0.185, 0.0, 1.42), "elbow": (0.235, 0.03, 1.15), "wrist": (0.25, -0.01, 0.90), "hand": (0.252, -0.02, 0.82),
}
SEAT = {
    "pelvis": (0.0, 0.05, 0.585), "spine": (0.0, 0.03, 0.77), "chest": (0.0, -0.01, 0.94), "neck": (0.0, -0.03, 1.09),
    "hip": (0.10, 0.0, 0.565), "knee": (0.11, -0.42, 0.55), "ankle": (0.11, -0.46, 0.09), "toe": (0.115, -0.58, 0.035),
    "shoulder": (0.185, -0.02, 1.02), "elbow": (0.23, -0.18, 0.86), "wrist": (0.17, -0.40, 0.955), "hand": (0.13, -0.48, 0.96),
}
RADII = {
    "pelvis": (0.155, 0.11), "spine": (0.14, 0.1), "chest": (0.18, 0.115), "neck": (0.055, 0.055),
    "hip": (0.095, 0.095), "knee": (0.066, 0.068), "ankle": (0.046, 0.05), "toe": (0.045, 0.032),
    "shoulder": (0.064, 0.064), "elbow": (0.05, 0.05), "wrist": (0.036, 0.034), "hand": (0.045, 0.022),
}
EDGES = (
    ("pelvis", "spine"), ("spine", "chest"), ("chest", "neck"), ("pelvis", "hip"), ("hip", "knee"),
    ("knee", "ankle"), ("ankle", "toe"), ("chest", "shoulder"), ("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "hand"),
)
BONE_REGION = {
    ("ankle", "toe"): "shoes", ("wrist", "hand"): "skin", ("chest", "shoulder"): "shirt", ("shoulder", "elbow"): "shirt",
    ("spine", "chest"): "shirt", ("pelvis", "hip"): "pants", ("hip", "knee"): "pants",
}


def region(bone: tuple[str, str], t: float, z: float, pose: dict) -> str:
    if bone in BONE_REGION:
        return BONE_REGION[bone]
    if bone == ("pelvis", "spine"):
        return "pants" if z < pose["pelvis"][2] + 0.07 else "shirt"
    if bone == ("chest", "neck"):
        return "shirt" if z < pose["chest"][2] + NECKLINE else "skin"
    if bone == ("elbow", "wrist"):
        return "shirt"
    return "pants" if t < 0.9 else "shoes"


CHARACTERS = {
    "player_uni": {"pose": STAND, "hair": "short", "extras": ("backpack",)},
    "student_standing": {"pose": STAND, "hair": "short", "extras": ()},
    "student_seated": {"pose": SEAT, "hair": "short", "extras": ()},
    "student_seated_glasses": {"pose": SEAT, "hair": "short", "extras": ("glasses",)},
    "keiko_npc": {"pose": STAND, "hair": "bob", "female": True, "extras": ("megaphone",)},
    "delegate_npc": {"pose": STAND, "hair": "side", "extras": ("glasses", "tie", "badge")},
}
ROUGHNESS = {"skin": 0.45, "hair": 0.35, "shoes": 0.3, "glasses": 0.05, "glasses_frame": 0.25, "megaphone": 0.3, "badge": 0.3}


def read_palette(path: Path) -> dict[str, tuple[float, float, float]]:
    palette, current = {}, None
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts and parts[0] == "newmtl":
            current = parts[1]
        elif parts and parts[0] == "Kd" and current:
            palette[current] = tuple(float(v) for v in parts[1:4])
    return palette


def material(name: str, rgb) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = ROUGHNESS.get(name, 0.7)
    return mat


def mirrored(pose: dict) -> dict:
    nodes = {}
    for key, (x, y, z) in pose.items():
        if x == 0.0:
            nodes[key] = (x, y, z)
        else:
            nodes["l_" + key] = (x, y, z)
            nodes["r_" + key] = (-x, y, z)
    return nodes


def body(pose: dict, female: bool, mats: dict) -> bpy.types.Object:
    nodes = mirrored(pose)
    names = list(nodes)
    mesh = bpy.data.meshes.new("body")
    edges = []
    for a, b in EDGES:
        for side in ("l_", "r_"):
            ka = a if a in nodes else side + a
            kb = b if b in nodes else side + b
            if (names.index(ka), names.index(kb)) not in edges:
                edges.append((names.index(ka), names.index(kb)))
    mesh.from_pydata([nodes[n] for n in names], edges, [])
    obj = bpy.data.objects.new("body", mesh)
    bpy.context.collection.objects.link(obj)
    skin = obj.modifiers.new("skin", "SKIN")
    for i, n in enumerate(names):
        rx, ry = RADII[n.removeprefix("l_").removeprefix("r_")]
        if female and n == "chest":
            rx, ry = 0.15, 0.115
        if female and n == "pelvis":
            rx = 0.155
        obj.data.skin_vertices[0].data[i].radius = (rx, ry)
    obj.data.skin_vertices[0].data[names.index("pelvis")].use_root = True
    obj.modifiers.new("sub", "SUBSURF").levels = 2
    apply_all(obj)
    for key in ("skin", "shirt", "pants", "shoes"):
        obj.data.materials.append(mats[key])
    slots = ["skin", "shirt", "pants", "shoes"]
    bones = []
    for a, b in EDGES:
        for side in ("l_", "r_"):
            ka, kb = (a if a in nodes else side + a), (b if b in nodes else side + b)
            bones.append(((a, b), Vector(nodes[ka]), Vector(nodes[kb])))
    for poly in obj.data.polygons:
        c = poly.center
        best = None
        for key, pa, pb in bones:
            ab = pb - pa
            t = max(0.0, min(1.0, (c - pa).dot(ab) / max(ab.length_squared, 1e-9)))
            d = (pa + ab * t - c).length
            if best is None or d < best[0]:
                best = (d, key, t)
        poly.material_index = slots.index(region(best[1], best[2], c.z, pose))
    return obj


def apply_all(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.objects.active = obj
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def sphere(name, mat, loc, scale, segs=20, rings=14) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=rings, radius=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    bpy.ops.object.transform_apply(scale=True)
    return obj


def head(neck: tuple, hair: str, mats: dict) -> list[bpy.types.Object]:
    hx, hy, hz = neck[0], neck[1] - 0.005, neck[2] + 0.13
    skull = sphere("head", mats["skin"], (hx, hy, hz), (0.088, 0.1, 0.115), 28, 20)
    bm = bmesh.new()
    bm.from_mesh(skull.data)
    for v in bm.verts:
        t = max(0.0, (hz - v.co.z) / 0.115)
        v.co.x = hx + (v.co.x - hx) * (1.0 - 0.38 * t * t)
        v.co.y = hy + (v.co.y - hy) * (1.0 - 0.18 * t * t) - 0.012 * t
    bm.to_mesh(skull.data)
    bm.free()
    front = hy - 0.098
    parts = [
        skull,
        sphere("nose", mats["skin"], (hx, front + 0.008, hz - 0.012), (0.012, 0.014, 0.022), 12, 8),
        sphere("ear_l", mats["skin"], (hx + 0.088, hy, hz - 0.005), (0.012, 0.022, 0.03), 10, 8),
        sphere("ear_r", mats["skin"], (hx - 0.088, hy, hz - 0.005), (0.012, 0.022, 0.03), 10, 8),
        sphere("mouth", mats["mouth"], (hx, front + 0.012, hz - 0.055), (0.024, 0.008, 0.007), 12, 6),
    ]
    for sx in (1, -1):
        ex = hx + sx * 0.034
        parts.append(sphere("eye", mats["eye_white"], (ex, front + 0.018, hz + 0.018), (0.018, 0.011, 0.012), 12, 8))
        parts.append(sphere("pupil", mats["eye_pupil"], (ex, front + 0.008, hz + 0.018), (0.009, 0.004, 0.009), 10, 6))
        parts.append(sphere("brow", mats["hair"], (ex, front + 0.015, hz + 0.045), (0.02, 0.006, 0.004), 10, 6))
    cap = sphere("hair", mats["hair"], (hx, hy + 0.006, hz + 0.012), (0.096, 0.108, 0.122), 28, 20)
    bm = bmesh.new()
    bm.from_mesh(cap.data)
    if hair == "bob":
        doomed = [v for v in bm.verts if (v.co.y < hy - 0.045 and v.co.z < hz + 0.05 and abs(v.co.x - hx) < 0.07) or v.co.z < hz - 0.13]
    else:
        doomed = [
            v for v in bm.verts
            if (v.co.y < hy - 0.03 and v.co.z < hz + 0.055) or v.co.z < hz - 0.06 or (v.co.z < hz - 0.01 and v.co.y < hy + 0.02)
        ]
    bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    if hair == "bob":
        for v in bm.verts:
            if v.co.z < hz:
                k = 1.0 + 0.5 * (hz - v.co.z) / 0.13
                v.co.x = hx + (v.co.x - hx) * k
                v.co.y = hy + (v.co.y - hy) * min(k, 1.25)
    if hair == "side":
        for v in bm.verts:
            if v.co.z > hz + 0.06:
                v.co.x -= 0.012 * (v.co.z - hz - 0.06) / 0.06
    bm.to_mesh(cap.data)
    bm.free()
    cap.modifiers.new("thick", "SOLIDIFY").thickness = 0.012
    disp = cap.modifiers.new("strands", "DISPLACE")
    tex = bpy.data.textures.new("strands", "CLOUDS")
    tex.noise_scale = 0.02
    disp.texture = tex
    disp.strength = 0.006
    cap.modifiers.new("smooth", "SUBSURF").levels = 1
    apply_all(cap)
    parts.append(cap)
    return parts


def box(name, mat, loc, size, bevel=0.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    if bevel:
        b = obj.modifiers.new("bevel", "BEVEL")
        b.width, b.segments = bevel, 3
        apply_all(obj)
    return obj


def ring(mat, loc, major: float, minor: float, squash: float) -> bpy.types.Object:
    bpy.ops.mesh.primitive_torus_add(major_segments=40, minor_segments=10, major_radius=major, minor_radius=minor, location=loc)
    obj = bpy.context.active_object
    obj.scale = (1.0, squash, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    return obj


def trims(pose: dict, mats: dict) -> list[bpy.types.Object]:
    px, py, pz = pose["pelvis"]
    cx, cy, cz = pose["chest"]
    return [
        ring(mats["shoes"], (px, py, pz + 0.07), 0.142, 0.022, 0.74),
        ring(mats["shirt"], (cx, cy + 0.004, cz + NECKLINE), 0.058, 0.017, 0.95),
    ]


def accessories(kind: str, pose: dict, mats: dict) -> list[bpy.types.Object]:
    nx, ny, nz = pose["neck"]
    cx, cy, cz = pose["chest"]
    hz = nz + 0.13
    front = ny - 0.103
    if kind == "glasses":
        objs = []
        for sx in (1, -1):
            bpy.ops.mesh.primitive_torus_add(major_radius=0.022, minor_radius=0.003, location=(nx + sx * 0.034, front - 0.006, hz + 0.018), rotation=(math.pi / 2, 0, 0))
            ring = bpy.context.active_object
            ring.data.materials.append(mats["glasses_frame"])
            objs += [ring, sphere("lens", mats["glasses"], (nx + sx * 0.034, front - 0.006, hz + 0.018), (0.02, 0.002, 0.02), 12, 6)]
        objs.append(box("bridge", mats["glasses_frame"], (nx, front - 0.006, hz + 0.02), (0.026, 0.004, 0.004)))
        return objs
    if kind == "tie":
        return [
            box("tie", mats["tie"], (cx, cy - 0.112, cz - 0.02), (0.045, 0.012, 0.3), 0.005),
            box("knot", mats["tie"], (cx, cy - 0.11, nz - 0.04), (0.035, 0.02, 0.03), 0.008),
            box("collar", mats["collar"], (cx, cy - 0.095, nz - 0.03), (0.13, 0.03, 0.045), 0.01),
        ]
    if kind == "badge":
        return [box("badge", mats["badge"], (cx + 0.08, cy - 0.11, cz + 0.02), (0.05, 0.008, 0.065), 0.004)]
    if kind == "backpack":
        return [
            box("pack", mats["backpack"], (cx, cy + 0.19, cz - 0.08), (0.3, 0.16, 0.4), 0.04),
            box("pocket", mats["backpack"], (cx, cy + 0.28, cz - 0.15), (0.22, 0.05, 0.16), 0.02),
            box("strap_l", mats["backpack"], (cx + 0.1, cy - 0.02, cz), (0.035, 0.24, 0.02)),
            box("strap_r", mats["backpack"], (cx - 0.1, cy - 0.02, cz), (0.035, 0.24, 0.02)),
        ]
    if kind == "megaphone":
        hx, hy, hzz = pose["hand"]
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.09, radius2=0.035, depth=0.22, location=(-hx, hy - 0.16, hzz + 0.1), rotation=(math.pi / 2, 0, 0))
        cone = bpy.context.active_object
        cone.data.materials.append(mats["megaphone"])
        bpy.ops.mesh.primitive_torus_add(major_radius=0.09, minor_radius=0.008, location=(-hx, hy - 0.27, hzz + 0.1), rotation=(math.pi / 2, 0, 0))
        rim = bpy.context.active_object
        rim.data.materials.append(mats["megaphone_trim"])
        return [cone, rim]
    return []


def vertex_materials(obj: bpy.types.Object) -> dict[int, str]:
    names = [m.name for m in obj.data.materials]
    owner = {}
    for poly in obj.data.polygons:
        for vi in poly.vertices:
            owner.setdefault(vi, names[poly.material_index])
    return owner


def surface_detail(obj: bpy.types.Object) -> None:
    owner = vertex_materials(obj)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        kind, c = owner.get(v.index), v.co
        if kind in ("shirt", "pants"):
            fold = noise.noise(Vector((c.x * 9.0, c.y * 9.0, c.z * 34.0)))
            v.co += v.normal * 0.0045 * fold
        elif kind == "hair":
            v.co += v.normal * 0.004 * noise.noise(Vector((c.x * 70.0, c.y * 70.0, c.z * 8.0)))
    bm.to_mesh(obj.data)
    bm.free()


def tint(kind: str, co: Vector, ao: float) -> tuple[float, float, float]:
    shade = 0.32 + 0.68 * ao
    if kind == "skin":
        blush = max(0.0, 0.85 - ao) * 0.35 + 0.04 * noise.noise(co * 40.0)
        return shade * (1.0 + blush * 0.2), shade * (1.0 - blush * 0.35), shade * (1.0 - blush * 0.4)
    if kind in ("shirt", "pants", "backpack"):
        weave = 0.93 + 0.07 * noise.noise(co * 220.0) + 0.04 * noise.noise(co * 18.0)
        return (shade * weave,) * 3
    if kind == "hair":
        strand = 0.85 + 0.15 * noise.noise(Vector((co.x * 90.0, co.y * 90.0, co.z * 10.0)))
        return (shade * strand,) * 3
    return (shade,) * 3


def bake_ao(obj: bpy.types.Object) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 96
    scene.world = scene.world or bpy.data.worlds.new("w")
    scene.world.light_settings.distance = 0.22
    attr = obj.data.color_attributes.new("AO", "FLOAT_COLOR", "POINT")
    obj.data.color_attributes.active_color = attr
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="AO", target="VERTEX_COLORS")
    owner = vertex_materials(obj)
    for i, d in enumerate(attr.data):
        d.color = (*tint(owner.get(i, ""), obj.data.vertices[i].co, d.color[0]), 1.0)


def build(name: str, spec: dict) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    palette = read_palette(OUT / f"{name}.mtl")
    palette["skin"] = SKIN_TONE
    mats = {k: material(k, rgb) for k, rgb in palette.items()}
    pose = spec["pose"]
    parts = [body(pose, spec.get("female", False), mats), *trims(pose, mats), *head(pose["neck"], spec["hair"], mats)]
    for extra in spec["extras"]:
        parts += accessories(extra, pose, mats)
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.active_object
    surface_detail(obj)
    faces = len(obj.data.polygons)
    if faces > FACE_BUDGET:
        dec = obj.modifiers.new("dec", "DECIMATE")
        dec.ratio = FACE_BUDGET / faces
        apply_all(obj)
    bpy.ops.object.shade_smooth()
    bake_ao(obj)
    bpy.ops.wm.obj_export(
        filepath=str(OUT / f"{name}.obj"), export_selected_objects=True, export_uv=False, export_normals=True,
        export_colors=True, export_materials=True, export_triangulated_mesh=True, forward_axis="NEGATIVE_Z", up_axis="Y",
    )
    print(f"BUILT {name} faces={len(obj.data.polygons)}")


for character, character_spec in CHARACTERS.items():
    build(character, character_spec)
