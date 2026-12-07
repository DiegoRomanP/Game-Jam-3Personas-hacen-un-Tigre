import json
import math
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from operacion_tigre.engine.pbr import RGBM_RANGE, encode_rgbm

OUT = ROOT / "assets" / "scenes"
TEX = ROOT / "assets" / "textures"
TMP = Path(tempfile.mkdtemp(prefix="classroom_bake_"))
MAX_BYTES = 1024 * 1024
SUN_DIR = (-0.66, -0.62, -0.30)
SUN_COLOR = (1.0, 0.82, 0.62)
SUN_STRENGTH = 4.5
LAMP_COLOR = (0.93, 0.97, 1.0)
PROBE_POS = (0.0, 1.6, 0.3)
LAMP_POWER = 420.0
ACCENTS = [
    ((0.0, 5.2, -3.2), (0.0, -1.0, -0.35), 260.0, (1.0, 0.80, 0.56), 34.0),
    ((-3.0, 4.9, -8.6), (0.0, -0.7, -1.0), 140.0, (1.0, 0.90, 0.76), 70.0),
    ((2.2, 4.9, -8.6), (0.0, -0.7, -1.0), 140.0, (1.0, 0.90, 0.76), 70.0),
]
LAMP_Y = 5.2
LAMP_RADIUS = 9.0
SKY_STRENGTH = 3.0
LIGHTMAP_RES = int(sys.argv[sys.argv.index("--res") + 1]) if "--res" in sys.argv else 512
BAKE_SAMPLES = int(sys.argv[sys.argv.index("--samples") + 1]) if "--samples" in sys.argv else 512
PROBE_SAMPLES = BAKE_SAMPLES
PROBE_SIZE = (512, 256)
ATLASES = int(sys.argv[sys.argv.index("--atlases") + 1]) if "--atlases" in sys.argv else 6
ISLAND_MARGIN = 0.004
BAKE_MARGIN = 8
FIXTURES = [(x, z) for x in (-4.4, 4.4) for z in (-5.0, 0.0, 5.0)]
DESK_ROWS = [(bx, rz) for bx in (-4.15, 4.15) for rz in (-1.8, 1.2, 4.2)]
WINDOWS_Z = (-4.0, 1.0, 6.0)

MATERIALS = {
    "Floor": dict(pbr="floor_tiles_06", tile=1.2),
    "Wall": dict(pbr="beige_wall_001", tile=1.5),
    "Ceiling": dict(pbr="white_plaster_02", tile=2.0),
    "CrownMolding": dict(pbr="white_plaster_02", tile=1.0),
    "Beam": dict(color=(0.54, 0.11, 0.18), rough=0.6),
    "FixtureHousing": dict(color=(0.92, 0.92, 0.94), rough=0.4, metal=0.6),
    "Fluorescent": dict(color=(1.0, 0.97, 0.93), rough=0.3, emit=12.0),
    "LaptopScreen": dict(color=(0.48, 0.86, 1.0), rough=0.15, emit=2.5),
    "Column": dict(pbr="white_plaster_02", tile=1.0, tint=(0.95, 0.93, 0.89)),
    "Wood": dict(pbr="wood_table_001", tile=1.0),
    "DarkWood": dict(pbr="wood_table_001", tile=1.0, tint=(0.62, 0.52, 0.46)),
    "ChairBlue": dict(pbr="blue_metal_plate", tile=0.6),
    "Locker": dict(pbr="blue_metal_plate", tile=1.0, tint=(0.75, 0.82, 0.95)),
    "Steel": dict(color=(0.22, 0.25, 0.30), rough=0.35, metal=0.9),
    "Aluminium": dict(color=(0.72, 0.74, 0.77), rough=0.3, metal=1.0),
    "Maroon": dict(color=(0.54, 0.11, 0.18), rough=0.55),
    "Runner": dict(color=(0.64, 0.15, 0.22), rough=0.95),
    "Trim": dict(color=(0.78, 0.66, 0.46), rough=0.5),
    "Board": dict(color=(0.11, 0.29, 0.20), rough=0.85),
    "ScreenWhite": dict(color=(0.94, 0.95, 0.97), rough=0.7),
    "Glass": dict(color=(0.75, 0.88, 0.95), rough=0.05, alpha=0.18),
    "Paper": dict(color=(0.96, 0.96, 0.92), rough=0.8),
    "Plastic": dict(color=(0.18, 0.20, 0.25), rough=0.45),
    "PlasticLight": dict(color=(0.92, 0.92, 0.95), rough=0.4),
    "Rubber": dict(color=(0.05, 0.05, 0.06), rough=0.7),
    "Cork": dict(color=(0.95, 0.91, 0.82), rough=0.9),
    "PosterOrange": dict(color=(0.98, 0.46, 0.12), rough=0.6),
    "PosterCyan": dict(color=(0.20, 0.78, 0.95), rough=0.6),
    "DiagramBlue": dict(color=(0.22, 0.62, 0.92), rough=0.7),
    "DiagramOrange": dict(color=(0.94, 0.44, 0.20), rough=0.7),
}


def to_blender(p):
    return Vector((p[0], -p[2], p[1]))


def box(parts, mat, size, pos, bevel=0.0, segments=1):
    parts.append(("box", mat, size, pos, bevel, segments))


def cyl(parts, mat, radius, length, pos, axis="y", segments=12):
    parts.append(("cyl", mat, (radius, length, axis), pos, 0.0, segments))


def shell_parts():
    p = []
    box(p, "Floor", (19.5, 0.1, 21.7), (0.0, -0.05, 0.3))
    box(p, "Ceiling", (19.5, 0.25, 21.7), (0.0, 5.45, 0.3))
    for z in (-10.8, 11.4):
        box(p, "Wall", (20.5, 5.45, 0.5), (0.0, 2.725, z))
    for sx in (-10.0, 10.0):
        box(p, "Wall", (0.5, 1.85, 22.7), (sx, 0.925, 0.3))
        box(p, "Wall", (0.5, 1.6, 22.7), (sx, 4.65, 0.3))
        for z0, z1 in ((-11.05, -5.7), (-2.3, -0.7), (2.7, 4.3), (7.7, 11.65)):
            box(p, "Wall", (0.5, 2.0, z1 - z0), (sx, 2.85, (z0 + z1) / 2))
    for z in (-7.5, -2.5, 2.5, 7.5):
        box(p, "Beam", (19.5, 0.30, 0.34), (0.0, 5.18, z), 0.012)
    for z in (-10.49, 11.09):
        box(p, "CrownMolding", (19.5, 0.14, 0.12), (0.0, 5.255, z), 0.02)
    for x in (-9.69, 9.69):
        box(p, "CrownMolding", (0.12, 0.14, 21.7), (x, 5.255, 0.3), 0.02)
    for x, z in FIXTURES:
        box(p, "FixtureHousing", (2.3, 0.08, 0.65), (x, 5.285, z), 0.015)
        box(p, "Fluorescent", (2.1, 0.02, 0.5), (x, 5.235, z))
    for bx, rz in DESK_ROWS:
        for dx in (-0.75, 0.75):
            box(p, "LaptopScreen", (0.40, 0.24, 0.004), (bx + dx - 0.16, 1.08, rz - 0.095))
    return p


def window(p, sx, c):
    x = sx * 9.86
    box(p, "Aluminium", (0.10, 0.08, 3.4), (x, 3.81, c))
    box(p, "Aluminium", (0.10, 0.08, 3.4), (x, 1.89, c))
    for dz in (-1.66, 1.66):
        box(p, "Aluminium", (0.10, 1.84, 0.08), (x, 2.85, c + dz))
    box(p, "Aluminium", (0.07, 1.84, 0.06), (x, 2.85, c))
    box(p, "Aluminium", (0.07, 0.06, 3.24), (x, 2.85, c))
    box(p, "Glass", (0.02, 1.84, 3.24), (x, 2.85, c))
    box(p, "Trim", (0.24, 0.05, 3.6), (sx * 9.66, 1.825, c), 0.012)


def desk_row(p, bx, rz):
    box(p, "Wood", (3.15, 0.05, 0.84), (bx, 0.905, rz), 0.012, 2)
    box(p, "DarkWood", (3.0, 0.44, 0.03), (bx, 0.62, rz - 0.36))
    box(p, "Plastic", (2.8, 0.04, 0.05), (bx, 0.02, rz - 0.38))
    for lx in (-1.45, 1.45):
        for dz in (-0.32, 0.32):
            cyl(p, "Steel", 0.025, 0.86, (bx + lx, 0.43, rz + dz), segments=6)
        box(p, "Steel", (0.05, 0.05, 0.74), (bx + lx, 0.03, rz))
        box(p, "Steel", (0.05, 0.05, 0.74), (bx + lx, 0.85, rz))
    for dx in (-0.75, 0.75):
        sx, cz = bx + dx, rz + 0.68
        box(p, "ChairBlue", (0.46, 0.04, 0.44), (sx, 0.46, cz), 0.015, 2)
        box(p, "ChairBlue", (0.46, 0.30, 0.03), (sx, 0.75, cz + 0.22), 0.012, 2)
        for ex in (-0.2, 0.2):
            cyl(p, "Steel", 0.015, 0.44, (sx + ex, 0.22, cz - 0.19), segments=6)
            cyl(p, "Steel", 0.015, 0.90, (sx + ex, 0.45, cz + 0.19), segments=6)
        lx = sx - 0.16
        box(p, "Plastic", (0.46, 0.025, 0.32), (lx, 0.9425, rz + 0.06))
        box(p, "Plastic", (0.46, 0.30, 0.015), (lx, 1.08, rz - 0.105))
        box(p, "Paper", (0.30, 0.006, 0.38), (sx + 0.34, 0.933, rz + 0.04))
        cyl(p, "Rubber", 0.006, 0.9, (lx + 0.21, 0.47, rz - 0.40), segments=6)


def static_parts():
    p = []
    box(p, "Runner", (2.2, 0.02, 16.5), (0.0, 0.01, -0.5))
    box(p, "Trim", (2.45, 0.015, 16.7), (0.0, 0.0075, -0.5))
    for x0, x1 in ((-9.75, -8.45), (-6.95, 9.75)):
        box(p, "Maroon", (x1 - x0, 0.90, 0.14), ((x0 + x1) / 2, 0.45, -10.50), 0.01)
        box(p, "Trim", (x1 - x0, 0.05, 0.18), ((x0 + x1) / 2, 0.925, -10.48))
    for x in (-9.70, 9.70):
        box(p, "Maroon", (0.14, 0.90, 21.7), (x, 0.45, 0.3), 0.01)
        box(p, "Trim", (0.18, 0.05, 21.7), (x * 0.998, 0.925, 0.3))
    box(p, "DarkWood", (19.5, 0.14, 0.04), (0.0, 0.07, 11.13), 0.006)
    for z in (-6.5, -1.5, 3.5, 8.5):
        for x in (-9.55, 9.55):
            box(p, "Column", (0.42, 5.2, 0.42), (x, 2.6, z), 0.02)
    for z in WINDOWS_Z:
        for sx in (-1.0, 1.0):
            window(p, sx, z)
    for lx in (-6.0, -3.5, 3.5, 6.0):
        box(p, "Locker", (1.8, 2.2, 0.55), (lx, 1.1, 10.9), 0.012)
        box(p, "Trim", (1.84, 0.06, 0.58), (lx, 2.23, 10.9), 0.01)
        box(p, "Plastic", (0.015, 2.1, 0.01), (lx, 1.1, 10.62))
        for hx in (-0.12, 0.12):
            box(p, "Aluminium", (0.03, 0.18, 0.03), (lx + hx, 1.2, 10.61))
    box(p, "DarkWood", (12.4, 0.24, 2.6), (0.0, 0.12, -9.4), 0.015, 2)
    box(p, "Trim", (12.44, 0.03, 0.06), (0.0, 0.235, -8.11), 0.008)
    box(p, "Trim", (9.4, 2.35, 0.16), (-0.4, 2.60, -10.48), 0.012, 2)
    box(p, "Board", (9.0, 2.05, 0.18), (-0.4, 2.60, -10.45))
    box(p, "Trim", (9.2, 0.05, 0.28), (-0.4, 1.48, -10.38), 0.01)
    box(p, "ScreenWhite", (2.8, 2.0, 0.02), (6.0, 2.70, -10.44))
    box(p, "Steel", (2.96, 0.16, 0.20), (6.0, 3.74, -10.40), 0.02, 2)
    box(p, "Steel", (2.84, 0.04, 0.04), (6.0, 1.69, -10.44))
    box(p, "DiagramBlue", (0.95, 0.70, 0.01), (5.5, 2.85, -10.425))
    box(p, "DiagramOrange", (0.95, 0.70, 0.01), (6.5, 2.55, -10.425))
    cyl(p, "Steel", 0.03, 0.85, (6.0, 4.95, -6.2))
    box(p, "PlasticLight", (0.70, 0.24, 0.55), (6.0, 4.48, -6.2), 0.03, 2)
    cyl(p, "Plastic", 0.07, 0.08, (6.0, 4.48, -6.5), axis="z", segments=16)
    cyl(p, "Rubber", 0.008, 0.5, (6.2, 5.07, -6.2), segments=6)
    cyl(p, "Steel", 0.34, 0.06, (-0.4, 4.35, -10.52), axis="z", segments=32)
    cyl(p, "ScreenWhite", 0.30, 0.02, (-0.4, 4.35, -10.48), axis="z", segments=32)
    box(p, "Plastic", (0.03, 0.22, 0.01), (-0.4, 4.43, -10.465))
    box(p, "Maroon", (0.16, 0.03, 0.01), (-0.33, 4.35, -10.463))
    for dx in (-0.65, 0.65):
        box(p, "DarkWood", (0.1, 2.5, 0.12), (-7.7 + dx, 1.25, -10.5), 0.01)
    box(p, "DarkWood", (1.4, 0.1, 0.12), (-7.7, 2.55, -10.5), 0.01)
    box(p, "Wood", (1.2, 2.45, 0.05), (-7.7, 1.225, -10.52), 0.008)
    box(p, "Glass", (0.3, 0.6, 0.01), (-7.7, 1.85, -10.49))
    box(p, "Aluminium", (0.14, 0.025, 0.025), (-7.25, 1.05, -10.47), 0.006)
    box(p, "Wood", (2.4, 0.06, 1.10), (3.8, 1.11, -9.0), 0.012, 2)
    box(p, "DarkWood", (2.2, 0.84, 0.95), (3.8, 0.66, -9.0), 0.01)
    box(p, "Plastic", (0.54, 0.03, 0.38), (3.4, 1.155, -9.0), 0.008)
    box(p, "Plastic", (0.54, 0.34, 0.02), (3.4, 1.31, -9.18), 0.006)
    box(p, "Paper", (0.44, 0.01, 0.34), (4.3, 1.145, -9.0))
    box(p, "Maroon", (2.0, 0.30, 2.0), (0.0, 0.15, -4.2), 0.02)
    box(p, "Column", (1.6, 0.34, 1.6), (0.0, 0.47, -4.2), 0.02)
    box(p, "Trim", (1.3, 0.22, 1.3), (0.0, 0.75, -4.2), 0.02)
    for bx, rz in DESK_ROWS:
        desk_row(p, bx, rz)
    box(p, "DarkWood", (0.24, 2.1, 2.3), (-9.45, 2.0, 2.0), 0.012)
    box(p, "Cork", (0.28, 1.55, 1.95), (-9.42, 2.05, 2.0))
    box(p, "PosterOrange", (0.31, 0.55, 0.55), (-9.40, 2.22, 1.55))
    box(p, "PosterCyan", (0.31, 0.55, 0.55), (-9.40, 1.92, 2.35))
    box(p, "Maroon", (0.85, 1.05, 0.95), (-8.55, 0.525, 2.0), 0.015, 2)
    box(p, "Trim", (0.95, 0.06, 1.05), (-8.55, 1.08, 2.0), 0.012)
    box(p, "DarkWood", (1.35, 0.06, 2.4), (8.65, 0.95, -1.4), 0.012, 2)
    for z in (-2.5, -0.3):
        box(p, "Steel", (1.25, 0.92, 0.06), (8.65, 0.46, z), 0.008)
    box(p, "Steel", (0.18, 0.92, 1.40), (9.00, 1.52, -1.4), 0.015)
    box(p, "Plastic", (0.28, 0.03, 0.72), (8.38, 0.995, -1.4), 0.006)
    box(p, "Plastic", (0.60, 0.68, 0.42), (8.70, 1.32, -2.25), 0.015)
    cyl(p, "Rubber", 0.008, 0.95, (9.05, 0.475, -1.9), segments=6)
    return p


def add_part(bm, kind, size, pos, bevel, segments, mat_index):
    loc = to_blender(pos)
    if kind == "box":
        m = Matrix.Translation(loc) @ Matrix.Diagonal((size[0], size[2], size[1], 1.0))
        verts = bmesh.ops.create_cube(bm, size=1.0, matrix=m)["verts"]
    else:
        radius, length, axis = size
        rot = Euler((math.pi / 2, 0.0, 0.0)).to_matrix().to_4x4() if axis == "z" else Matrix.Identity(4)
        verts = bmesh.ops.create_cone(
            bm, cap_ends=True, segments=segments, radius1=radius, radius2=radius, depth=length,
            matrix=Matrix.Translation(loc) @ rot,
        )["verts"]
    round_layer = bm.faces.layers.int["round"]
    for f in {f for v in verts for f in v.link_faces}:
        f.material_index = mat_index
        f[round_layer] = int(kind == "cyl")
    if bevel > 0.0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=verts + edges, offset=bevel, segments=segments, profile=0.5, affect="EDGES", clamp_overlap=True, material=mat_index)


def hidden(face):
    c = face.calc_center_median()
    outside = abs(c.x) > 10.2 or c.y > 11.0 or c.y < -11.6 or c.z > 5.4
    return outside or (face.normal.z < -0.99 and c.z < 0.005)


FLAT_U = Vector((0.37, -1.0, 0.0)).normalized()
FLAT_V = Vector((1.0, 0.37, 0.21)).cross(FLAT_U).normalized()


def project_uv0(bm, names):
    uv = bm.loops.layers.uv["UVMap"]
    for f in bm.faces:
        spec = MATERIALS[names[f.material_index]]
        axis = max(range(3), key=lambda i: abs(f.normal[i]))
        a, b = [(0, 1), (1, 2), (0, 2)][[2, 0, 1].index(axis)]
        for loop in f.loops:
            co = loop.vert.co
            if "pbr" in spec:
                loop[uv].uv = (co[a] / spec["tile"], co[b] / spec["tile"])
            else:
                loop[uv].uv = (co.dot(FLAT_U), co.dot(FLAT_V))


def build_object(name, parts):
    names = list(dict.fromkeys(p[1] for p in parts))
    bm = bmesh.new()
    round_layer = bm.faces.layers.int.new("round")
    for kind, mat, size, pos, bevel, segments in parts:
        add_part(bm, kind, size, pos, bevel, segments, names.index(mat))
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if hidden(f)], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY")
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        limit = 65.0 if all(f[round_layer] for f in e.link_faces) else 35.0
        e.smooth = e.is_manifold and e.calc_face_angle(0.0) < math.radians(limit)
    bm.faces.layers.int.remove(round_layer)
    bm.loops.layers.uv.new("UVMap")
    bm.loops.layers.uv.new("Lightmap")
    project_uv0(bm, names)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.uv_layers.active_index = 0
    mesh.uv_layers[0].active_render = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for n in names:
        mesh.materials.append(bpy.data.materials[n])
    return obj


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def texture_mean(set_name, kind):
    img = bpy.data.images.load(str(TEX / f"{set_name}_{kind}_1k.jpg"))
    px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(-1, 4)[:, :3]


def make_materials():
    looks = {}
    for name, spec in MATERIALS.items():
        mat = bpy.data.materials.new(name)
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Alpha"].default_value = spec.get("alpha", 1.0)
        if "emit" in spec:
            bsdf.inputs["Emission Color"].default_value = (*spec["color"], 1.0)
            bsdf.inputs["Emission Strength"].default_value = spec["emit"]
            mat["emissive_strength"] = spec["emit"]
        if "pbr" in spec:
            mat["pbr_set"] = spec["pbr"]
            tint = np.array(spec.get("tint", (1.0, 1.0, 1.0)))
            arm = texture_mean(spec["pbr"], "arm").mean(axis=0)
            albedo = srgb_to_linear(texture_mean(spec["pbr"], "diff")).mean(axis=0) * tint
            looks[name] = {"export": (tuple(tint), 1.0, 1.0), "bake": (tuple(albedo), float(arm[1]), float(arm[2]))}
        else:
            look = (spec["color"], spec.get("rough", 0.5), spec.get("metal", 0.0))
            looks[name] = {"export": look, "bake": look}
    return looks


def apply_look(looks, phase):
    for name, look in looks.items():
        color, rough, metal = look[phase]
        bsdf = bpy.data.materials[name].node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.seed = 0
    scene.cycles.use_animated_seed = False
    scene.view_settings.view_transform = "Standard"
    return scene


def export_glb(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(
        filepath=str(OUT / "classroom.glb"), export_format="GLB", use_selection=True, export_yup=True,
        export_extras=True, export_tangents=True, export_image_format="NONE", export_apply=True,
        export_animations=False, export_cameras=False, export_lights=False,
    )


def add_light(name, kind, energy, color, pos, direction=None, size=0.0):
    light = bpy.data.lights.new(name, kind)
    light.energy = energy
    light.color = color
    obj = bpy.data.objects.new(name, light)
    obj.location = to_blender(pos)
    if direction is not None:
        obj.rotation_euler = to_blender(direction).to_track_quat("-Z", "Y").to_euler()
    if kind == "SUN":
        light.angle = math.radians(2.0)
    else:
        light.shadow_soft_size = size
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_portal(sx, z):
    portal = bpy.data.lights.new(f"Portal{sx:+.0f}{z:+.0f}", "AREA")
    portal.cycles.is_portal = True
    portal.shape, portal.size, portal.size_y = "RECTANGLE", 3.3, 1.9
    obj = bpy.data.objects.new(portal.name, portal)
    obj.location = to_blender((sx * 10.2, 2.85, z))
    obj.rotation_euler = to_blender((-sx, 0.0, 0.0)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(obj)


def setup_lighting(scene):
    world = bpy.data.worlds.new("Sky")
    scene.world = world
    nodes, links = world.node_tree.nodes, world.node_tree.links
    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type = "SINGLE_SCATTERING"
    sky.sun_disc = False
    to_sun = -to_blender(SUN_DIR).normalized()
    sky.sun_elevation = math.asin(to_sun.z)
    sky.sun_rotation = math.atan2(to_sun.x, to_sun.y)
    links.new(sky.outputs["Color"], nodes["Background"].inputs["Color"])
    sun = add_light("Sun", "SUN", SUN_STRENGTH, SUN_COLOR, (0.0, 8.0, 0.0), SUN_DIR)
    lamps = [add_light(f"Lamp{i}", "POINT", LAMP_POWER, LAMP_COLOR, (x, LAMP_Y, z), size=0.25) for i, (x, z) in enumerate(FIXTURES)]
    for i, (pos, aim, energy, color, cone) in enumerate(ACCENTS):
        spot = add_light(f"Accent{i}", "SPOT", energy, color, pos, aim, size=0.08)
        spot.data.spot_size, spot.data.spot_blend = math.radians(cone), 0.45
        lamps.append(spot)
    for sx in (-1.0, 1.0):
        for z in WINDOWS_Z:
            add_portal(sx, z)
    return world, [sun, *lamps]


def set_sources(world, lights, sky, dynamic, fluorescent, screens):
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = SKY_STRENGTH if sky else 0.0
    for obj in lights:
        obj.hide_render = not dynamic
    for name, on in (("Fluorescent", fluorescent), ("LaptopScreen", screens)):
        bsdf = bpy.data.materials[name].node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Emission Strength"].default_value = MATERIALS[name]["emit"] if on else 0.0


def face_areas(objs):
    areas = {}
    for o in objs:
        for poly in o.data.polygons:
            name = o.data.materials[poly.material_index].name
            areas[name] = areas.get(name, 0.0) + poly.area
    return areas


def atlas_groups(objs, count):
    groups = [[] for _ in range(count)]
    loads = [0.0] * count
    for name, area in sorted(face_areas(objs).items(), key=lambda kv: (-kv[1], kv[0])):
        i = loads.index(min(loads))
        groups[i].append(name)
        loads[i] += area
    return groups


def unwrap_lightmaps(objs, groups):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
        o.data.uv_layers.active_index = 1
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    for group in groups:
        for o in objs:
            bm = bmesh.from_edit_mesh(o.data)
            names = [m.name for m in o.data.materials]
            for f in bm.faces:
                f.select_set(False)
            for f in bm.faces:
                if names[f.material_index] in group:
                    f.select_set(True)
            bmesh.update_edit_mesh(o.data)
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66.0), island_margin=ISLAND_MARGIN, area_weight=0.0,
            correct_aspect=True, scale_to_bounds=False,
        )
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in objs:
        o.data.uv_layers.active_index = 0


def read_pixels(img):
    px = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(img.size[1], img.size[0], 4)


def bake_pass(passes):
    bpy.ops.object.bake(
        type="DIFFUSE", pass_filter=passes, margin=BAKE_MARGIN, margin_type="EXTEND",
        use_clear=True, uv_layer="Lightmap", target="IMAGE_TEXTURES",
    )


def bake_lightmaps(scene, objs, groups, world, lights):
    images = [bpy.data.images.new(f"Lightmap{i}", LIGHTMAP_RES, LIGHTMAP_RES, float_buffer=True) for i in range(len(groups))]
    for i, group in enumerate(groups):
        for name in group:
            mat = bpy.data.materials[name]
            mat["lightmap_atlas"] = i
            node = mat.node_tree.nodes.new("ShaderNodeTexImage")
            node.name, node.image = "LightmapBake", images[i]
            mat.node_tree.nodes.active = node
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    scene.cycles.samples = BAKE_SAMPLES
    set_sources(world, lights, sky=True, dynamic=False, fluorescent=False, screens=True)
    bake_pass({"DIRECT", "INDIRECT"})
    baked = [read_pixels(img) for img in images]
    set_sources(world, lights, sky=False, dynamic=True, fluorescent=False, screens=False)
    bake_pass({"INDIRECT"})
    for img, acc in zip(images, baked):
        acc += read_pixels(img)
        img.pixels.foreach_set(acc.ravel())
    for name in (n for g in groups for n in g):
        nodes = bpy.data.materials[name].node_tree.nodes
        nodes.remove(nodes["LightmapBake"])
    return [denoise(scene, img) * (acc[..., 3:4] > 0.0) for img, acc in zip(images, baked)]


def render_to_array(scene, width, height):
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    path = TMP / "render.exr"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(path))
    px = read_pixels(img)
    bpy.data.images.remove(img)
    return px


def denoise(scene, img):
    tree = bpy.data.node_groups.new("Denoise", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    src = tree.nodes.new("CompositorNodeImage")
    src.image = img
    dn = tree.nodes.new("CompositorNodeDenoise")
    dn.inputs["HDR"].default_value = True
    out = tree.nodes.new("NodeGroupOutput")
    tree.links.new(src.outputs["Image"], dn.inputs["Image"])
    tree.links.new(dn.outputs["Image"], out.inputs[0])
    scene.compositing_node_group = tree
    samples = scene.cycles.samples
    scene.cycles.samples = 1
    px = render_to_array(scene, img.size[0], img.size[1])
    scene.cycles.samples = samples
    scene.compositing_node_group = None
    bpy.data.node_groups.remove(tree)
    return np.maximum(px, 0.0)


def png_bytes(rgba):
    h, w, c = rgba.shape
    x = rgba.reshape(h, w * c).astype(np.int16)
    a = np.zeros_like(x)
    a[:, c:] = x[:, :-c]
    b = np.zeros_like(x)
    b[1:] = x[:-1]
    ab = np.zeros_like(x)
    ab[1:, c:] = x[:-1, :-c]
    p = a + b - ab
    pa, pb, pc = np.abs(p - a), np.abs(p - b), np.abs(p - ab)
    paeth = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, ab))
    best = None
    for ftype, pred in enumerate((0, a, b, (a + b) // 2, paeth)):
        rows = ((x - pred) % 256).astype(np.uint8)
        data = zlib.compress(np.hstack([np.full((h, 1), ftype, np.uint8), rows]).tobytes(), 9)
        best = data if best is None or len(data) < len(best) else best

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    header = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", best) + chunk(b"IEND", b"")


def write_rgbm(path, hdr):
    path.write_bytes(png_bytes(encode_rgbm(hdr[::-1, :, :3])))
    return path.stat().st_size


def setup_probe_camera(scene):
    cam = bpy.data.cameras.new("Probe")
    cam.type = "PANO"
    cam.panorama_type = "EQUIRECTANGULAR"
    cam.clip_start = 0.05
    obj = bpy.data.objects.new("Probe", cam)
    obj.location = to_blender(PROBE_POS)
    obj.rotation_euler = (math.pi / 2, 0.0, 0.0)
    scene.collection.objects.link(obj)
    scene.camera = obj


def add_marker(name, color, pos):
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 50.0
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.3)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = to_blender(pos)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def verify_probe_orientation(scene):
    px, py, pz = PROBE_POS
    markers = [
        add_marker("MarkerFront", (1.0, 0.0, 0.0), (px, py, pz - 3.0)),
        add_marker("MarkerRight", (0.0, 1.0, 0.0), (px + 3.0, py, pz)),
        add_marker("MarkerUp", (0.0, 0.0, 1.0), (px, py + 3.0, pz)),
    ]
    scene.cycles.samples = 16
    w, h = PROBE_SIZE
    img = render_to_array(scene, w, h)[::-1, :, :3]
    found = []
    for ch in range(3):
        score = img[..., ch] - img[..., [c for c in range(3) if c != ch]].max(axis=-1)
        rows, cols = np.nonzero(score > 0.5 * score.max())
        found.append((rows.mean(), cols.mean(), rows.min()))
    for obj in markers:
        bpy.data.objects.remove(obj)
    (fr, fc, _), (rr, rc, _), (_, _, ur) = found
    print(f"[classroom] probe markers -Z=(row {fr:.1f}, col {fc:.1f}) +X=(row {rr:.1f}, col {rc:.1f}) +Y=(top row {ur})", flush=True)
    assert abs(fc - w / 2) <= 2 and abs(fr - h / 2) <= 2, "-Z must be at the image centre"
    assert abs(rc - 3 * w / 4) <= 2 and abs(rr - h / 2) <= 2, "+X must be at u=0.75"
    assert ur == 0, "+Y must be at the top row"


def render_probe(scene, world, lights):
    set_sources(world, lights, sky=True, dynamic=True, fluorescent=True, screens=True)
    verify_probe_orientation(scene)
    scene.cycles.samples = PROBE_SAMPLES
    scene.cycles.use_denoising = True
    hdr = render_to_array(scene, *PROBE_SIZE)
    scene.cycles.use_denoising = False
    return write_rgbm(OUT / "classroom_probe.png", hdr)


def write_lights_json(atlas_files):
    sun_color = [round(c * SUN_STRENGTH / math.pi, 5) for c in SUN_COLOR]
    intensity = round(LAMP_POWER / (4.0 * math.pi**2), 5)
    data = {
        "rgbm_range": RGBM_RANGE,
        "lightmaps": atlas_files,
        "sun": {"sun_dir": list(SUN_DIR), "sun_color": sun_color},
        "points": [
            {"pos": [x, LAMP_Y, z], "color": list(LAMP_COLOR), "intensity": intensity, "radius": LAMP_RADIUS}
            for x, z in FIXTURES
        ]
        + [
            {"pos": list(pos), "color": list(color), "intensity": round(energy / (4.0 * math.pi**2), 5), "radius": 4.0}
            for pos, _, energy, color, _ in ACCENTS
        ],
    }
    (OUT / "classroom_lights.json").write_text(json.dumps(data, indent=2) + "\n")


def bake_atlases(scene, objs, world, lights):
    for old in OUT.glob("classroom_lightmap*.png"):
        old.unlink()
    groups = atlas_groups(objs, ATLASES)
    unwrap_lightmaps(objs, groups)
    maps = bake_lightmaps(scene, objs, groups, world, lights)
    files = [f"classroom_lightmap_{i}.png" for i in range(ATLASES)]
    sizes = [write_rgbm(OUT / f, m) for f, m in zip(files, maps)]
    for f, size, group in zip(files, sizes, groups):
        print(f"[classroom] {f} {LIGHTMAP_RES}px {size} bytes: {', '.join(group)}", flush=True)
    if max(sizes) > MAX_BYTES:
        raise RuntimeError("A lightmap atlas exceeds 1 MB: raise ATLASES or lower LIGHTMAP_RES.")
    return files


def main():
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    scene = reset_scene()
    looks = make_materials()
    shell = build_object("ClassroomShell", shell_parts())
    static = build_object("ClassroomStatic", static_parts())
    shell["casts_shadow"] = 1
    static["casts_shadow"] = 1
    objs = [static, shell]
    world, lights = setup_lighting(scene)
    setup_probe_camera(scene)
    apply_look(looks, "bake")
    files = bake_atlases(scene, objs, world, lights)
    print(f"[classroom] lightmaps baked at {time.time() - start:.1f}s", flush=True)
    print(f"[classroom] probe {render_probe(scene, world, lights)} bytes at {time.time() - start:.1f}s", flush=True)
    apply_look(looks, "export")
    write_lights_json(files)
    export_glb(objs)
    glb_size = (OUT / "classroom.glb").stat().st_size
    print(f"[classroom] glb {glb_size} bytes, done in {time.time() - start:.1f}s", flush=True)
    if glb_size > MAX_BYTES:
        raise RuntimeError("classroom.glb exceeds 1 MB.")


main()
