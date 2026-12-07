import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector, noise

OUT = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path("assets/models")
FACE_BUDGET = 5000
K = 1.5 / 1030.0
CX, GROUND = 650.0, 770.0
BRONZE = (0.42, 0.24, 0.13)
PATINA = (0.22, 0.24, 0.17)

SPINE = [((142, 400), 46), ((195, 352), 92), ((262, 322), 80), ((340, 310), 86), ((470, 330), 118), ((640, 322), 110), ((800, 312), 108), ((890, 322), 96)]
TAIL = [((890, 322), 50), ((935, 332), 32), ((1000, 420), 24), ((1080, 482), 20), ((1140, 452), 17), ((1162, 385), 15)]
LEGS = [
    (60, [((440, 380), 82), ((385, 470), 46), ((290, 580), 26), ((240, 642), 32)]),
    (-60, [((480, 380), 82), ((500, 500), 46), ((510, 610), 27), ((505, 712), 34)]),
    (62, [((880, 370), 96), ((945, 500), 52), ((990, 600), 26), ((975, 742), 34)]),
    (-62, [((845, 370), 96), ((800, 505), 50), ((745, 600), 26), ((685, 712), 33)]),
]
EARS = [(38, (252, 268)), (-38, (240, 274))]
BASE_TOP = 700


def p(xy, z=0.0) -> Vector:
    return Vector(((xy[0] - CX) * K, z * K, (GROUND - xy[1]) * K))


def material(name: str, rgb, rough: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = 1.0
    return mat


def apply_all(obj) -> None:
    bpy.context.view_layer.objects.active = obj
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def skin_chain(name: str, spine: list, branches: list[tuple[int, list]], mat) -> bpy.types.Object:
    bm = bmesh.new()
    radii = []

    def add(co, r, prev):
        v = bm.verts.new(co)
        radii.append(r * K)
        if prev is not None:
            bm.edges.new((prev, v))
        return v

    axis = []
    for co, r in spine:
        axis.append(add(co, r, axis[-1] if axis else None))
    for root, chain in branches:
        prev = axis[root]
        for co, r in chain:
            prev = add(co, r, prev)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    obj.modifiers.new("skin", "SKIN").branch_smoothing = 0.6
    for sv, r in zip(me.skin_vertices[0].data, radii):
        sv.radius = (r, r * 0.8)
    me.skin_vertices[0].data[len(spine) // 2].use_root = True
    obj.modifiers.new("sub", "SUBSURF").levels = 3
    obj.data.materials.append(mat)
    apply_all(obj)
    return obj


def body(mat) -> bpy.types.Object:
    spine = [(p(xy), r) for xy, r in SPINE]
    branches = [(len(SPINE) - 1, [(p(xy), r) for xy, r in TAIL[1:]])]
    for z, leg in LEGS:
        root = 4 if leg[0][0][0] < 650 else 7
        branches.append((root, [(p(xy, z), r) for xy, r in leg[1:]]))
    for z, xy in EARS:
        branches.append((1, [(p((xy[0] - 8, xy[1] + 22), z * 0.85), 19), (p(xy, z), 10)]))
    obj = skin_chain("tiger", spine, branches, mat)
    sculpt(obj, 0.016, 9.0)
    return obj


def sculpt(obj, amount: float, freq: float) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    for v in bm.verts:
        q = v.co * freq
        stroke = noise.noise(Vector((q.x * 0.6, q.y * 2.2, q.z * 1.4)))
        chip = noise.cell(q * 1.7)
        v.co += v.normal * amount * (stroke + 0.6 * chip - 0.3)
    bm.to_mesh(obj.data)
    bm.free()


def base(mat) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    obj = bpy.context.active_object
    obj.modifiers.new("sub", "SUBSURF").levels = 4
    apply_all(obj)
    half = Vector(((1090 - 210) * K / 2, 170 * K, (GROUND - BASE_TOP) * K))
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    ext = Vector([max(abs(v.co[i]) for v in bm.verts) for i in range(3)])
    for v in bm.verts:
        v.co = Vector([v.co[i] / ext[i] * half[i] for i in range(3)])
    bm.normal_update()
    for v in bm.verts:
        lift = max(0.0, v.co.z) / half.z
        v.co.x *= 1.0 - 0.12 * lift
        v.co.y *= 1.0 - 0.25 * lift
        v.co += v.normal * (noise.noise(v.co * 6.0) * 0.022 + noise.cell(v.co * 18.0) * 0.01)
        v.co.z = max(v.co.z, 0.0)
    bm.to_mesh(obj.data)
    bm.free()
    obj.location.x = p((650, 0)).x
    obj.data.materials.append(mat)
    return obj


def bake_patina(obj) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 96
    scene.world = scene.world or bpy.data.worlds.new("w")
    scene.world.light_settings.distance = 0.12
    attr = obj.data.color_attributes.new("AO", "FLOAT_COLOR", "POINT")
    obj.data.color_attributes.active_color = attr
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="AO", target="VERTEX_COLORS")
    for d in attr.data:
        ao = d.color[0]
        crevice = max(0.0, 0.75 - ao) / 0.75
        tint = [(1 - crevice) * 1.0 + crevice * (pc / bc) for pc, bc in zip(PATINA, BRONZE)]
        shade = 0.35 + 0.65 * ao
        d.color = (*(min(1.6, t * shade) / 1.6 for t in tint), 1.0)


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bronze = material("bronze", BRONZE, 0.45)
    rock = material("bronze_base", (0.30, 0.22, 0.14), 0.62)
    parts = [body(bronze), base(rock)]
    bpy.ops.object.select_all(action="DESELECT")
    for part in parts:
        part.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.active_object
    faces = len(obj.data.polygons)
    if faces > FACE_BUDGET:
        obj.modifiers.new("dec", "DECIMATE").ratio = FACE_BUDGET / faces
        apply_all(obj)
    bpy.ops.object.shade_smooth()
    bake_patina(obj)
    bpy.ops.wm.obj_export(
        filepath=str(OUT / "uni_tiger.obj"),
        export_selected_objects=True,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
        export_colors=True,
        export_triangulated_mesh=True,
        export_normals=True,
        export_uv=False,
    )
    print("BUILT uni_tiger faces", len(obj.data.polygons))


main()
