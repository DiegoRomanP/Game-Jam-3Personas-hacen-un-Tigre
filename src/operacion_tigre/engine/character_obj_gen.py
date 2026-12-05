"""Procedural organic Wavefront .obj + .mtl layered 3D character generator.

Generates anatomically proportioned, smooth-normal, multi-material layered .obj + .mtl
character meshes (< 300 KB each) for:
- player_uni.obj/.mtl         (UNI Cachimbo student with hoodie & sculpted backpack)
- student_standing.obj/.mtl   (Standing UNI classmate)
- student_seated.obj/.mtl     (Seated UNI classmate typing at classroom desk)
- keiko_npc.obj/.mtl          (Keiko with sculpted layered bob hair, orange blazer & megaphone)
- delegate_npc.obj/.mtl       (El Delegado with formal hair, 3D glasses, tie, blazer & ID badge)

Each body layer uses its own `usemtl` material group so the engine can re-skin
multiple classmates cleanly with `material_overrides` while sharing the .obj geometry.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


class LayeredObjBuilder:
    """Builds smooth-shaded organic Wavefront .obj + .mtl meshes organized by named layers."""

    def __init__(self, obj_name: str, mtl_filename: str) -> None:
        self.obj_name = obj_name
        self.mtl_filename = mtl_filename
        self.materials: dict[str, tuple[float, float, float]] = {}
        self.positions: list[tuple[float, float, float]] = []
        self.normals: list[tuple[float, float, float]] = []
        # list of (group_name, material_name, list_of_tris_as_1based_(v, n)_triples)
        self.groups: list[tuple[str, str, list[tuple[int, int, int]]]] = []

    def define_material(self, name: str, rgb: tuple[float, float, float]) -> None:
        self.materials[name] = rgb

    def _add_vn(self, p: np.ndarray, n: np.ndarray) -> int:
        norm = float(np.linalg.norm(n))
        if norm > 1e-8:
            n = n / norm
        else:
            n = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.positions.append((float(p[0]), float(p[1]), float(p[2])))
        self.normals.append((float(n[0]), float(n[1]), float(n[2])))
        return len(self.positions)  # 1-based index (v and vn share index!)

    def add_ellipsoid(
        self,
        group: str,
        material: str,
        center: tuple[float, float, float],
        radii: tuple[float, float, float],
        *,
        stacks: int = 10,
        slices: int = 14,
        chin_taper: float = 0.0,
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
    ) -> None:
        """Add a smooth UV ellipsoid (with optional organic jaw/chin taper for heads)."""
        cx, cy, cz = center
        rx, ry, rz = radii
        cy_rot, sy_rot = math.cos(yaw_rad), math.sin(yaw_rad)
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)

        def xform(x: float, y: float, z: float) -> tuple[np.ndarray, np.ndarray]:
            # Subtle jaw taper on lower half of ellipsoid (for natural human head silhouette)
            taper = 1.0 - chin_taper * max(0.0, -y) * 0.55
            lx, ly, lz = x * rx * taper, y * ry, z * rz * (1.0 - chin_taper * max(0.0, -y) * 0.25)
            # Pitch around X then Yaw around Y
            py = ly * cp - lz * sp
            pz = ly * sp + lz * cp
            px = lx
            wx = px * cy_rot + pz * sy_rot + cx
            wy = py + cy
            wz = -px * sy_rot + pz * cy_rot + cz

            nx, ny, nz = x / max(rx * taper, 1e-4), y / max(ry, 1e-4), z / max(rz, 1e-4)
            npy = ny * cp - nz * sp
            npz = ny * sp + nz * cp
            wnx = nx * cy_rot + npz * sy_rot
            wny = npy
            wnz = -nx * sy_rot + npz * cy_rot
            return np.array([wx, wy, wz], dtype=np.float32), np.array([wnx, wny, wnz], dtype=np.float32)

        grid: list[list[int]] = []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks  # 0 (top pole) -> pi (bottom pole)
            y = math.cos(phi)
            sin_p = math.sin(phi)
            ring: list[int] = []
            for j in range(slices):
                theta = 2.0 * math.pi * j / slices
                x = sin_p * math.cos(theta)
                z = sin_p * math.sin(theta)
                p, n = xform(x, y, z)
                ring.append(self._add_vn(p, n))
            grid.append(ring)

        tris: list[tuple[int, int, int]] = []
        for i in range(stacks):
            for j in range(slices):
                jn = (j + 1) % slices
                a = grid[i][j]
                b = grid[i + 1][j]
                c = grid[i + 1][jn]
                d = grid[i][jn]
                if i > 0:
                    tris.append((a, d, c))
                if i < stacks - 1:
                    tris.append((a, c, b))
        self.groups.append((group, material, tris))

    def add_limb(
        self,
        group: str,
        material: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float,
        *,
        slices: int = 12,
        rings: int = 4,
        scale_x: float = 1.0,
        scale_z: float = 1.0,
        cap_ends: bool = True,
    ) -> None:
        """Add a smooth anatomical tapered tube/capsule connecting 3D joint p0 to p1."""
        a = np.array(p0, dtype=np.float32)
        b = np.array(p1, dtype=np.float32)
        axis = b - a
        length = float(np.linalg.norm(axis))
        if length < 1e-5:
            return
        t_dir = axis / length
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(t_dir[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u_dir = np.cross(ref, t_dir)
        u_dir /= float(np.linalg.norm(u_dir))
        v_dir = np.cross(t_dir, u_dir)

        grid: list[list[int]] = []
        for k in range(rings + 1):
            frac = k / float(rings)
            center = a + axis * frac
            # Slight organic muscle bulge in the middle of the limb
            bulge = 1.0 + 0.06 * math.sin(frac * math.pi)
            r = (r0 + (r1 - r0) * frac) * bulge
            ring: list[int] = []
            for j in range(slices):
                ang = 2.0 * math.pi * j / slices
                cu, sv = math.cos(ang), math.sin(ang)
                radial = u_dir * (cu * scale_x) + v_dir * (sv * scale_z)
                p = center + radial * r
                ring.append(self._add_vn(p, radial))
            grid.append(ring)

        tris: list[tuple[int, int, int]] = []
        for k in range(rings):
            for j in range(slices):
                jn = (j + 1) % slices
                v00, v01 = grid[k][j], grid[k][jn]
                v10, v11 = grid[k + 1][j], grid[k + 1][jn]
                tris.append((v00, v11, v10))
                tris.append((v00, v01, v11))

        if cap_ends:
            c0 = self._add_vn(a, -t_dir)
            c1 = self._add_vn(b, t_dir)
            for j in range(slices):
                jn = (j + 1) % slices
                tris.append((c0, grid[0][j], grid[0][jn]))
                tris.append((c1, grid[rings][jn], grid[rings][j]))

        self.groups.append((group, material, tris))

    def add_torso_loft(
        self,
        group: str,
        material: str,
        profile: list[tuple[float, float, float, float]],  # (y, rx, rz, z_offset)
        *,
        slices: int = 16,
    ) -> None:
        """Build a sculpted anatomical torso / garment loft from vertical cross-section rings."""
        grid: list[list[int]] = []
        for idx, (y, rx, rz, zoff) in enumerate(profile):
            # Estimate vertical slope for realistic smooth normals
            y_prev, rx_prev, rz_prev, _ = profile[max(0, idx - 1)]
            y_next, rx_next, rz_next, _ = profile[min(len(profile) - 1, idx + 1)]
            dy = max(1e-4, y_next - y_prev)
            dr = ((rx_next + rz_next) - (rx_prev + rz_prev)) * 0.5
            ny = -dr / dy

            ring: list[int] = []
            for j in range(slices):
                ang = 2.0 * math.pi * j / slices
                ca, sa = math.cos(ang), math.sin(ang)
                # Slightly flatter chest/back than a pure cylinder for human torso feel
                p = np.array([rx * ca, y, zoff + rz * sa], dtype=np.float32)
                n = np.array([ca / max(rx, 0.05), ny, sa / max(rz, 0.05)], dtype=np.float32)
                ring.append(self._add_vn(p, n))
            grid.append(ring)

        tris: list[tuple[int, int, int]] = []
        for i in range(len(profile) - 1):
            for j in range(slices):
                jn = (j + 1) % slices
                a, b = grid[i][j], grid[i][jn]
                c, d = grid[i + 1][jn], grid[i + 1][j]
                tris.append((a, c, b))
                tris.append((a, d, c))

        # Top & bottom caps
        y0, _, _, z0 = profile[0]
        y1, _, _, z1 = profile[-1]
        bot_c = self._add_vn(np.array([0.0, y0, z0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32))
        top_c = self._add_vn(np.array([0.0, y1, z1], dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        for j in range(slices):
            jn = (j + 1) % slices
            tris.append((bot_c, grid[0][j], grid[0][jn]))
            tris.append((top_c, grid[-1][jn], grid[-1][j]))
        self.groups.append((group, material, tris))

    def to_mtl_text(self) -> str:
        lines = [f"# Material Library for {self.obj_name}"]
        for name, (r, g, b) in self.materials.items():
            lines.extend([
                f"newmtl {name}",
                f"Kd {r:.4f} {g:.4f} {b:.4f}",
                "Ka 0.2000 0.2000 0.2000",
                "Ks 0.2500 0.2500 0.2500",
                "Ns 32.0",
                "",
            ])
        return "\n".join(lines)

    def to_obj_text(self) -> str:
        lines = [
            f"# Operacion Tigre - Layered Smooth Organic 3D Character ({self.obj_name})",
            f"mtllib {self.mtl_filename}",
            f"o {self.obj_name}",
        ]
        for x, y, z in self.positions:
            lines.append(f"v {x:.4f} {y:.4f} {z:.4f}")
        for nx, ny, nz in self.normals:
            lines.append(f"vn {nx:.4f} {ny:.4f} {nz:.4f}")
        for gname, mat, tris in self.groups:
            lines.append(f"g {gname}")
            lines.append(f"usemtl {mat}")
            for a, b, c in tris:
                lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
        return "\n".join(lines) + "\n"


def _add_common_head(
    b: LayeredObjBuilder,
    head_y: float,
    head_z: float,
    *,
    hair_style: str = "short",
    has_glasses: bool = False,
) -> None:
    # Neck
    b.add_limb("neck", "skin", (0.0, head_y - 0.21, head_z - 0.01), (0.0, head_y - 0.06, head_z), 0.068, 0.062, slices=10, rings=2)
    # Sculpted human head (with soft jawline chin taper)
    b.add_ellipsoid("head", "skin", (0.0, head_y, head_z), (0.145, 0.175, 0.155), stacks=12, slices=16, chin_taper=0.38)
    # Subtle nose & ears
    b.add_ellipsoid("nose", "skin", (0.0, head_y - 0.015, head_z + 0.148), (0.020, 0.028, 0.025), stacks=6, slices=8)
    b.add_ellipsoid("ear_l", "skin", (-0.142, head_y - 0.005, head_z - 0.005), (0.024, 0.040, 0.030), stacks=6, slices=8)
    b.add_ellipsoid("ear_r", "skin", (0.142, head_y - 0.005, head_z - 0.005), (0.024, 0.040, 0.030), stacks=6, slices=8)

    # Expressive layered eyes (sclera + dark iris/pupil) & eyebrows
    for sx in (-0.052, 0.052):
        b.add_ellipsoid("eye_white", "eye_white", (sx, head_y + 0.018, head_z + 0.132), (0.026, 0.020, 0.016), stacks=6, slices=8)
        b.add_ellipsoid("eye_pupil", "eye_pupil", (sx, head_y + 0.018, head_z + 0.144), (0.015, 0.015, 0.010), stacks=6, slices=8)
        b.add_limb(
            "eyebrow",
            "hair",
            (sx - 0.028, head_y + 0.052, head_z + 0.136),
            (sx + 0.028, head_y + 0.050, head_z + 0.136),
            0.009,
            0.009,
            slices=6,
            rings=1,
        )
    # Subtle mouth line
    b.add_limb("mouth", "mouth", (-0.032, head_y - 0.072, head_z + 0.128), (0.032, head_y - 0.072, head_z + 0.128), 0.008, 0.008, slices=6, rings=1)

    # Layered sculpted hair styles
    if hair_style == "bob":
        # Keiko's smooth layered shoulder-length bob haircut
        b.add_ellipsoid("hair_crown", "hair", (0.0, head_y + 0.042, head_z - 0.012), (0.168, 0.160, 0.172), stacks=10, slices=16)
        b.add_ellipsoid("hair_back", "hair", (0.0, head_y - 0.075, head_z - 0.088), (0.165, 0.185, 0.105), stacks=10, slices=14)
        b.add_ellipsoid("hair_side_l", "hair", (-0.138, head_y - 0.068, head_z - 0.008), (0.058, 0.165, 0.105), stacks=8, slices=10)
        b.add_ellipsoid("hair_side_r", "hair", (0.138, head_y - 0.068, head_z - 0.008), (0.058, 0.165, 0.105), stacks=8, slices=10)
        b.add_ellipsoid("hair_bangs", "hair", (0.035, head_y + 0.108, head_z + 0.095), (0.120, 0.058, 0.075), stacks=6, slices=10)
    elif hair_style == "formal":
        # Delegate's sharp side-parted academic hair
        b.add_ellipsoid("hair_top", "hair", (0.0, head_y + 0.058, head_z - 0.014), (0.158, 0.136, 0.165), stacks=10, slices=14)
        b.add_ellipsoid("hair_back", "hair", (0.0, head_y + 0.005, head_z - 0.088), (0.148, 0.132, 0.092), stacks=8, slices=12)
        b.add_ellipsoid("hair_swoosh", "hair", (-0.035, head_y + 0.126, head_z + 0.075), (0.125, 0.052, 0.082), stacks=6, slices=10)
    else:
        # Casual UNI student layered hair
        b.add_ellipsoid("hair_top", "hair", (0.0, head_y + 0.055, head_z - 0.015), (0.158, 0.142, 0.166), stacks=10, slices=14)
        b.add_ellipsoid("hair_back", "hair", (0.0, head_y - 0.005, head_z - 0.082), (0.148, 0.132, 0.095), stacks=8, slices=12)
        b.add_ellipsoid("hair_fringe", "hair", (0.0, head_y + 0.108, head_z + 0.085), (0.132, 0.050, 0.072), stacks=6, slices=10)

    if has_glasses:
        for sx in (-0.056, 0.056):
            b.add_ellipsoid("glasses_lens", "glasses", (sx, head_y + 0.018, head_z + 0.156), (0.040, 0.028, 0.010), stacks=6, slices=10)
            b.add_ellipsoid("glasses_frame", "glasses_frame", (sx, head_y + 0.018, head_z + 0.152), (0.046, 0.034, 0.009), stacks=6, slices=10)
        b.add_limb("glasses_bridge", "glasses_frame", (-0.020, head_y + 0.022, head_z + 0.156), (0.020, head_y + 0.022, head_z + 0.156), 0.006, 0.006, slices=6, rings=1)


def _add_sneakers(b: LayeredObjBuilder, left_foot: tuple[float, float, float], right_foot: tuple[float, float, float]) -> None:
    for side, (fx, fy, fz) in (("l", left_foot), ("r", right_foot)):
        b.add_ellipsoid(f"shoe_upper_{side}", "shoes", (fx, fy + 0.055, fz + 0.045), (0.070, 0.055, 0.135), stacks=8, slices=12)
        b.add_ellipsoid(f"shoe_sole_{side}", "sole", (fx, fy + 0.018, fz + 0.045), (0.074, 0.022, 0.142), stacks=6, slices=12)


def _define_base_materials(b: LayeredObjBuilder, shirt: tuple[float, float, float], hair: tuple[float, float, float]) -> None:
    b.define_material("skin", (0.94, 0.77, 0.64))
    b.define_material("hair", hair)
    b.define_material("shirt", shirt)
    b.define_material("collar", (0.95, 0.96, 0.98))
    b.define_material("pants", (0.16, 0.20, 0.30))
    b.define_material("shoes", (0.14, 0.15, 0.20))
    b.define_material("sole", (0.94, 0.94, 0.96))
    b.define_material("eye_white", (0.97, 0.97, 0.99))
    b.define_material("eye_pupil", (0.08, 0.08, 0.11))
    b.define_material("mouth", (0.58, 0.28, 0.28))
    b.define_material("glasses", (0.82, 0.94, 1.00))
    b.define_material("glasses_frame", (0.10, 0.10, 0.14))
    b.define_material("backpack", (0.19, 0.25, 0.36))
    b.define_material("tie", (0.68, 0.12, 0.20))
    b.define_material("badge", (0.96, 0.92, 0.74))
    b.define_material("megaphone", (0.95, 0.95, 0.97))
    b.define_material("megaphone_trim", (0.88, 0.24, 0.14))


def build_standing_character(
    name: str,
    mtl_file: str,
    *,
    shirt_color: tuple[float, float, float] = (0.56, 0.10, 0.18),
    hair_color: tuple[float, float, float] = (0.10, 0.08, 0.09),
    hair_style: str = "short",
    has_glasses: bool = False,
    has_backpack: bool = False,
    has_tie_and_badge: bool = False,
    has_megaphone: bool = False,
) -> LayeredObjBuilder:
    b = LayeredObjBuilder(name, mtl_file)
    _define_base_materials(b, shirt_color, hair_color)

    # Legs (hip -> knee -> ankle) + Sneakers
    for sx in (-0.115, 0.115):
        b.add_limb("thigh", "pants", (sx, 0.80, 0.0), (sx, 0.44, 0.01), 0.092, 0.072, slices=12, rings=3)
        b.add_ellipsoid("knee", "pants", (sx, 0.44, 0.012), (0.070, 0.068, 0.070), stacks=6, slices=10)
        b.add_limb("calf", "pants", (sx, 0.44, 0.01), (sx, 0.08, -0.01), 0.070, 0.055, slices=12, rings=3)
    _add_sneakers(b, (-0.115, 0.0, -0.01), (0.115, 0.0, -0.01))

    # Pelvis + Sculpted Anatomical Torso (waist -> ribcage -> broad chest -> shoulders)
    b.add_ellipsoid("pelvis", "pants", (0.0, 0.78, 0.0), (0.215, 0.115, 0.145), stacks=8, slices=14)
    b.add_torso_loft(
        "torso",
        "shirt",
        [
            (0.76, 0.205, 0.138, 0.00),
            (0.92, 0.195, 0.132, 0.00),
            (1.12, 0.238, 0.154, 0.01),
            (1.29, 0.262, 0.148, 0.00),
            (1.38, 0.145, 0.105, 0.00),
        ],
        slices=16,
    )
    # Shirt collar / undershirt V-front
    b.add_ellipsoid("collar", "collar", (0.0, 1.32, 0.085), (0.095, 0.110, 0.085), stacks=8, slices=12)

    if has_tie_and_badge:
        b.add_limb("tie_body", "tie", (0.0, 1.33, 0.155), (0.0, 0.94, 0.165), 0.028, 0.042, slices=8, rings=3, scale_z=0.35)
        b.add_ellipsoid("id_badge", "badge", (0.12, 1.16, 0.158), (0.046, 0.060, 0.014), stacks=6, slices=8)

    if has_backpack:
        b.add_ellipsoid("backpack_main", "backpack", (0.0, 1.09, -0.205), (0.185, 0.225, 0.105), stacks=10, slices=14)
        b.add_ellipsoid("backpack_pocket", "backpack", (0.0, 0.97, -0.285), (0.135, 0.105, 0.055), stacks=8, slices=10)
        for sx in (-0.155, 0.155):
            b.add_limb("strap", "backpack", (sx, 1.33, 0.08), (sx, 0.95, 0.12), 0.022, 0.022, slices=6, rings=2)

    # Arms + Shoulders + Hands
    # Left arm natural relaxed pose
    b.add_ellipsoid("shoulder_l", "shirt", (-0.250, 1.28, 0.0), (0.070, 0.070, 0.070), stacks=8, slices=10)
    b.add_limb("upper_arm_l", "shirt", (-0.260, 1.28, 0.0), (-0.305, 0.98, 0.02), 0.068, 0.056, slices=10, rings=3)
    b.add_limb("forearm_l", "shirt", (-0.305, 0.98, 0.02), (-0.295, 0.72, 0.07), 0.055, 0.046, slices=10, rings=3)
    b.add_ellipsoid("hand_l", "skin", (-0.292, 0.69, 0.08), (0.044, 0.052, 0.044), stacks=8, slices=10)

    # Right arm (holds megaphone up for Keiko, or natural stance for others)
    b.add_ellipsoid("shoulder_r", "shirt", (0.250, 1.28, 0.0), (0.070, 0.070, 0.070), stacks=8, slices=10)
    if has_megaphone:
        b.add_limb("upper_arm_r", "shirt", (0.260, 1.28, 0.0), (0.32, 1.06, 0.14), 0.068, 0.056, slices=10, rings=3)
        b.add_limb("forearm_r", "shirt", (0.32, 1.06, 0.14), (0.24, 1.22, 0.30), 0.055, 0.046, slices=10, rings=3)
        b.add_ellipsoid("hand_r", "skin", (0.23, 1.24, 0.32), (0.046, 0.046, 0.046), stacks=8, slices=10)
        # 3D Megaphone cone + handle!
        b.add_limb("mega_handle", "megaphone_trim", (0.23, 1.20, 0.32), (0.23, 1.32, 0.34), 0.020, 0.022, slices=8, rings=1)
        b.add_limb("mega_cone", "megaphone", (0.23, 1.34, 0.28), (0.23, 1.36, 0.58), 0.042, 0.135, slices=14, rings=3)
        b.add_limb("mega_rim", "megaphone_trim", (0.23, 1.36, 0.56), (0.23, 1.36, 0.60), 0.136, 0.142, slices=14, rings=1)
    else:
        b.add_limb("upper_arm_r", "shirt", (0.260, 1.28, 0.0), (0.305, 0.98, 0.02), 0.068, 0.056, slices=10, rings=3)
        b.add_limb("forearm_r", "shirt", (0.305, 0.98, 0.02), (0.295, 0.72, 0.07), 0.055, 0.046, slices=10, rings=3)
        b.add_ellipsoid("hand_r", "skin", (0.292, 0.69, 0.08), (0.044, 0.052, 0.044), stacks=8, slices=10)

    _add_common_head(b, 1.56, 0.01, hair_style=hair_style, has_glasses=has_glasses)
    return b


def build_seated_student(
    name: str,
    mtl_file: str,
    *,
    has_glasses: bool = False,
) -> LayeredObjBuilder:
    """Build a natural seated UNI student leaning forward toward their desk laptop."""
    b = LayeredObjBuilder(name, mtl_file)
    _define_base_materials(b, (0.22, 0.44, 0.60), (0.10, 0.08, 0.09))

    # Seated legs: pelvis at y=0.56 -> thighs horizontal forward -> knees -> vertical shins -> sneakers
    b.add_ellipsoid("pelvis", "pants", (0.0, 0.56, -0.02), (0.21, 0.11, 0.15), stacks=8, slices=14)
    for sx in (-0.115, 0.115):
        b.add_limb("thigh", "pants", (sx, 0.56, 0.02), (sx, 0.54, 0.34), 0.090, 0.076, slices=10, rings=3)
        b.add_ellipsoid("knee", "pants", (sx, 0.53, 0.35), (0.076, 0.074, 0.076), stacks=6, slices=10)
        b.add_limb("calf", "pants", (sx, 0.52, 0.35), (sx, 0.09, 0.32), 0.072, 0.055, slices=10, rings=3)
    _add_sneakers(b, (-0.115, 0.0, 0.32), (0.115, 0.0, 0.32))

    # Seated torso (slight forward academic lean)
    b.add_torso_loft(
        "torso",
        "shirt",
        [
            (0.56, 0.200, 0.135, -0.02),
            (0.74, 0.192, 0.130, -0.01),
            (0.94, 0.232, 0.148, 0.01),
            (1.10, 0.252, 0.144, 0.02),
            (1.19, 0.140, 0.100, 0.03),
        ],
        slices=16,
    )
    b.add_ellipsoid("collar", "collar", (0.0, 1.13, 0.11), (0.090, 0.095, 0.070), stacks=8, slices=10)

    # Arms reaching naturally onto the classroom desk / laptop keyboard
    for sx in (-1.0, 1.0):
        b.add_ellipsoid("shoulder", "shirt", (sx * 0.242, 1.09, 0.02), (0.066, 0.066, 0.066), stacks=8, slices=10)
        b.add_limb("upper_arm", "shirt", (sx * 0.252, 1.09, 0.02), (sx * 0.285, 0.90, 0.16), 0.064, 0.054, slices=10, rings=2)
        b.add_limb("forearm", "shirt", (sx * 0.285, 0.90, 0.16), (sx * 0.195, 0.93, 0.40), 0.052, 0.042, slices=10, rings=2)
        b.add_ellipsoid("hand", "skin", (sx * 0.185, 0.93, 0.42), (0.040, 0.036, 0.046), stacks=6, slices=8)

    _add_common_head(b, 1.37, 0.04, hair_style="short", has_glasses=has_glasses)
    return b


def generate_all_character_assets(models_dir: Path) -> list[Path]:
    """Generate and write all layered Wavefront .obj + .mtl character models (<1MB each)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "player_uni",
            build_standing_character(
                "Player_UNI",
                "player_uni.mtl",
                shirt_color=(0.56, 0.10, 0.18),
                has_backpack=True,
            ),
        ),
        (
            "student_standing",
            build_standing_character(
                "Student_Standing",
                "student_standing.mtl",
                shirt_color=(0.20, 0.48, 0.62),
                has_backpack=False,
            ),
        ),
        (
            "student_seated",
            build_seated_student("Student_Seated", "student_seated.mtl", has_glasses=False),
        ),
        (
            "student_seated_glasses",
            build_seated_student("Student_Seated_Glasses", "student_seated_glasses.mtl", has_glasses=True),
        ),
        (
            "keiko_npc",
            build_standing_character(
                "Keiko_NPC",
                "keiko_npc.mtl",
                shirt_color=(0.96, 0.44, 0.10),
                hair_color=(0.08, 0.07, 0.08),
                hair_style="bob",
                has_megaphone=True,
            ),
        ),
        (
            "delegate_npc",
            build_standing_character(
                "Delegate_NPC",
                "delegate_npc.mtl",
                shirt_color=(0.14, 0.34, 0.64),
                hair_color=(0.13, 0.10, 0.09),
                hair_style="formal",
                has_glasses=True,
                has_tie_and_badge=True,
            ),
        ),
    ]

    written: list[Path] = []
    for stem, builder in specs:
        obj_path = models_dir / f"{stem}.obj"
        mtl_path = models_dir / f"{stem}.mtl"
        mtl_path.write_text(builder.to_mtl_text(), encoding="utf-8")
        obj_path.write_text(builder.to_obj_text(), encoding="utf-8")
        written.extend([obj_path, mtl_path])
    return written


if __name__ == "__main__":
    out = generate_all_character_assets(Path("assets/models"))
    for p in out:
        print(f"{p}: {p.stat().st_size / 1024:.1f} KB")
