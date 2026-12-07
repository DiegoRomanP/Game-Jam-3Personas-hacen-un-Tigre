"""Tests for Wavefront .obj parser and procedural mesh builders (no GL context needed)."""

from pathlib import Path
import numpy as np
import pytest

from operacion_tigre.engine.mesh import (
    build_box_data,
    build_uni_tiger_obj_text,
    load_obj_file,
    parse_mtl_text,
    parse_obj_text,
)


def test_parse_obj_text_triangulates_quads_and_generates_normals():
    obj = """
    v 0 0 0
    v 1 0 0
    v 1 1 0
    v 0 1 0
    f 1 2 3 4
    """
    verts, indices = parse_obj_text(obj)
    # 2 triangles = 6 indices; stride = 11 floats (pos3, norm3, uv2, col3)
    assert len(indices) == 6
    assert verts.ndim == 2
    assert verts.shape[1] == 11
    # Normals should point along +Z
    np.testing.assert_allclose(verts[0, 3:6], [0.0, 0.0, 1.0], atol=1e-5)


def test_parse_obj_text_preserves_explicit_normals_and_uvs():
    obj = """
    v 0 0 0
    v 1 0 0
    v 0 1 0
    vt 0.0 0.0
    vt 1.0 0.0
    vt 0.0 1.0
    vn 0.0 1.0 0.0
    f 1/1/1 2/2/1 3/3/1
    """
    verts, indices = parse_obj_text(obj)
    assert len(indices) == 3
    np.testing.assert_allclose(verts[1, 6:8], [1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(verts[0, 3:6], [0.0, 1.0, 0.0], atol=1e-5)


def test_parse_obj_text_rejects_empty_mesh():
    with pytest.raises(ValueError):
        parse_obj_text("# comment only\n")


def test_uni_tiger_obj_asset_is_valid_and_under_1mb():
    text = build_uni_tiger_obj_text()
    assert len(text.encode("utf-8")) < 1_000_000
    verts, indices = parse_obj_text(text)
    assert len(indices) >= 36
    assert verts.shape[1] == 11


def test_build_box_data_has_24_vertices_and_36_indices():
    verts, indices = build_box_data(1.0, 2.0, 3.0, color=(0.8, 0.2, 0.1))
    assert verts.shape == (24, 11)
    assert len(indices) == 36


def test_parse_mtl_and_layered_usemtl_colors():
    mtl = """
    newmtl skin
    Kd 0.9 0.7 0.6
    newmtl shirt
    Kd 0.2 0.4 0.8
    """
    mats = parse_mtl_text(mtl)
    assert mats["skin"] == pytest.approx((0.9, 0.7, 0.6))
    obj = """
    v 0 0 0
    v 1 0 0
    v 0 1 0
    usemtl skin
    f 1 2 3
    usemtl shirt
    f 1 2 3
    """
    verts, indices = parse_obj_text(obj, materials=mats)
    assert len(indices) == 6
    np.testing.assert_allclose(verts[0, 8:11], [0.9, 0.7, 0.6], atol=1e-5)
    np.testing.assert_allclose(verts[3, 8:11], [0.2, 0.4, 0.8], atol=1e-5)


def test_generated_layered_character_obj_assets_valid_and_under_1mb():
    models_dir = Path("assets/models")
    expected = (
        "player_uni.obj",
        "student_standing.obj",
        "student_seated.obj",
        "student_seated_glasses.obj",
        "keiko_npc.obj",
        "delegate_npc.obj",
    )
    for filename in expected:
        p = models_dir / filename
        assert p.exists(), f"Missing generated character OBJ: {p}"
        assert p.stat().st_size < 1_000_000
        verts, indices = load_obj_file(p, material_overrides={"shirt": (0.1, 0.9, 0.2)})
        assert verts.shape[1] == 11
        assert len(indices) >= 1000
        # Verify at least one vertex received the overridden shirt material layer
        rgb = verts[:, 8:11]
        scale = rgb[:, 1:2] / 0.9
        assert np.any(np.all(np.isclose(rgb, scale * [0.1, 0.9, 0.2], atol=1e-3), axis=1) & (scale[:, 0] > 0.3))


def test_vertex_colors_multiply_material_color():
    from operacion_tigre.engine.mesh import parse_obj_text

    text = "v 0 0 0 0.5 0.5 0.5\nv 1 0 0\nv 0 1 0 0.25 1 1\nusemtl skin\nf 1 2 3\n"
    verts, _ = parse_obj_text(text, materials={"skin": (0.8, 0.6, 0.4)})
    assert verts[0][8:11].tolist() == pytest.approx([0.4, 0.3, 0.2])
    assert verts[1][8:11].tolist() == pytest.approx([0.8, 0.6, 0.4])
    assert verts[2][8:11].tolist() == pytest.approx([0.2, 0.6, 0.4])
