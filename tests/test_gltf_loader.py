import json
import struct

import numpy as np
import pytest

from operacion_tigre.engine.gltf import parse_glb


def _pad(b: bytes, fill: bytes) -> bytes:
    return b + fill * (-len(b) % 4)


def _build_glb(with_uv1: bool = True, extras: dict | None = None) -> bytes:
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    nrm = np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1))
    uv1 = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)
    chunks = [pos.tobytes(), nrm.tobytes(), uv1.tobytes(), _pad(idx.tobytes(), b"\0")]
    views, offset = [], 0
    for c in chunks:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(c)})
        offset += len(c)
    attrs = {"POSITION": 0, "NORMAL": 1}
    if with_uv1:
        attrs["TEXCOORD_1"] = 2
    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": offset}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "materials": [
            {
                "name": "Wood",
                "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.4, 0.3, 1.0], "roughnessFactor": 0.7, "metallicFactor": 0.0},
                "emissiveFactor": [0.0, 0.0, 0.0],
                "extras": {"pbr_set": "wood_table_001"},
            }
        ],
        "meshes": [{"name": "Desk", "primitives": [{"attributes": attrs, "indices": 3, "material": 0}]}],
        "nodes": [{"mesh": 0, "extras": extras or {}}],
    }
    js = _pad(json.dumps(doc).encode(), b" ")
    blob = b"".join(chunks)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + blob
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def test_parse_glb_builds_extended_vertices():
    prims = parse_glb(_build_glb(extras={"casts_shadow": 0}))
    assert len(prims) == 1
    p = prims[0]
    assert p.vertices.shape == (3, 17)
    np.testing.assert_allclose(p.vertices[:, 3:6], [[0, 0, 1]] * 3)
    np.testing.assert_allclose(p.vertices[:, 8:11], [[0.5, 0.4, 0.3]] * 3)
    np.testing.assert_allclose(p.vertices[:, 15:17], [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    assert p.indices.dtype == np.uint32 and list(p.indices) == [0, 1, 2]
    assert p.material.extras["pbr_set"] == "wood_table_001"
    assert p.material.roughness == pytest.approx(0.7)
    assert p.extras == {"casts_shadow": 0}


def test_parse_glb_missing_attributes_are_zero():
    p = parse_glb(_build_glb(with_uv1=False))[0]
    assert not p.vertices[:, 11:17].any()


@pytest.mark.parametrize("data", [b"", b"glTF" + b"\0" * 16, b"\0" * 64])
def test_parse_glb_rejects_invalid_files(data):
    with pytest.raises(ValueError):
        parse_glb(data)


def test_parse_glb_rejects_truncated_binary():
    data = _build_glb()
    with pytest.raises(ValueError):
        parse_glb(data[:-8])
