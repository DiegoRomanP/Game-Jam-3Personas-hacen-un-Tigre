from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from operacion_tigre.engine.mesh import EXT_STRIDE_FLOATS

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

_COMPONENT_DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


@dataclass(frozen=True)
class GltfMaterial:
    name: str
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 1.0
    roughness: float = 1.0
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    extras: dict = field(default_factory=dict)


@dataclass(frozen=True)
class GltfPrimitive:
    mesh_name: str
    material: GltfMaterial
    vertices: np.ndarray
    indices: np.ndarray
    extras: dict


def _split_chunks(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 20:
        raise ValueError("GLB too short.")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or length > len(data):
        raise ValueError("Not a glTF 2.0 binary file.")
    doc, blob, offset = None, b"", 12
    while offset + 8 <= length:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        body = data[offset + 8 : offset + 8 + chunk_len]
        if len(body) != chunk_len:
            raise ValueError("Truncated GLB chunk.")
        if chunk_type == CHUNK_JSON:
            doc = json.loads(body.decode("utf-8"))
        elif chunk_type == CHUNK_BIN:
            blob = body
        offset += 8 + chunk_len
    if doc is None:
        raise ValueError("GLB has no JSON chunk.")
    return doc, blob


def _read_accessor(doc: dict, blob: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMPONENT_DTYPES[acc["componentType"]])
    width = _TYPE_WIDTH[acc["type"]]
    stride = view.get("byteStride", dtype.itemsize * width)
    if stride != dtype.itemsize * width:
        raise ValueError("Interleaved buffer views are not supported.")
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"] * width
    end = start + count * dtype.itemsize
    if end > len(blob):
        raise ValueError("Accessor exceeds binary chunk.")
    arr = np.frombuffer(blob, dtype=dtype, count=count, offset=start)
    return arr.reshape(-1, width) if width > 1 else arr


def _material(doc: dict, index: int | None) -> GltfMaterial:
    if index is None:
        return GltfMaterial("default")
    mat = doc["materials"][index]
    pbr = mat.get("pbrMetallicRoughness", {})
    return GltfMaterial(
        name=mat.get("name", f"material_{index}"),
        base_color=tuple(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))),
        metallic=float(pbr.get("metallicFactor", 1.0)),
        roughness=float(pbr.get("roughnessFactor", 1.0)),
        emissive=tuple(mat.get("emissiveFactor", (0.0, 0.0, 0.0))),
        extras=mat.get("extras", {}),
    )


def _primitive_vertices(doc: dict, blob: bytes, attrs: dict, color: tuple) -> np.ndarray:
    pos = _read_accessor(doc, blob, attrs["POSITION"])
    n = len(pos)
    out = np.zeros((n, EXT_STRIDE_FLOATS), dtype=np.float32)
    out[:, 0:3] = pos
    out[:, 8:11] = color[:3]
    for key, sl in (("NORMAL", slice(3, 6)), ("TEXCOORD_0", slice(6, 8)), ("TANGENT", slice(11, 15)), ("TEXCOORD_1", slice(15, 17))):
        if key in attrs:
            data = _read_accessor(doc, blob, attrs[key])
            if len(data) != n:
                raise ValueError(f"Attribute {key} count mismatch.")
            out[:, sl] = data
    return out


def parse_glb(data: bytes) -> list[GltfPrimitive]:
    doc, blob = _split_chunks(data)
    node_extras = {n["mesh"]: n.get("extras", {}) for n in doc.get("nodes", []) if "mesh" in n}
    prims: list[GltfPrimitive] = []
    for mesh_index, mesh in enumerate(doc.get("meshes", [])):
        extras = {**mesh.get("extras", {}), **node_extras.get(mesh_index, {})}
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            material = _material(doc, prim.get("material"))
            verts = _primitive_vertices(doc, blob, prim["attributes"], material.base_color)
            if "indices" in prim:
                indices = _read_accessor(doc, blob, prim["indices"]).astype(np.uint32)
            else:
                indices = np.arange(len(verts), dtype=np.uint32)
            if len(indices) and int(indices.max()) >= len(verts):
                raise ValueError("Index out of range.")
            prims.append(GltfPrimitive(mesh.get("name", f"mesh_{mesh_index}"), material, verts, indices, extras))
    if not prims:
        raise ValueError("GLB contains no triangle primitives.")
    return prims


def load_glb(path: str | Path) -> list[GltfPrimitive]:
    return parse_glb(Path(path).read_bytes())
