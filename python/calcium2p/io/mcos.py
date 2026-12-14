"""MATLAB class objects (MCOS) stored in a v5 .mat file, decoded without MATLAB.

MATLAB saves objects such as `table` as an opaque reference into the hidden `__function_workspace__`
variable (a MAT stream holding a `FileWrapper__` cell array). scipy returns the reference as a
MatlabOpaque and the workspace as uint8. This module reads that cell array and the object
metadata, so a `table` can be turned into a struct of columns (field = variable name, value = that
column). The pipeline writes tables that way: Python cannot write MATLAB tables.

Layout of the metadata (cell 1 of FileWrapper__, uint8; versions 2 and 4 seen):
  uint32 version, uint32 nNames, uint32 offsets[8], then nNames null-terminated names
  seg1 offsets[0]..[1]  class entries, 4 x uint32 [package name, class name, 0, 0] (entry 0 empty)
  seg2 offsets[1]..[2]  property blocks referenced by object entries (field 4)
  seg3 offsets[2]..[3]  object entries, 6 x uint32 [class, 0, 0, seg2 block, seg4 block, object id]
  seg4 offsets[3]..[4]  property blocks: n, then n x [name index, kind, value], padded to 8 bytes;
                        kind 0 = value is a name index, 1 = value is a cell index (cells[value + 2]),
                        2 = value itself (logical / integer)
The last cell holds, per class, a struct of default property values.
"""
from __future__ import annotations

import io

import numpy as np
from scipy.io.matlab import MatlabOpaque
from scipy.io.matlab._mio5 import MatFile5Reader


class McosWorkspace:
    def __init__(self, fw_bytes):
        buf = b" " * 116 + b"\x00" * 8 + fw_bytes[:4] + fw_bytes[8:]
        r = MatFile5Reader(io.BytesIO(buf), mat_dtype=True, struct_as_record=True, squeeze_me=False,
                           chars_as_strings=True)
        r.initialize_read()
        r.mat_stream.seek(128)
        hdr, _ = r.read_var_header()
        arr = r.read_var_array(hdr, process=True)
        fwrap = arr[0, 0]["MCOS"]
        cells = fwrap[0][2] if isinstance(fwrap, MatlabOpaque) else fwrap
        self.cells = [c for c in np.asarray(cells, dtype=object).ravel(order="F")]
        meta = np.asarray(self.cells[0]).ravel(order="F").astype(np.uint8).tobytes()
        u = np.frombuffer(meta[: (len(meta) // 4) * 4], "<u4")
        self.version = int(u[0])
        n_names = int(u[1])
        offs = [int(v) for v in u[2:10]]
        self.names = [s.decode("utf-8", "replace") for s in meta[40:offs[0]].split(b"\x00")[:n_names]]
        seg = lambda a, b: np.frombuffer(meta[a:b], "<u4") if b > a else np.zeros(0, "<u4")
        cls = seg(offs[0], offs[1]).reshape(-1, 4)
        self.class_names = [self.names[int(c[1]) - 1] if c[1] else "" for c in cls]
        self.objects = seg(offs[2], offs[3]).reshape(-1, 6)
        self.seg2 = self._blocks(seg(offs[1], offs[2]))
        self.seg4 = self._blocks(seg(offs[3], offs[4]))
        defaults = np.asarray(self.cells[-1], dtype=object).ravel(order="F")
        self.defaults = list(defaults)

    @staticmethod
    def _blocks(u):
        """property blocks: block 0 is the 8 zero bytes at the start; then n, n triplets, pad to 8 bytes"""
        out = [[]]
        i = 2 if u.size >= 2 else u.size
        while i < u.size:
            n = int(u[i])
            trip = u[i + 1:i + 1 + 3 * n].reshape(-1, 3)
            out.append([tuple(int(v) for v in t) for t in trip])
            i += 1 + 3 * n
            if i % 2:
                i += 1
        return out

    def properties(self, obj_id):
        """{name: value} of object obj_id (1-based), class defaults first."""
        cls_id, _, _, s2, s4, _ = (int(v) for v in self.objects[obj_id])
        props = {}
        if 0 <= cls_id < len(self.defaults):
            d = self.defaults[cls_id]
            if isinstance(d, np.ndarray) and d.dtype.names and d.size:
                for n in d.dtype.names:
                    props[n] = d.ravel(order="F")[0][n]
        for blocks, k in ((self.seg2, s2), (self.seg4, s4)):
            if k and k < len(blocks):
                for name_i, kind, val in blocks[k]:
                    name = self.names[name_i - 1]
                    if kind == 0:
                        props[name] = self.names[val - 1]
                    elif kind == 1:
                        props[name] = self.cells[val + 2]
                    else:
                        props[name] = np.array([[bool(val)]]) if val in (0, 1) else np.array([[float(val)]])
        return cls_id, props


def _object_ids(opaque_meta):
    m = np.asarray(opaque_meta).ravel(order="F").astype(np.int64)
    if m.size < 4 or m[0] != 0xDD000000:
        raise ValueError("unexpected MCOS object reference")
    nd = int(m[1])
    dims = [int(v) for v in m[2:2 + nd]]
    n = int(np.prod(dims))
    return dims, [int(v) for v in m[2 + nd:2 + nd + n]]


def _cellstr(c):
    out = []
    for v in np.asarray(c, dtype=object).ravel(order="F"):
        v = np.asarray(v)
        out.append("".join(str(x) for x in v.ravel()) if v.size else "")
    return out


class TableStruct(np.ndarray):
    """A decoded MATLAB table, as a 1x1 struct of columns. table_numel = height * width (MATLAB numel of
    the table, used where the original code classifies fields by numel)."""
    table_numel = 1


def table_to_struct(props):
    names = _cellstr(props.get("varnames", np.zeros((1, 0), object)))
    data = list(np.asarray(props.get("data", np.zeros((1, 0), object)), dtype=object).ravel(order="F"))
    nrows = int(np.asarray(props.get("nrows", 0), float).ravel()[0]) if np.size(props.get("nrows", 0)) else 0
    st = np.empty((1, 1), dtype=[(n, object) for n in names]).view(TableStruct)
    for n, v in zip(names, data):
        st[0, 0][n] = v
    st.table_numel = nrows * len(names)
    return st


def generic_to_struct(props):
    st = np.empty((1, 1), dtype=[(n, object) for n in props])
    for n, v in props.items():
        st[0, 0][n] = v
    return st


def convert_opaque(op, ws, log=None):
    """MatlabOpaque -> struct (table: struct of columns; other classes: struct of their properties)."""
    rec = op[0]
    cls = rec["_Class"]
    cls = cls.decode() if isinstance(cls, bytes) else str(cls)
    if ws is None:
        raise ValueError(f"MATLAB object of class {cls} but no __function_workspace__ in the file")
    dims, ids = _object_ids(rec["_ObjectMetadata"])
    if len(ids) != 1:
        raise ValueError(f"arrays of MATLAB objects ({cls}, {dims}) are not supported")
    _, props = ws.properties(ids[0])
    if cls == "table":
        return table_to_struct(props)
    if log:
        log(f"  ! MATLAB object of class {cls} saved as a struct of its properties")
    return generic_to_struct(props)
