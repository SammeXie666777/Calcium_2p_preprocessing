""".mat files as MATLAB reads and writes them.

load_mat   a v5/v7 file as an ordered dict of variables, values in their MATLAB class (mat_dtype):
           double stays float64 even when MATLAB stored it as uint8 on disk. MATLAB tables are decoded
           into a 1x1 struct of columns (io.mcos).
save_mat   variables (or the fields of a struct, as save -struct) to a compressed v7 file, in order.
Builders   cellrow / cellcol / struct_scalar / struct_array / empty give the MATLAB container shapes;
           a Python str is a char row, a bool a logical, a float a 1x1 double.
v7.3       load_h5 / save_h5 read and write the HDF5 files MATLAB writes with -v7.3 (the _shifts.mat).
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
import scipy.io as sio
from scipy.io.matlab import MatlabOpaque

from .mcos import McosWorkspace, convert_opaque


# ------------------------------------------------------------------------------------------- reading
def is_hdf5(path):
    with open(path, "rb") as f:
        head = f.read(520)
    return head[512:516] == b"\x89HDF" or head[:4] == b"\x89HDF"


def _walk(v, ws, log):
    """replace MATLAB objects (MatlabOpaque) anywhere inside v"""
    if isinstance(v, MatlabOpaque):
        return convert_opaque(v, ws, log)
    if isinstance(v, np.ndarray) and v.dtype.names:
        for idx in np.ndindex(v.shape):
            for n in v.dtype.names:
                x = v[idx][n]
                y = _walk(x, ws, log)
                if y is not x:
                    v[idx][n] = y
        return v
    if isinstance(v, np.ndarray) and v.dtype == object:
        for idx in np.ndindex(v.shape):
            x = v[idx]
            y = _walk(x, ws, log)
            if y is not x:
                v[idx] = y
        return v
    return v


def load_mat(path, variable_names=None, log=None):
    """Variables of a v5/v7 .mat file in file order, MATLAB classes kept; tables -> struct of columns."""
    if is_hdf5(path):
        raise ValueError(f"{path} is a -v7.3 (HDF5) file; use load_h5")
    names = variable_names
    if names is not None:
        names = list(names) + ["__function_workspace__"]
    d = sio.loadmat(path, mat_dtype=True, struct_as_record=True, squeeze_me=False, chars_as_strings=True,
                    variable_names=names)
    ws = None
    fw = d.get("__function_workspace__")
    out = OrderedDict((k, v) for k, v in d.items() if not k.startswith("__"))
    if fw is not None and any(_has_opaque(v) for v in out.values()):
        ws = McosWorkspace(np.asarray(fw).ravel(order="F").astype(np.uint8).tobytes())
    for k in out:
        out[k] = _walk(out[k], ws, log)
    return out


def _has_opaque(v):
    if isinstance(v, MatlabOpaque):
        return True
    if isinstance(v, np.ndarray) and v.dtype.names:
        return any(_has_opaque(v[idx][n]) for idx in np.ndindex(v.shape) for n in v.dtype.names)
    if isinstance(v, np.ndarray) and v.dtype == object:
        return any(_has_opaque(v[idx]) for idx in np.ndindex(v.shape))
    return False


def load_var(path, name):
    """One variable (v5 or v7.3) as loaded by load_mat / load_h5."""
    if is_hdf5(path):
        return load_h5(path, [name])[name]
    return load_mat(path, [name])[name]


def whos(path):
    """[(name, shape, class)] like whos('-file', path)."""
    if is_hdf5(path):
        import h5py
        out = []
        with h5py.File(path, "r") as h:
            for k in h.keys():
                if k.startswith("#"):
                    continue
                d = h[k]
                cls = d.attrs.get("MATLAB_class", b"")
                cls = cls.decode() if isinstance(cls, bytes) else str(cls)
                shape = tuple(reversed(d.shape)) if hasattr(d, "shape") else (1, 1)
                out.append((k, shape, cls))
        return out
    return [(n, tuple(s), c) for n, s, c in sio.whosmat(path) if not n.startswith("__")]


# ------------------------------------------------------------------------------------------- writing
def save_mat(path, variables, atomic=True):
    """save(path, '-struct', 'variables') as MATLAB's default -v7 (compressed), variables in order."""
    d = OrderedDict((str(k), _prep(v)) for k, v in variables.items())
    tmp = path + ".partial.mat" if atomic else path
    sio.savemat(tmp, d, do_compression=True, oned_as="column", long_field_names=True)
    if atomic:
        os.replace(tmp, path)


def _prep(v):
    if v is None:
        return np.zeros((0, 0))
    if isinstance(v, dict):
        return struct_scalar(v)
    if isinstance(v, (bool, np.bool_)):
        return np.array([[bool(v)]])
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return np.array([[float(v)]])
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return cellrow(v)
    return v


def empty(shape=(0, 0)):
    return np.zeros(shape)


def cell(values, shape):
    arr = np.empty(shape, dtype=object)
    flat = list(values)
    if len(flat) != arr.size:
        raise ValueError("cell: wrong number of values")
    for i, idx in enumerate(_fortran_index(shape)):
        arr[idx] = _prep(flat[i])
    return arr


def _fortran_index(shape):
    """indices in MATLAB (column-major) order"""
    return [tuple(int(i) for i in np.unravel_index(k, shape, order="F")) for k in range(int(np.prod(shape)))]


def cellrow(values):
    values = list(values)
    return cell(values, (1, len(values)))


def cellcol(values):
    values = list(values)
    return cell(values, (len(values), 1))


def struct_scalar(fields):
    """1x1 struct with the fields in order"""
    st = np.empty((1, 1), dtype=[(str(k), object) for k in fields])
    for k, v in fields.items():
        st[0, 0][str(k)] = _prep(v)
    return st


def struct_array(records, shape=None, fieldnames=None):
    """struct array from a list of dicts (same fields), shape (1, n) by default; 0 records -> 1x0 / 0x0"""
    records = list(records)
    if fieldnames is None:
        fieldnames = list(records[0].keys()) if records else []
    if shape is None:
        shape = (1, len(records))
    st = np.empty(shape, dtype=[(str(k), object) for k in fieldnames])
    for i, idx in enumerate(_fortran_index(shape)):
        for k in fieldnames:
            st[idx][str(k)] = _prep(records[i][k])
    return st


def col(x, dtype=float):
    """numeric column vector (n x 1)"""
    return np.asarray(x, dtype=dtype).reshape(-1, 1)


def row(x, dtype=float):
    return np.asarray(x, dtype=dtype).reshape(1, -1)


# ------------------------------------------------------------------------------------------- v7.3 (HDF5)
def save_h5(path, variables, atomic=True):
    """MATLAB -v7.3 file (readable by MATLAB load, h5py, mat73). Supports numeric / logical arrays,
    char, dict (struct), list of str (cellstr), list of dicts (struct array), None (empty)."""
    import h5py
    tmp = path + ".partial" if atomic else path
    with h5py.File(tmp, "w", userblock_size=512, libver="earliest") as h:
        refs = h.require_group("#refs#")
        for k, v in variables.items():
            _h5_write(h, str(k), v, refs)
    with open(tmp, "r+b") as f:                      # 512-byte MATLAB user block (h5py leaves it zeroed)
        hdr = b"MATLAB 7.3 MAT-file, Platform: PCWIN64, Created by: calcium2p (Python) HDF5 schema 1.00 ."
        f.write(hdr.ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02" + b"IM" + b"\x00" * (512 - 128))
    if atomic:
        os.replace(tmp, path)


_H5_CLASS = {np.dtype("float64"): "double", np.dtype("float32"): "single", np.dtype("int8"): "int8",
             np.dtype("uint8"): "uint8", np.dtype("int16"): "int16", np.dtype("uint16"): "uint16",
             np.dtype("int32"): "int32", np.dtype("uint32"): "uint32", np.dtype("int64"): "int64",
             np.dtype("uint64"): "uint64"}


def _h5_fieldnames(keys):
    """MATLAB_fields attribute value: vlen array of char arrays (one per field name)"""
    keys = list(keys)
    a = np.empty(len(keys), dtype=object)
    for i, k in enumerate(keys):
        a[i] = np.frombuffer(str(k).encode("ascii"), dtype="S1")
    return a


def _h5_empty(g, name, cls="double", shape=(0, 0)):
    d = g.create_dataset(name, data=np.array(shape, dtype=np.uint64))
    d.attrs["MATLAB_class"] = np.bytes_(cls)
    d.attrs["MATLAB_empty"] = np.uint8(1)
    return d


def _h5_write(g, name, v, refs):
    import h5py
    if v is None:
        _h5_empty(g, name)
        return
    if isinstance(v, dict):
        sg = g.create_group(name)
        sg.attrs["MATLAB_class"] = np.bytes_("struct")
        dt = h5py.vlen_dtype(np.dtype("S1"))
        sg.attrs.create("MATLAB_fields", _h5_fieldnames(v.keys()), dtype=dt)
        for k, x in v.items():
            _h5_write(sg, str(k), x, refs)
        return
    if isinstance(v, str):
        if not v:
            _h5_empty(g, name, "char")
            return
        d = g.create_dataset(name, data=np.frombuffer(v.encode("utf-16-le"), "<u2").reshape(-1, 1))
        d.attrs["MATLAB_class"] = np.bytes_("char")
        d.attrs["MATLAB_int_decode"] = np.int32(2)
        return
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, dict) for x in v):
        # struct array 1 x n: each field a cell-like array of references
        keys = list(v[0].keys())
        sg = g.create_group(name)
        sg.attrs["MATLAB_class"] = np.bytes_("struct")
        dt = h5py.vlen_dtype(np.dtype("S1"))
        sg.attrs.create("MATLAB_fields", _h5_fieldnames(keys), dtype=dt)
        for k in keys:
            rs = []
            for x in v:
                rn = f"r{len(refs)}"
                _h5_write(refs, rn, x[k], refs)
                rs.append(refs[rn].ref)
            sg.create_dataset(k, data=np.array(rs, dtype=h5py.ref_dtype).reshape(-1, 1))
        return
    if isinstance(v, (list, tuple)):
        if not v:
            _h5_empty(g, name, "cell")
            return
        rs = []
        for x in v:
            rn = f"r{len(refs)}"
            _h5_write(refs, rn, x, refs)
            rs.append(refs[rn].ref)
        d = g.create_dataset(name, data=np.array(rs, dtype=h5py.ref_dtype).reshape(-1, 1))
        d.attrs["MATLAB_class"] = np.bytes_("cell")
        return
    if isinstance(v, (bool, np.bool_)):
        v = np.array([[v]])
    if isinstance(v, (int, float, np.integer, np.floating)):
        v = np.array([[float(v)]])
    a = np.asarray(v)
    if a.dtype == bool:
        if a.size == 0:
            _h5_empty(g, name, "logical", a.shape[::-1] if a.ndim else (0, 0))
            return
        d = g.create_dataset(name, data=a.astype(np.uint8).T, compression="gzip", compression_opts=3)
        d.attrs["MATLAB_class"] = np.bytes_("logical")
        d.attrs["MATLAB_int_decode"] = np.int32(1)
        return
    if a.ndim < 2:
        a = a.reshape(1, -1) if a.ndim == 1 else a.reshape(1, 1)
    cls = _H5_CLASS.get(a.dtype)
    if cls is None:
        raise TypeError(f"save_h5: cannot write {name} of dtype {a.dtype}")
    if a.size == 0:
        _h5_empty(g, name, cls, tuple(reversed(a.shape)))
        return
    kw = dict(compression="gzip", compression_opts=3) if a.size > 1000 else {}
    d = g.create_dataset(name, data=a.T, **kw)
    d.attrs["MATLAB_class"] = np.bytes_(cls)


def load_h5(path, names=None):
    """Variables of a -v7.3 file (numeric, char, logical, struct, cell) as numpy / dict / list."""
    import h5py
    out = OrderedDict()
    with h5py.File(path, "r") as h:
        for k in h.keys():
            if k.startswith("#") or (names is not None and k not in names):
                continue
            out[k] = _h5_read(h, h[k])
    return out


def _h5_read(h, d):
    import h5py
    cls = d.attrs.get("MATLAB_class", b"")
    cls = cls.decode() if isinstance(cls, bytes) else str(cls)
    if isinstance(d, h5py.Group):
        # struct array: every field a dataset of references without a MATLAB_class (a cell field has one)
        if len(d) and all(isinstance(d[k], h5py.Dataset) and h5py.check_dtype(ref=d[k].dtype) is not None
                          and "MATLAB_class" not in d[k].attrs for k in d.keys()):
            ks = list(d.keys())
            n = d[ks[0]].size
            return [{k: _h5_read(h, h[d[k][()].ravel()[i]]) for k in ks} for i in range(n)]
        return {k: _h5_read(h, d[k]) for k in d.keys()}
    if d.attrs.get("MATLAB_empty", 0):
        return "" if cls == "char" else ([] if cls == "cell" else np.zeros((0, 0)))
    a = d[()]
    if cls == "cell":
        return [_h5_read(h, h[r]) for r in a.T.ravel()]
    if cls == "char":
        return "".join(chr(c) for c in np.asarray(a).T.ravel())
    a = np.asarray(a).T
    if cls == "logical":
        return a.astype(bool)
    return a
