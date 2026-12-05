# test-only stand-in for h5py: reads pickled nested dicts with the anndata h5ad layout
import pickle
import numpy as np
class Dataset:
    def __init__(s, a, attrs=None): s.a, s.attrs = np.asarray(a), attrs or {}
    def __getitem__(s, k): return s.a[k]
class Group:
    def __init__(s, d, attrs=None):
        s.attrs = attrs or {}
        s.d = {k: (Group(v["__g__"], v.get("__attrs__")) if isinstance(v, dict) and "__g__" in v else Dataset(v)) for k, v in d.items()}
    def __getitem__(s, k): return s.d[k]
    def __contains__(s, k): return k in s.d
    def keys(s): return s.d.keys()
class File(Group):
    def __init__(s, path, mode="r"):
        super().__init__(pickle.load(open(path, "rb")))
    def __enter__(s): return s
    def __exit__(s, *a): return False
