"""Local CPU block for Lasagna pred_dt. No writes to source data."""
import ctypes as C
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def build(directory):
    name = Path(directory)/'signed_core.so'
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        out = Path(tmp)/name.name
        subprocess.run(['clang++','-std=c++17','-O3','-pthread','-fPIC',
                        '-dynamiclib' if sys.platform=='darwin' else '-shared',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(out)],check=True)
        out.replace(name)
    return load(name)


def load(path):
    fun = C.CDLL(str(Path(path).resolve())).signed_core
    fun.argtypes = [C.c_char_p, C.c_void_p]+[C.c_int]*10
    fun.restype = C.c_int
    return fun


def transform(lib,data,shape,low,high,threads=4):
    if (not len(shape)==len(low)==len(high)==3 or not isinstance(data,bytes)
            or any(type(v) is not int for v in (*shape,*low,*high,threads))
            or not 1<=threads<=4 or len(data)!=math.prod(shape)
            or not all(0<=a<b<=n<=512 for n,a,b in zip(shape,low,high))
            or len(data)>32*1024**2):
        raise ValueError('invalid input layout or CPU limit')
    size=math.prod(b-a for a,b in zip(low,high))
    output=C.create_string_buffer(size)
    if lib(data,output,*shape,*low,*high,threads):
        raise RuntimeError('failed to compute distances')
    return output.raw


def block(lib, pred, start, stop, scale, threads, downsample):
    """Use the caller's existing downsample operation, e.g. _downsample_pred_dt."""
    import numpy as np
    if (scale not in (1,2) or not len(start)==len(stop)==len(pred.shape)==3
            or not all(0<=a<b<=n and b-a<=128 for a,b,n in zip(start,stop,pred.shape))):
        raise ValueError('expected a bounded CPU prediction tile')
    lo=tuple(max(0,a-48) for a in start)
    window=tuple(slice(l,min(n,b+48)) for l,n,b in zip(lo,pred.shape,stop))
    mask=pred[window]>0
    shape=tuple(b-a for a,b in zip(start,stop))
    if mask.shape!=tuple(s.stop-s.start for s in window):
        raise ValueError('incomplete read')
    fg=mask.any()
    if not fg or mask.all():
        return np.full(tuple((s+scale-1)//scale for s in shape),175 if fg else 80,dtype=np.uint8)
    raw=transform(lib,mask.tobytes(),mask.shape,tuple(a-l for a,l in zip(start,lo)),
                  tuple(b-l for b,l in zip(stop,lo)),threads)
    return downsample(np.frombuffer(raw,dtype=np.uint8).reshape(shape),scale)
