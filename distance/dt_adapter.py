"""Optional native core for Lasagna CPU prediction tiles, after input validation."""
from functools import lru_cache
from pathlib import Path
import warnings

from . import snap


@lru_cache(maxsize=1)
def native():
    try:
        return snap.load(Path(__file__).with_name('signed_core.so'))
    except (OSError,AttributeError):
        return None


def try_core(mask,core,scale,threads):
    """None requests the original implementation on the already-read mask."""
    if scale not in (1,2) or not 1<=threads<=4 or len(core)!=3:
        return None
    low=tuple(int(s.start) for s in core)
    high=tuple(int(s.stop) for s in core)
    shape=tuple(b-a for a,b in zip(low,high))
    if not all(1<=n<=128 for n in shape):
        return None
    lib=native()
    if lib is None:
        return None
    import numpy as np
    if (mask.dtype!=np.bool_ or mask.ndim!=3 or not all(
            0<=a<b<=n<=224 for a,b,n in zip(low,high,mask.shape))):
        return None
    try:
        raw=snap.transform(lib,mask.tobytes(),mask.shape,low,high,int(threads))
    except (RuntimeError,MemoryError) as exc:
        warnings.warn(f'CPU distance core unavailable ({exc}), falling back to edt',RuntimeWarning)
        return None
    return np.frombuffer(raw,dtype=np.uint8).reshape(shape)
