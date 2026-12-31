"""Export a local aligned pred_dt region from a Zarr v2 surface prediction."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile
from . import snap


def check_paths(source,target):
    src,dst=source.resolve(strict=True),target.resolve()
    if (not src.is_dir() or not dst.parent.is_dir() or dst.exists() or target.is_symlink()
            or src==dst or src in dst.parents):
        raise ValueError('choose a new destination outside the source store')


def layout(shape,origin,size,scale):
    if (scale not in (1,2) or not len(shape)==len(origin)==len(size)==3
            or not all(0<=a<a+n<=b and a%scale==0 and n%scale==0
                       for a,n,b in zip(origin,size,shape))):
        raise ValueError('use an in-bounds ZYX region aligned to scale 1 or 2')
    return tuple(n//scale for n in size)


def downsample(a,scale):
    if scale==1:
        return a
    # Lasagna samples every second Z plane and area-averages complete XY cells.
    z,y,x=a.shape
    sums=a[::2].reshape(z//2,y//2,2,x//2,2).sum(axis=(2,4),dtype='uint16')
    return ((sums+2)//4).astype('uint8')


def export(source,target,origin,size,scale):
    import numpy as np
    import zarr
    check_paths(source,target)
    meta=json.loads((source/'.zarray').read_text())
    sep=meta.get('dimension_separator','.')
    if (meta.get('zarr_format')!=2 or sep not in ('.','/') or meta.get('dtype')!='|u1'
            or meta.get('order')!='C' or meta.get('fill_value')!=0):
        raise ValueError('expected C-order Zarr v2 uint8, fill 0')
    inp=zarr.open_array(source,mode='r',zarr_format=2)
    shape=layout(inp.shape,origin,size,scale)
    axes=[range(max(0,a-48)//c,(min(b,a+n+48)-1)//c+1)
          for a,n,b,c in zip(origin,size,inp.shape,inp.chunks)]
    for key in itertools.product(*axes):
        if not (source/sep.join(map(str,key))).is_file():
            raise ValueError('required chunk absent, cannot infer a zero fill: '+str(key))
    lib=snap.load(Path(__file__).with_name('signed_core.so'))
    tile=128//scale
    def regions():
        for offset in itertools.product(*(range(0,n,tile) for n in shape)):
            end=tuple(min(v+tile,n) for v,n in zip(offset,shape))
            region=tuple(map(slice,offset,end))
            lo=tuple(a+i*scale for a,i in zip(origin,offset))
            hi=tuple(a+i*scale for a,i in zip(origin,end))
            yield region,lo,hi
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'volume'
        out=zarr.create_array(stage,shape=shape,chunks=(64,)*3,dtype='uint8',zarr_format=2,compressors=None)
        out.attrs.update(dict(axes=['z','y','x'],source_origin=list(origin),
                              prediction_scale=scale,radius=48,channel='pred_dt'))
        written=hashlib.sha256()
        for region,lo,hi in regions():
            block=snap.block(lib,inp,lo,hi,scale,4,downsample)
            written.update(block.tobytes())
            out[region]=block
        back=zarr.open_array(stage,mode='r',zarr_format=2)
        read=hashlib.sha256()
        for region,_,_ in regions():
            read.update(back[region].tobytes())
        if written.digest()!=read.digest() or back.nchunks_initialized!=back.nchunks:
            raise ValueError('readback mismatch')
        check_paths(source,target)
        stage.rename(target)
    return dict(output_shape=shape,tiles_sha256=written.hexdigest())


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--origin',nargs=3,type=int,required=True,metavar=('Z','Y','X'))
    p.add_argument('--size',nargs=3,type=int,required=True,metavar=('D','H','W'))
    p.add_argument('--scale',choices=(1,2),type=int,default=2)
    args=p.parse_args()
    print(json.dumps(export(args.source,args.destination,args.origin,args.size,args.scale)))
