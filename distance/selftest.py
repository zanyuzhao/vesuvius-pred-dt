"""Build the native core and compare it to an independent exhaustive reference."""
import itertools
import math
from pathlib import Path
import random
from .snap import build,transform


def main():
    fn=build(Path(__file__).parent)
    rng=random.Random(808)
    checked=0
    for shape in [(7,8,9),(1,1,110)]:
        points=list(itertools.product(*map(range,shape)))
        for p in [0,.03,.5,1]:
            data=bytes(255 if rng.random()<p else 0 for _ in points)
            far,near=([q for q,v in zip(points,data) if bool(v)==c] for c in [True,False])
            def expected(q,fg):
                dist=min((math.dist(q,r) for r in (near if fg else far)),default=48)
                return 127+min(48,round(dist)) if fg else 128-min(48,round(dist))
            test=bytes(expected(q,v) for q,v in zip(points,data))
            if test!=transform(fn,data,shape,(0,0,0),shape):
                raise ValueError('distance mismatch')
            checked+=len(test)
    print('Verified',checked,'values.')


if __name__=='__main__':
    main()
