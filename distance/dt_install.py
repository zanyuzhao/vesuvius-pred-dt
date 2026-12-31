"""Create an opt-in private copy of the reviewed Lasagna file. Never edit the input."""
import difflib
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

UPSTREAM='cb86f733816e68406a4296f9e6f55238111b4e74f0e30e1eb1dd578dd0a48088'
ANCHOR='\t# Signed distance: positive inside. Split the two central codes (127/128).'
HOOK='''\tif os.environ.get("LASAGNA_FAST_PRED_DT") == "1":
\t\ttry:
\t\t\tfrom lasagna_distance.dt_adapter import try_core
\t\texcept ModuleNotFoundError as exc:
\t\t\tif exc.name not in ("lasagna_distance", "lasagna_distance.dt_adapter"):
\t\t\t\traise
\t\telse:
\t\t\tencoded = try_core(mask, core, scale, threads)
\t\t\tif encoded is not None:
\t\t\t\treturn _downsample_pred_dt(encoded, scale)

'''


def edited_source(source):
    if hashlib.sha256(source).hexdigest()!=UPSTREAM:
        raise ValueError('unknown upstream file, expected villa PR 3122 at 5cda6729')
    text=source.decode()
    if text.count(ANCHOR)!=1:
        raise ValueError('ambiguous hook location')
    return text.replace(ANCHOR,HOOK+ANCHOR)


def install(original,target):
    from .snap import build
    source=original.read_bytes()
    changed=edited_source(source)
    compile(changed,'preprocess_cos_omezarr.py','exec')
    if target.exists():
        raise FileExistsError(target)
    here=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'output'
        package=stage/'lasagna_distance'
        package.mkdir(parents=True)
        (package/'__init__.py').touch()
        for name in ['dt_adapter.py','snap.py','snap.cpp']:
            shutil.copyfile(here/name,package/name)
        (stage/'preprocess_cos_omezarr.py').write_text(changed)
        diff=difflib.unified_diff(source.decode().splitlines(True),changed.splitlines(True),
                                  'a/lasagna/preprocess_cos_omezarr.py','b/lasagna/preprocess_cos_omezarr.py')
        (stage/'review.diff').write_text(''.join(diff))
        build(package)
        stage.rename(target)


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('supply a pinned input file and a new output directory')
    os.umask(0o077)
    install(Path(sys.argv[1]),Path(sys.argv[2]))
