# Vesuvius pred_dt

Generate a clipped, signed distance channel from a local 3D surface prediction.
The CPU implementation reads a 48-voxel margin, computes distances to the opposite
class and writes the requested region to a new Zarr array. It runs offline.
The exporter works independently of Lasagna. A separate command supports a
pinned version of the proposed Lasagna CPU pipeline.

## Quick start

Use a local checkout, Python 3.11 and a C++17 compiler named `clang++`.
The self-test needs the Python standard library and the compiler.
For the Zarr exporter, use a Python environment with the following packages.

```sh
python3 -m pip install numpy==2.2.6 zarr==3.1.3 numcodecs==0.16.3
```

The commands below were tested on macOS arm64 with Apple Clang 21.
Run them from the repository root. The self-test builds the shared library
locally and checks 2,456 values against exhaustive nearest-site distances.

```sh
python3 -B -m distance.selftest
python3 -B -m distance.dt_export --help
```

## Generate a region

For the PHerc0211 m7 level 0 example, set INPUT to the local directory containing its .zarray and the required chunks. Set OUT to a new local path outside INPUT.

```sh
python3 -B -m distance.dt_export "$INPUT" "$OUT" --origin 7552 3328 1792 --size 256 256 256 --scale 2
```

Input is C-order ZYX uint8 Zarr v2, fill 0. Foreground means a positive value. All required chunks, including the 48-voxel margin, must exist. The exporter conservatively rejects sparse omissions. Use a stable local copy throughout the operation. The source origin and dimensions must be multiples of the scale. The program writes a standalone, single-level Zarr v2 array. Attributes record the ZYX source origin, scale relative to the prediction array and clipping radius. The reported digest uses tile traversal order.

To check the example in contiguous C order, run the following with the same OUT path. The expected digest of the 128 × 128 × 128 array is 4b0b12c5732be566d41a98645c1f799e12d26690974418534e083ba0147c9718.

```sh
python3 -B -c 'import hashlib,sys,zarr; print(hashlib.sha256(zarr.open_array(sys.argv[1],mode="r")[:].tobytes()).hexdigest())' "$OUT"
```

The example input was `PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0` from [Vesuvius Challenge on AWS](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), accessed 2026-12-31. [Giorgio Angelotti et al., Vesuvius Challenge](https://scrollprize.org/data#how-to-cite), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Processing includes cropping, thresholding, distance transformation and resampling. No scan data is bundled.

## Encoding and integration

Distances are between voxel centers, with no implicit outside class. Rounding the nearest opposite-class distance and clipping to 48 gives d. Foreground is stored as 127 + d, background as 128 − d. Scale 2 selects alternate Z planes and averages complete 2 × 2 XY cells with half-up rounding. For a same-class run, the first other-class site at either end dominates every site beyond it. The implementation evaluates the lower envelope inside the run, retaining the requested span along each completed axis. See the [multilabel EDT background](https://pypi.org/project/edt/).

Optional integration targets [zianyan233, ScrollPrize/villa PR 3122](https://github.com/ScrollPrize/villa/pull/3122), commit 5cda6729010aae62612b038872a23524c76ff016. For work with an authorized checkout, set SOURCE to lasagna/preprocess_cos_omezarr.py and COPY to a new directory. Retain the upstream MIT notice on any modified copy. The upstream file, dependencies and model are supplied separately.

```sh
python3 -B -m distance.dt_install "$SOURCE" "$COPY"
```

Inspect review.diff. The tool creates a separate modified file and the lasagna_distance module. For a local research copy, place both beside the other Lasagna files and make the module importable. Set LASAGNA_FAST_PRED_DT=1 for that process only. Unset it for the original CPU implementation. Other scales, unsupported sizes and missing libraries fall back to the original edt path. The integration test covered the CPU slab and single-level Zarr I/O. GPU inference, complete fits, packed pyramids and downstream image quality remain untested.


## License

The code in this repository is available under the [MIT License](LICENSE).
The example dataset has its own terms. No datasets, third-party source trees
or precompiled libraries are included.
