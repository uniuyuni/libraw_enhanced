# LibRaw Enhanced

Enhanced LibRaw Python wrapper with Apple Silicon Metal GPU acceleration.  
Version **0.17.0**

## License

LibRaw Enhanced is licensed under the GNU General Public License version 3 or
later (GPL-3.0-or-later) in this repository.

This package includes demosaicing code ported from or derived from RawTherapee
AMaZE and X-Trans implementations, which are GPL-3.0 licensed. It also links
against LibRaw, which is available under LGPL-2.1 or CDDL-1.0. See the
repository-level `THIRD_PARTY_NOTICES.md` for attribution details.

## Features

- rawpy-compatible API (`imread`, `postprocess`, context manager)
- Apple Silicon Metal GPU acceleration for demosaicing, defringing, CA correction, detail tone mapping, and more
- Lateral chromatic aberration (CA) correction (LCA2, CPU): per-cell shifts measured on the log-gradient magnitude, fitted with a radial model; a poor fit or a negligible gain leaves the image untouched
- Guided-filter axial CA correction (CPU + Metal GPU via MPS)
- Edge-gated log-ratio defringe — purple/green fringe removal (CPU + Metal GPU, ~3.7× speedup)
- Detail tone mapping (CPU + Metal GPU, ~3.7× speedup on 51 MP)
- Full Bayer (linear, AMaZE) and X-Trans (1-pass, 3-pass) demosaicing on Metal GPU
- Standalone post-processing methods that operate on float32 numpy arrays (detail tone mapping, axial CA cleanup, defringe)
- Exact decode signal metadata via `RawImage.signal_metadata`: effective WB, normalization maximum, saturation threshold, and applied black offsets. Available after a supported decode; `None` before decoding. Positional black tables are flagged rather than flattened. Intended for diagnostics that must not parse rounded log output; image processing is unchanged.

## Installation

```bash
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import libraw_enhanced as lre

with lre.imread('image.CR2') as raw:
    rgb = raw.postprocess(
        use_camera_wb=True,
        output_bps=32,               # keep float32 HDR / superwhite values
        output_color=lre.ColorSpace.Raw,
        gamma=(1.0, 1.0),
        highlight_mode=lre.HighlightMode.Rebuild,
        use_gpu_acceleration=True,   # enable Metal GPU pipeline when available
        defringe=True,               # remove purple fringes
        lateral_ca_correction=True,  # sub-pixel lateral CA registration
    )
```

## Requirements

- Python 3.8+
- LibRaw (system library)
  - macOS: `brew install libraw`
  - Ubuntu/Debian: `sudo apt-get install libraw-dev`
- macOS 12+ with Apple Silicon (M1/M2/M3) for Metal acceleration
- pybind11 ≥ 2.10.0, NumPy ≥ 1.19.0

## API Reference

### `lre.imread(filepath)` / `lre.imread_buffer(buffer)`

Opens a RAW file (or in-memory buffer) and returns a `RawImage` object.  
Use as a context manager to ensure resources are released.

### `RawImage.postprocess(**kwargs) → np.ndarray`

Develops the RAW image and returns an `(H, W, 3)` NumPy array.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `use_camera_wb` | bool | `True` | Use embedded camera white balance |
| `use_auto_wb` | bool | `False` | Automatic white balance |
| `user_wb` | tuple[float,float,float,float] | `None` | Manual WB multipliers (R,G,B,G) |
| `half_size` | bool | `False` | Half-size output for speed |
| `four_color_rgb` | bool | `False` | Separate interpolation for two green channels |
| `output_bps` | int | `16` | Output bit depth (`8`, `16`, or `32`). `32` returns float32 and preserves HDR values above 1.0 |
| `user_flip` | int | `None` | Output rotation, LibRaw flip codes: 0=none, 3=180, 5=90 CCW, 6=90 CW, -1=orientation stored in the file. `None` does not rotate |
| `demosaic_algorithm` | DemosaicAlgorithm | `VNG` | Demosaicing algorithm |
| `dcb_iterations` | int | `0` | DCB interpolation iterations |
| `dcb_enhance` | bool | `False` | DCB color enhancement |
| `green_matching` | bool | `False` | Equalise G1/G2 of Bayer sensors before demosaic (not used in `half_size` or for X-Trans) |
| `fbdd_noise_reduction` | FBDDNoiseReduction | `Off` | FBDD noise reduction level |
| `noise_thr` | float | `None` | Wavelet denoising threshold |
| `median_filter_passes` | int | `0` | Median filter passes |
| `output_color` | ColorSpace | `sRGB` | Output color space |
| `bright` | float | `1.0` | Brightness multiplier |
| `no_auto_bright` | bool | `False` | Disable automatic brightness |
| `auto_bright_thr` | float | `None` | Auto-brightness clip threshold |
| `adjust_maximum_thr` | float | `0.75` | Maximum adjustment threshold |
| `highlight_mode` | HighlightMode | `Clip` | Highlight mode. `Clip` (0) clips at the white level after white balance and before demosaic, like LibRaw; `Unclip` (1) keeps superwhite values; `Blend` (2) is not implemented and raises an error. `Rebuild` (3) reconstructs highlights. 4 and above are accepted for rawpy compatibility, behave like 3 and emit a `UserWarning` once per process (the 4–6 tone-map / micro-contrast stages were removed in 0.16.0) |
| `output_tonemap` | bool | `True` | Highlight shoulder for 8/16-bit output of `Rebuild` (see [HDR / clipping notes](#hdr--clipping-notes)). Never changes `output_bps=32` |
| `exp_shift` | float | `1.0` | Exposure shift in linear scale (0.25–8.0) |
| `exp_preserve_highlights` | float | `0.0` | Highlight preservation (0.0–1.0) |
| `gamma` | tuple[float,float] | `(0.0, 0.0)` | Gamma curve (power, slope) |
| `no_auto_scale` | bool | `False` | Disable automatic scaling |
| `chromatic_aberration` | tuple[float,float] | `None` | Legacy RAW-space radial (R_scale, B_scale); prefer `lateral_ca_correction` |
| `user_black` | int | `None` | Custom black level |
| `user_sat` | int | `None` | Custom saturation level |
| `bad_pixels_path` | str | `None` | Path to bad-pixel correction file |
| `use_gpu_acceleration` | bool | `False` | Enable Metal GPU pipeline (Apple Silicon) |
| `preprocess` | bool | `False` | Stop before demosaic and return Bayer data |
| **Defringe** | | | |
| `defringe` | bool | `False` | Enable chroma-suppression fringe removal |
| `defringe_radius` | float | `10.0` | Gaussian blur radius for fringe detection (px) |
| `defringe_strength` | float | `10.0` | Correction strength / detection sensitivity |
| `defringe_green` | bool | `False` | Also correct green fringes. More conservative than before, but still best kept off unless needed |
| `defringe_green_strength` | float | `0.3` | Green fringe correction strength |
| **Lateral CA** | | | |
| `lateral_ca_correction` | bool | `False` | LCA2 lateral CA correction (post-demosaic). Shifts are estimated right after highlight reconstruction; clipped pixels are excluded. A "failed" fit or a "skipped" (gain < 0.05 px) correction leaves the image bit-identical to the uncorrected one |
| `return_highlight_mask` | bool | `False` | Keep the highlight soft mask (`highlight_mode >= 3`) and expose it as `raw.highlight_mask` |
| `axial_ca_correction` | bool | `False` | Guided-filter axial CA cleanup (runs after lateral CA) |
| `axial_ca_radius` | int | `6` | Guided filter radius |
| `axial_ca_epsilon` | float | `1e-4` | Guided filter regularisation |
| `axial_ca_strength` | float | `0.3` | Axial CA correction strength |

### Extras of the last `postprocess()` call

Read-only properties, reset on every `postprocess()`:

| Property | Value |
|----------|-------|
| `raw.color_matrix_prophoto` | `(3, 4)` float32 camera RGB -> ProPhoto matrix (4th column = additive offset); exactly what `output_color=ProPhotoRGB` applies |
| `raw.highlight_mask` | `(H, W)` float32 highlight soft mask, or `None` (needs `return_highlight_mask=True`; unavailable for rotated Fuji SuperCCD output) |
| `raw.chroma_reference_level` | float fixed reference level the decode used for axial CA cleanup / defringe (sensor saturation level), or `None` when neither ran |
| `raw.lateral_ca_field` | dict `map_w`, `map_h`, `clamp_shift`, `dx_r`, `dy_r`, `dx_b`, `dy_b` (arrays `(map_h, map_w)` float32, pixels), plus the LCA2 `status` (`ok` / `skipped` / `failed`), `reason` and diagnostics (see the docstring), or `None` when lateral CA did not run |

### Standalone methods

These operate on an already-processed `(H, W, 3) float32` NumPy array. Linear HDR values above `1.0` are allowed:

```python
with lre.imread('image.CR2') as raw:
    rgb = raw.postprocess(use_camera_wb=True)

    # Detail tone mapping (ACES-based local contrast; module function)
    tonemapped = lre.detail_preserving_tonemap(rgb)

    # Axial CA cleanup (same code path as the decode stage; returns a new array).
    # Defaults equal the decoder's axial_ca_radius / epsilon / strength.
    cleaned = raw.ca_axial_cleanup(rgb, radius=6, epsilon=1e-4, strength=0.3)

    # Defringe (also available standalone).  Every parameter the decoder uses can be
    # passed; the defaults equal the decoder's defringe_* defaults except defringe_green.
    defringed = raw.defringe(
        cleaned, radius=10.0, strength=10.0, defringe_green=False,
        edge_threshold=0.1, chroma_threshold=0.15, green_strength=0.3,
    )
    # color_matrix=M (3x3, or 3x4 with an added fourth column) applies a matrix to the
    # result in place, e.g. raw.color_matrix_prophoto; same formula (same operation order) as
    # out @ M[:, :3].T + M[:, 3].

    # Fixed normalisation references (standalone only; the decode stage keeps the defaults).
    # By default both stages normalise by statistics of the image itself (global max G,
    # global max Sobel edge, and defringe's scene-wide highlight gate), so one bright
    # pixel changes the result everywhere and dark frames get no defringe.  A caller that
    # knows the sensor's saturation level can pass fixed references instead:
    #   reference_level > 0  replaces max(G) in ca_axial_cleanup and defringe; in defringe it
    #                        also keeps the scene highlight gate open (local conditions stay)
    #   edge_reference  > 0  replaces the global max Sobel edge in defringe (the edge is measured
    #                        on sqrt(G / reference_level), so the two belong together)
    # Values <= 0 (default) give exactly the previous standalone behaviour.
    # The decode stage itself ALWAYS uses fixed references (never the image's own max):
    # reference_level = sensor saturation level max(1, 1/threshold) (read it back with
    # raw.chroma_reference_level after postprocess(), or compute it with
    # raw.highlight_stage_saturation_level()), edge_reference = 2.169
    # (kDefringeEdgeReference), and the scene highlight gate is off.
    cleaned = raw.ca_axial_cleanup(rgb, reference_level=1.4)
    defringed = raw.defringe(cleaned, reference_level=1.4, edge_reference=0.9)
```

### HDR / clipping notes

- `output_bps=32` returns float32 without the final integer-output clamp, so HDR/superwhite values can remain above `1.0`.
- `output_bps=8` and `output_bps=16` are clamped to `[0, 1]` at the end of the pipeline before integer conversion.
- With `highlight_mode >= Rebuild` and 8/16-bit output, a local highlight shoulder runs in linear light before gamma (`output_tonemap=True`): pixels up to 0.6 (in an area up to 0.6) are unchanged, a flat white becomes 0.95 and nothing exceeds 1, keeping local detail in the highlights. It is a per-pixel gain on the largest channel, so channel ratios are kept. `output_tonemap=False` gives plain clipping. See `docs/highlight-recovery/output_tonemap_design.md`.
- `output_color=ColorSpace.Raw` skips color-space matrix conversion. Use it when you want camera/linear RGB for analysis or your own downstream transform.
- `gamma=(1.0, 1.0)` disables output gamma correction. This is the usual choice for linear HDR workflows.

### CA and defringe guidance

Start with `defringe=True` and `defringe_green=False`. Enable `lateral_ca_correction` only when lateral color shifts are visible, and use `defringe_green=True` only for clear green fringes. Running every correction at once can hide the source of artifacts, especially on fine texture.

Defringe pulls a detected pixel towards the colour expected at its own brightness: the colours on the two sides of the luminance edge are read 5 px (at most `radius`) away along the edge normal (linear 3x3 means), the pixel's G fixes where it sits between them (`a = (G - Ga) / (Gb - Ga)`), and the expected colour is the linear mix `(1 - a) A + a B`. A pixel whose log R/G, log B/G is already within 0.04 of that colour (a genuine blurred coloured edge such as a pink petal against white) is left alone; a fringe, which is not a mix of the two sides, moves towards it. Where brightness cannot place the pixel (the two sides are about equally bright: thin lines, flat areas) the expected colour is the mean of the two sides. The move only ever reduces R, B (purple) or G (green), is never stronger than the previous target (blurred ratio capped at G), and never adds saturation. Since 0.14.1 genuine pink / purple objects are no longer turned grey. Detection (where and how strongly) is unchanged. See `docs/chroma-correction-v2-design.md` section 10 of the ShadeWave repository.

### Platform detection

```python
lre.is_apple_silicon()   # True on M1/M2/M3
lre.is_metal_available() # True when Metal GPU pipeline is usable
lre.get_platform_info()  # dict with OS, CPU, Python version details
lre.get_version_info()   # package + core version strings
```

## Metal GPU Acceleration

On Apple Silicon, enabling `use_gpu_acceleration=True` routes the following pipeline stages to Metal compute kernels:

| Stage | Metal kernel | Notes |
|-------|-------------|-------|
| White balance | `apply_white_balance_bayer` / `_xtrans` | |
| Demosaicing – Bayer linear | `demosaic_bayer_linear` | |
| Demosaicing – Bayer AMaZE | `demosaic_bayer_amaze` | Multi-pass |
| Demosaicing – X-Trans 1-pass | `demosaic_xtrans_1pass` | |
| Demosaicing – X-Trans 3-pass | `demosaic_xtrans_3pass` | |
| Detail tone mapping | `detail_tonemap` | ~3.7× vs CPU |
| Defringe | `defringe` | ~3.7× vs CPU |
| Axial CA (guided filter) | MPS ImageBox + `axial_ca` | |
| Color space conversion | `convert_color_space` | |
| Gamma correction | `gamma_correct` | |

Lateral CA correction (estimation and application) runs on CPU, parallelised with OpenMP.

## ICC Profiles

ICC profiles are not included in this repository. Download them from Google Drive and place them in the `icc/` directory:

[Download ICC profiles](https://drive.google.com/drive/folders/1dWrL7ciw5DWlk9zFEBf63Gz9uKsWjJ_W)

```
icc/
├── sRGB IEC61966-2.1.icc
├── Adobe RGB (1998).icc
├── Display P3.icc
├── ACEScg.icc
├── ACES2065-1.icc
├── ITU-R BT.709.icc
├── ITU-R BT.2020.icc
├── ProPhoto RGB.icc
├── WideGamut RGB.icc
└── XYZD65.icc
```

## Development

```bash
# Build and install in editable mode
pip install -e ".[dev]"

# Run tests
pytest tests/ -v
pytest tests/ -m "not slow" -v       # skip slow tests
pytest tests/ -m metal -v            # Metal-specific tests

# Code quality
black libraw_enhanced/ tests/
flake8 libraw_enhanced/ tests/
mypy libraw_enhanced/

# Clean rebuild
pip uninstall libraw_enhanced
rm -rf build/ *.so libraw_enhanced/_core.*
pip install -e ".[dev]"
```

Set `LIBRAW_ENHANCED_DEBUG=1` for verbose initialisation output.

## Pixi を使わないセットアップ

このリポジトリには `pixi` を使った開発環境定義（`pixi.toml`）がありますが、`pixi` を使わずに同等の環境を再構築するために、リポジトリルートに `setup.sh` を用意しています。

使い方:

```bash
./setup.sh
```

このスクリプトは以下を行います:
- `.pixi/libraw-install` に LibRaw をビルド・インストール（`external/LibRaw-master` が存在する場合）
- 仮想環境を `.venv` に作成し、`pip install -e "[dev]"` を実行
- 環境変数 `LIBRAW_LOCAL_PREFIX` を `.pixi/libraw-install` に設定してセットアップ

ビルドに必要なシステム依存（`cmake`, `make`, `pkg-config`, `libomp` など）は自動でインストールしません。macOS では `brew install libomp cmake pkg-config` を推奨します。
