# miniwasi

Vectorised WASI-type bio-optical model for deep water (SIOPs from the WASI7 database files
plus CYANO_PC) with a batched, bounded Levenberg-Marquardt inversion using the analytic
Jacobian, an `ImageProcessor` that inverts ENVI images with it, and a
`BatchImageProcessor` that processes whole folders of images in parallel.

## Install

Clone the repository and, from its folder, in your (conda) environment:

```
pip install -e .
```

`-e` (editable) means changes to the code in `miniwasi/` take effect without reinstalling.
Dependencies: numpy, spectral, joblib, tqdm. For `ImageProcessor.plot_results` also matplotlib
(`pip install -e .[plot]`).

## Use

All arguments are listed in [Arguments](#arguments) below and in the docstrings
(e.g. `help(ImageProcessor)`).

### Model: forward and inversion of spectra

```python
import numpy as np
from miniwasi import MiniWasi

# Sentinel-3 OLCI bands 1-10 [nm]
wl = np.array([400, 412.5, 442.5, 490, 510, 560, 620, 665, 681.25, 708.75])
fwhm = np.array([15, 10, 10, 10, 10, 10, 10, 10, 7.5, 10])
model = MiniWasi(wavelengths=wl, FWHMs=fwhm, sza=41.3, vza=5, T=16.2)

# forward model: scalars -> R_rs of shape (L,), arrays of shape (N,) -> (N, L)
rrs = model.forward(C_x=1.0, C_y=0.2, C_3=4.0)

# inversion of one spectrum (floats in the result) or many spectra (N, L) (arrays of shape (N,));
# weights: 1 = fitted band, 0 = ignored (here 442.5-665 nm)
w = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
r = model.invert(rrs, weights=w, vary={"C_x": True, "C_y": True, "C_3": True},
                 init={"C_x": 0.5, "C_y": 0.1, "C_3": 1.0})
r["params"], r["stderr"], r["residual"], r["success"]

# many in-situ spectra, each with its own geometry and temperature (arrays of shape (N,))
model.set_conditions(sza=sza_arr, vza=vza_arr, T=T_arr)
rs = model.invert(rrs_insitu, weights=w, vary=..., init=...)
```

After `forward()` (or `model.forward(**r["params"])`), the IOP spectra are available as
attributes: `a`, `a_cdom`, `a_nap`, `a_phy`, `bb`, `bb_nap`, `bb_phy`.

### One ENVI image

```python
from miniwasi import ImageProcessor

if __name__ == "__main__":
    p = ImageProcessor("S3A_20210906T095043.bsq", "fitted/S3A_20210906T095043.bsq",
                       weights=[0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
                       vary={"C_x": True, "C_y": True, "C_3": True, "C_5": True},
                       init={"C_x": 1, "C_y": 0.1, "C_3": 5, "C_5": 5},
                       output_wcs=["C_x", "C_y", "C_3", "C_5"],
                       T=12, resampling="bandresampler")     # any MiniWasi argument
    p.run()
    p.plot_results(out_path="fitted/S3A_20210906T095043.png")
```

The input is an ENVI image of R_rs [1/sr] (BSQ, BIL or BIP) with its `.hdr`; the output is always
written as BSQ. Pixels with NaN, -9999 or all zeros are skipped. Band centres, widths and angles
that are given as arguments win over the header (`wavelength`, `fwhm`, `sza`, `vza`), e.g.
`sza=0, vza=0` for reflectances normalised to zenith sun and nadir view, such as POLYMER's.
Values that are not given are read from the header; without any `fwhm`, half the distance to the
neighbouring bands is used, and without any angles 30° and 0°, each with a warning.

### Many images

```python
from miniwasi import BatchImageProcessor

if __name__ == "__main__":
    BatchImageProcessor(
        "images", "fitted",
        weights=w, vary=..., init=..., output_wcs=[...],   # as ImageProcessor
        T=12,                               # any MiniWasi argument; T, sza, vza: also {image: value}
        sza=0, vza=0,                       # e.g. for POLYMER R_rs (normalised to zenith sun and nadir view)
        n_workers=8, chunk=25,
    ).run()
```

Images are processed in parallel, each on one core, with one model per chunk of images (SIOPs
resampled once per chunk and band setup). Images whose output exists are skipped, so an
interrupted run can be resumed. Images with different band setups can be mixed if `weights=None`.

On Windows, scripts that run in parallel (`n_jobs != 1` in `ImageProcessor`, `n_workers > 1` in
`BatchImageProcessor`) need an `if __name__ == "__main__":` guard.

## Arguments

Symbols as in the miniwasi paper (Eqs. 1–6) and in WASI (Gege 2014).

### Fit parameters

Arguments of `forward()` and keys of `vary`, `init`, `bounds` and of the results (µg/L = mg m⁻³, mg/L = g m⁻³).

| Name | Symbol | Unit | Default bounds | Description |
|---|---|---|---|---|
| `C_0` … `C_6` | $`C_i`$ | µg/L | 0 – 50 | Phytoplankton classes: 0 Lake Constance mixture, 1 cryptophytes, 2 PE-rich cyanobacteria, 3 diatoms, 4 dinoflagellates, 5 green algae, 6 PC-rich cyanobacteria (files in `miniwasi/resampling.py`) |
| `C_x` | $`C_X`$ | mg/L | 0 – 100 | Non-algal particles (NAP) type X: spectrally flat backscattering |
| `C_mie` | $`C_{Mie}`$ | mg/L | 0 – 100 | NAP type Mie: backscattering $`\propto (\lambda/500)^n`$ |
| `C_y` | $`C_y`$ | m⁻¹ | 0 – 10 | CDOM absorption at 440 nm |

Total phytoplankton $`C_{phy} = \sum_i C_i`$ (`C_phy`) is not a fit parameter but the sum of the
classes (fixed ones at their `init` value). The image processors always write it as a band, and
`stderr` includes its standard error (as well as that of `C_nap` = `C_x` + `C_mie`).

### `MiniWasi`

**Bands**

| Argument | Symbol | Default | Unit | Description |
|---|---|---|---|---|
| `wavelengths` | $`\lambda`$ | 400, 401, …, 900 | nm | Band centres |
| `FWHMs` | – | 1 | nm | Band widths: one number, one per band, or `None` (half the distance to the neighbouring bands) |
| `resampling` | – | `"bandresampler"` | – | Resampling of the database spectra to the bands: `"bandresampler"` (`spectral.BandResampler`, as earlier miniwasi versions) or `"wasi"` (Gaussian band response, as WASI 7) |

**Observation conditions** — a number, or one value per spectrum (array of shape (N,)); can be
changed later with `set_conditions(T=..., sza=..., vza=...)`.

| Argument | Symbol | Default | Unit | Description |
|---|---|---|---|---|
| `T` | $`T`$ | 20 | °C | Water temperature: $`a_w(\lambda,T) = a_w(\lambda,T_0) + (T - T_0)\,\partial a_w/\partial T`$ with $`T_0`$ = 20 °C |
| `sza` | $`\theta_s`$ | 30 | ° | Sun zenith angle (in air) |
| `vza` | $`\theta_v`$ | 0 | ° | Viewing zenith angle (in air; 0 is used as 0.0001°) |

**Model constants** (Table 3 of the paper; WASI defaults, SIOPs representative of Lake Constance)

| Argument | Symbol | Default | Unit | Description |
|---|---|---|---|---|
| `s_cdom` | $`S_{CDOM}`$ | 0.014 | nm⁻¹ | Spectral slope of CDOM absorption, $`a^n_{CDOM}(\lambda) = \exp[-S_{CDOM}(\lambda - 440)]`$ |
| `a_cdom_norm_from_file` | $`a^n_{CDOM}(\lambda)`$ | `False` | – | `True`: normalised CDOM absorption from the database file `Y_Gauss.aN` instead of the exponential (`s_cdom` then unused) |
| `a_nap_spec_440nm` | $`a^*_{NAP}(440)`$ | 0.041 | m² g⁻¹ | Specific absorption of NAP (both types) at 440 nm |
| `s_nap` | $`S_{NAP}`$ | 0.011 | nm⁻¹ | Spectral slope of NAP absorption |
| `bb_phy_spec` | $`b^*_{b,phy}(526)`$ | 0.001 | m² mg⁻¹ | Specific backscattering of phytoplankton at 526 nm (all classes; shape from `Phyto.bN`) |
| `bb_nap_spec` | $`b^*_{b,X}`$ | 0.0086 | m² g⁻¹ | Specific backscattering of NAP type X |
| `bb_mie_spec` | $`b^*_{b,Mie}(500)`$ | 0.0042 | m² g⁻¹ | Specific backscattering of NAP type Mie at 500 nm |
| `n` | $`n`$ | −1 | – | Ångström exponent of NAP type Mie |
| `b` | $`b`$ | 0.00111 | m⁻¹ | Backscattering of pure water at 500 nm, $`b_{b,w}(\lambda) = b\,(\lambda/500)^{-4.32}`$ (freshwater) |
| `nw` | $`n_w`$ | 1.33 | – | Refractive index of water (in-water angles and $`\xi`$) |
| `sigma` | $`\sigma`$ | 0.03 | – | Reflection factor for downwelling irradiance |
| `sigma_Lu` | $`\sigma_L^-`$ | 0.02 | – | Reflection factor for upwelling radiance: a number (or one per spectrum), or `"fresnel"` (Fresnel reflectance at $`\theta_v`$) |
| `Q` | $`Q`$ | 5 | sr | Anisotropy factor of the upwelling light field, $`E_u^-/L_u^-`$ |
| `rho_u` | $`\rho_u`$ | 0.54 | – | Reflection factor for upwelling irradiance, $`R_{rs} = \xi\,r_{rs}^- / (1 - \rho_u Q\,r_{rs}^-)`$ |

### `MiniWasi.invert`

| Argument | Symbol | Default | Description |
|---|---|---|---|
| `Rrs_measured` | $`R_{rs}^{meas}(\lambda_i)`$ | – | One spectrum (L,) or many spectra (N, L) [sr⁻¹] |
| `weights` | $`w_i`$ | all 1 | Band weights (normalised to mean 1); 0 = band left out of the fit |
| `vary` | – | – (required) | Parameters to fit, e.g. `{"C_x": True, "C_y": True, "C_3": True}`; all others are held at `init` |
| `init` | $`x_0`$ | all 0 | Start values (and values of the fixed parameters) |
| `bounds` | – | see [Fit parameters](#fit-parameters) | `{name: (lower, upper)}`; given entries replace the defaults |
| `max_iter` | – | 200 | Maximum number of iterations per spectrum |
| `tol` | – | 1e-12 | Converged when the cost decreases by less than `tol` × cost |
| `n_jobs` | – | 1 | Processes (-1 = all cores) |
| `block_size` | – | 2000 | Spectra fitted together as one block (memory vs. speed) |
| `progress` | – | `True` | tqdm progress bar over the blocks (only with more than one block) |

Returns a dict with `params` (all 10 parameters), `stderr` (fitted parameters, `C_phy`, `C_nap`),
`residual` ($`\sqrt{\overline{w_i\,r_i^2}}`$, the same as the residual band of `ImageProcessor`),
`success` and `n_iter`: floats for one spectrum, arrays of shape (N,) for many.

### `ImageProcessor`

`ImageProcessor(img_path, out_path, **arguments)`; everything except the two paths is a keyword argument.

| Argument | Default | Description |
|---|---|---|
| `img_path` | – | Input ENVI image (`.bsq`, `.bil` or `.bip`; interleave from the header) with `.hdr` next to it |
| `out_path` | – | Output image; always ENVI BSQ (extension set to `.bsq`) |
| `wavelengths`, `FWHMs` | `None` | Band centres / widths [nm]; given values win over the header (`wavelength`, `fwhm`). No `fwhm` anywhere: half the distance to the neighbouring bands (warning) |
| `sza`, `vza` | `None` | Sun zenith / viewing angle [°]; given values win over the header (`sza`, `vza`). Neither: 30° / 0° (warning) |
| `weights`, `max_iter`, `tol`, `block_size`, `n_jobs`, `progress` | `None`, 200, 1e-12, 2000, 1, `True` | As in `MiniWasi.invert` |
| `vary` | `{"C_0": True, "C_x": True, "C_y": True}` | As in `MiniWasi.invert`; a given dict replaces the default |
| `init` | `{"C_0": 3, "C_x": 1, "C_y": 0.1}` | As in `MiniWasi.invert`; a given dict replaces the default |
| `bounds` | `None` | As in `MiniWasi.invert` (default bounds: see [Fit parameters](#fit-parameters)) |
| `output_wcs` | `["C_0", "C_x", "C_y"]` | Concentrations written as bands, in the given order |
| `output_iops` | `None` | IOP spectra written as bands `<iop>_<wavelength>`: any of `"a"`, `"a_cdom"`, `"a_nap"`, `"a_phy"`, `"bb"`, `"bb_nap"`, `"bb_phy"` |
| `output_stderr` | `None` | Standard errors written as bands `stderr_<name>`: any fitted parameter, `"C_phy"` or `"C_nap"`; NaN where not fitted, on a bound or without degrees of freedom |
| `verbose` | `True` | Print a line at the start and end of `run()` |
| `model` | `None` | Existing `MiniWasi` to use (skips resampling the SIOPs); its wavelengths must match the image, and only `T`, `sza`, `vza` can then be given |
| `**model_kwargs` | – | Any other `MiniWasi` argument (`T`, `resampling`, `bb_phy_spec`, `sigma_Lu`, …); unknown names raise an error |

Output bands, in this order: `output_wcs`, `C_phy`, `stderr_<name>`, IOP spectra, `residual`,
`relative_residual` (residual / mean R_rs over the fitted bands; e.g. keep pixels ≤ 0.2). The output
header also records the processing information: miniwasi version, `siop resampling`, the bands
and angles used and where they came from (`band source`, `angle source`), processing times, and
the number of valid, failed and not converged pixels.

`run()` returns the result cube (lines, samples, bands); `plot_results(out_path=None, show=True)`
maps the `output_wcs` bands.

### `BatchImageProcessor`

`BatchImageProcessor(in_dir, out_dir, **arguments).run()`

| Argument | Default | Description |
|---|---|---|
| `in_dir` | – | Folder with the input ENVI images (`.bsq`, `.bil`, `.bip`, each with a `.hdr`) |
| `out_dir` | – | Output folder (created if needed): one `<image>.bsq`/`.hdr` per image and `batch_summary.csv` |
| `wavelengths`, `FWHMs` | `None` | For all images; as in `ImageProcessor` (without them, each image uses its header) |
| `weights`, `vary`, `init`, `bounds`, `max_iter`, `tol`, `output_wcs`, `output_iops`, `output_stderr` | as `ImageProcessor` | As in `ImageProcessor` |
| `block_size` | 10 000 | As in `ImageProcessor`; each image runs on one core |
| `images` | `None` | List of image names or paths (with or without extension); default: all images in `in_dir` |
| `skip_existing` | `True` | Skip images whose output `.hdr` exists (resume an interrupted run) |
| `n_workers` | 8 | Images processed at the same time (processes) |
| `chunk` | 25 | Images per task; one model per task and band setup |
| `T`, `sza`, `vza` | `None` | A number for all images or a dict `{image name: value}`. `sza`/`vza`: images without a value use their header, else 30° / 0°; `T`: images without a value get 20 °C |
| `**model_kwargs` | – | Any other `MiniWasi` argument, the same for all images |

`batch_summary.csv` has one row per image: `valid_pixels`, `failed`, `not_converged`, `inversion_s`,
`total_s`, the angles used (`sza`, `vza`), `default_angles` (angles set to the default),
`input_notes` (bands and angles not taken from the header) and `error` (one failing image does not
stop the batch). `run()` returns the totals (images, pixels, errors, …).

## Examples

The [`examples`](https://github.com/samlan2000/miniwasi/tree/main/examples) folder contains small test images in
`examples/data` (five Sentinel-3 OLCI images of Lake Geneva, September 2021, and a PACE OCI
subset) and scripts that write to `examples/output`:

- [`image_processor_s3.py`](https://github.com/samlan2000/miniwasi/blob/main/examples/image_processor_s3.py): one OLCI image, two
  phytoplankton classes (diatoms and green algae) during a Uroglena sp. bloom
- [`image_processor_pace.py`](https://github.com/samlan2000/miniwasi/blob/main/examples/image_processor_pace.py): hyperspectral PACE image,
  four phytoplankton classes
- [`batch_image_processor.py`](https://github.com/samlan2000/miniwasi/blob/main/examples/batch_image_processor.py): all example images with
  `BatchImageProcessor`, once with `weights=None` and once with the OLCI weights (the PACE image
  then fails, which is recorded in `batch_summary.csv`)

## Tests

```
pip install -e .[test]
pytest tests
```

## Credits

SIOPs and water data: original database files of the Water Colour Simulator WASI by Peter Gege
(DLR) in `miniwasi/data` (sources of the individual spectra in the file headers), plus CYANO_PC
(Wojtasiewicz 2016). If you use miniwasi, please cite both WASI publications:

- Gege, P. (2004). The water colour simulator WASI: an integrating software tool for analysis and
  simulation of optical in situ spectra. *Computers & Geosciences* 30, 523–532.
  https://doi.org/10.1016/j.cageo.2004.03.005
- Gege, P. (2014). WASI-2D: A software tool for regionally optimized analysis of imaging
  spectrometer data from deep and shallow waters. *Computers & Geosciences* 62, 208–215.
  https://doi.org/10.1016/j.cageo.2013.07.022

The file list and the order of the phytoplankton classes C_0 ... C_6 are in `miniwasi/resampling.py`.

The data files are resampled to the sensor bands with `spectral.BandResampler`, using the band
centres and widths (FWHMs). This default (`resampling="bandresampler"`) is kept to mirror earlier
miniwasi versions. `MiniWasi(..., resampling="wasi")` (or `resampling="wasi"` in the image
processors) resamples as WASI does (Gaussian band response from the FWHMs, ±3σ; verified against
spectra resampled by WASI 7). The method is written to the output header (`siop resampling`).

## License

The code is released under the MIT License (see [`LICENSE`](https://github.com/samlan2000/miniwasi/blob/main/LICENSE)).

The WASI database files in `miniwasi/data` are (c) Peter Gege (DLR) and are distributed with his
permission under the Apache License, Version 2.0 (see
[`miniwasi/data/LICENSE-APACHE-2.0.txt`](https://github.com/samlan2000/miniwasi/blob/main/miniwasi/data/LICENSE-APACHE-2.0.txt)).
`CYANO_PC.A` is from Wojtasiewicz (2016). Details in
[`miniwasi/data/LICENSE_DATA.txt`](https://github.com/samlan2000/miniwasi/blob/main/miniwasi/data/LICENSE_DATA.txt).
