"""
Regression tests for miniwasi (synthetic spectra, plus a comparison with WASI7 forward spectra
in miniwasi/data/tests). Run with:  pytest tests
"""

import os
from pathlib import Path

import numpy as np
import pytest

from miniwasi import MiniWasi, ImageProcessor, BatchImageProcessor

NAMES = ['C_x', 'C_mie', 'C_y'] + [f'C_{i}' for i in range(7)]
WL = np.arange(400, 800, 5.0)


@pytest.fixture(scope="module")
def model():
    return MiniWasi(wavelengths=WL, FWHMs=np.full(WL.size, 5.0), sza=35, vza=12, T=14)


def random_params(n, seed=0):
    rng = np.random.default_rng(seed)
    return {k: rng.uniform(0, 3, n) for k in NAMES}


def test_forward_shapes(model):
    assert model.forward(C_x=1, C_y=0.2).shape == (WL.size,)
    assert model.forward(**random_params(7)).shape == (7, WL.size)
    assert model.a_phy.shape == (7, WL.size)


def test_forward_vectorised_equals_loop(model):
    P = random_params(10)
    R = model.forward(**P)
    for n in range(10):
        np.testing.assert_allclose(R[n], model.forward(**{k: P[k][n] for k in NAMES}), rtol=1e-12)


def test_per_observation_conditions():
    rng = np.random.default_rng(1)
    sza, vza, T = rng.uniform(20, 60, 5), rng.uniform(0, 30, 5), rng.uniform(5, 25, 5)
    P = random_params(5)
    R = MiniWasi(wavelengths=WL, sza=sza, vza=vza, T=T).forward(**P)
    for n in range(5):
        single = MiniWasi(wavelengths=WL, sza=sza[n], vza=vza[n], T=T[n])
        np.testing.assert_allclose(R[n], single.forward(**{k: P[k][n] for k in NAMES}), rtol=1e-12)


def test_jacobian_matches_finite_differences(model):
    P = random_params(4, seed=2)
    model.forward(**P)
    J = model._jacobian(NAMES)
    h = 1e-6
    for k, name in enumerate(NAMES):
        up = model.forward(**{n: P[n] + h * (n == name) for n in NAMES})
        down = model.forward(**{n: P[n] - h * (n == name) for n in NAMES})
        np.testing.assert_allclose(J[..., k], (up - down) / (2 * h), rtol=1e-5, atol=1e-10)


@pytest.mark.parametrize("kw", [dict(Q=3.14), dict(rho_u=0.48)])
def test_jacobian_matches_finite_differences_other_Q(kw):
    """Q and rho_u enter R_rs = xi * r / (1 - rho_u Q r) and must also enter the Jacobian (not a fixed 2.7)."""
    m = MiniWasi(wavelengths=WL, FWHMs=np.full(WL.size, 5.0), sza=35, vza=12, **kw)
    assert not np.allclose(m.forward(C_x=2, C_3=3), MiniWasi(wavelengths=WL, FWHMs=np.full(WL.size, 5.0),
                                                            sza=35, vza=12).forward(C_x=2, C_3=3))
    test_jacobian_matches_finite_differences(m)
    true = {"C_x": 2.0, "C_y": 0.4, "C_3": 3.0}
    r = m.invert(m.forward(**true), vary=VARY, init=INIT, progress=False)
    for k, v in true.items():
        assert abs(r["params"][k] - v) < 1e-6 * max(1, v)


VARY = {"C_x": True, "C_y": True, "C_3": True}
INIT = {"C_0": 0, "C_x": 0.5, "C_y": 0.3, "C_3": 5}


def test_invert_single_recovers_truth(model):
    truth = dict(C_x=1.3, C_y=0.25, C_3=4.0)
    r = model.invert(model.forward(C_0=0, **truth), vary=VARY, init=INIT)
    assert isinstance(r['params']['C_x'], float) and r['success']
    for k, v in truth.items():
        assert r['params'][k] == pytest.approx(v, rel=1e-6)


def test_invert_many_equals_single(model):
    rng = np.random.default_rng(3)
    P = dict(C_0=0, C_x=rng.uniform(.3, 3, 25), C_y=rng.uniform(.05, .4, 25), C_3=rng.uniform(0, 8, 25))
    R = model.forward(**P) * (1 + 0.01 * rng.normal(size=(25, WL.size)))
    w = np.r_[np.zeros(5), np.ones(WL.size - 10), np.zeros(5)]
    many = model.invert(R, weights=w, vary=VARY, init=INIT, block_size=10)
    for n in range(25):
        one = model.invert(R[n], weights=w, vary=VARY, init=INIT)
        for k in VARY:
            assert many['params'][k][n] == pytest.approx(one['params'][k], rel=1e-6, abs=1e-8)


def test_cdom_shape_from_file():
    m = MiniWasi(wavelengths=WL, a_cdom_norm_from_file=True)
    assert np.all(np.isfinite(m.a_cdom_norm))


def test_image_processor(tmp_path, model):
    from spectral import envi
    rng = np.random.default_rng(4)
    P = dict(C_0=0, C_x=rng.uniform(.3, 3, 12), C_y=rng.uniform(.05, .4, 12), C_3=rng.uniform(0, 8, 12))
    cube = model.forward(**P).reshape(3, 4, WL.size).astype(np.float32)
    cube[0, 0] = np.nan
    meta = {"wavelength": list(WL), "fwhm": [5.0] * WL.size, "sza": [35], "vza": [12]}
    envi.save_image(str(tmp_path / "in.hdr"), cube, dtype=np.float32, interleave="bsq", ext=".bsq",
                    metadata=meta, force=True)
    # sza/vza/T must match the fixture model for the truth to be recovered
    p = ImageProcessor(str(tmp_path / "in.bsq"), str(tmp_path / "out.bsq"), vary=VARY, init=INIT,
                       output_wcs=["C_3", "C_x", "C_y"], output_iops=["a_phy"], output_stderr=["C_phy", "C_nap", "C_y"], n_jobs=1, T=14)
    res = p.run()
    assert res.shape == (3, 4, 3 + 1 + 3 + WL.size + 2)   # C_3, C_x, C_y, C_phy, 3 stderr, a_phy, residual, relative residual
    np.testing.assert_allclose(res[..., -1], res[..., -2] / cube.mean(axis=2), rtol=1e-5)   # weights=None: all bands
    assert np.all(np.isnan(res[0, 0])) and not p.valid[0, 0]        # no valid input: NaN
    np.testing.assert_allclose(res[..., 0].ravel()[1:], P["C_3"][1:], rtol=1e-4)   # bands in the given order: C_3, C_x, C_y
    # C_phy = sum of C_0..C_6 (here only C_3 is non-zero)
    np.testing.assert_allclose(res[..., 3], res[..., 0], rtol=1e-6)
    assert (tmp_path / "out.bsq").exists()
    hdr = envi.read_envi_header(str(tmp_path / "out.hdr"))
    assert hdr["band names"][:7] == ["C_3", "C_x", "C_y", "C_phy", "stderr_C_phy", "stderr_C_nap", "stderr_C_y"]
    # output_wcs: given order, repeats and C_phy (always written) dropped
    assert ImageProcessor("x.bsq", "y.bsq", output_wcs=["C_y", "C_phy", "C_x", "C_y"]).output_wcs == ["C_y", "C_x"]
    # stderr bands = the invert() standard errors of the valid pixels (C_mie not fitted: C_nap = C_x)
    np.testing.assert_allclose(res[..., 4].ravel()[p.valid.ravel()], p.fit["stderr"]["C_phy"], rtol=1e-5)
    np.testing.assert_allclose(res[..., 5].ravel()[p.valid.ravel()], p.fit["stderr"]["C_x"], rtol=1e-5, equal_nan=True)
    assert hdr["siop resampling"] == p.model.resampling

    # reusing a model gives the same result (no SIOP reload); geometry comes from the header
    shared = MiniWasi(wavelengths=WL, FWHMs=np.full(WL.size, 5.0), sza=10, vza=40, T=14)
    p2 = ImageProcessor(str(tmp_path / "in.bsq"), str(tmp_path / "out2.bsq"), vary=VARY, init=INIT,
                        output_wcs=["C_3", "C_x", "C_y"], output_iops=["a_phy"], output_stderr=["C_phy", "C_nap", "C_y"],
                        n_jobs=1, model=shared)
    np.testing.assert_allclose(p2.run(), res, rtol=1e-6, atol=1e-12)
    assert p2.model is shared and np.isclose(np.degrees(shared.sza), 35)

    with pytest.raises(ValueError):          # other SIOP settings belong to the model
        ImageProcessor("x.bsq", "y.bsq", model=shared, T=14, s_cdom=0.02)
    with pytest.raises(ValueError, match="Unknown output_stderr"):
        ImageProcessor("x.bsq", "y.bsq", output_stderr=["C_tot"])
    # only the requested stderr bands, in the given order; default: none
    p5 = ImageProcessor(str(tmp_path / "in.bsq"), str(tmp_path / "out5.bsq"), vary=VARY, init=INIT, n_jobs=1, progress=False,
                        T=14, output_wcs=["C_x"], output_stderr=["C_x", "C_phy"])
    r5 = p5.run()
    names5 = envi.read_envi_header(str(tmp_path / "out5.hdr"))["band names"]
    assert names5 == ["C_x", "C_phy", "stderr_C_x", "stderr_C_phy", "residual", "relative_residual"]
    np.testing.assert_allclose(r5[..., 2].ravel()[p5.valid.ravel()], p5.fit["stderr"]["C_x"], rtol=1e-5, equal_nan=True)
    p6 = ImageProcessor(str(tmp_path / "in.bsq"), str(tmp_path / "out6.bsq"), vary=VARY, init=INIT, n_jobs=1, progress=False,
                        T=14, output_wcs=["C_x"])
    assert p6.run().shape[-1] == 4                                   # C_x, C_phy, residual, relative residual
    with pytest.raises(TypeError, match="unknown argument"):       # typo: not a MiniWasi argument
        ImageProcessor("x.bsq", "y.bsq", bound={"C_x": (0, 5)})
    with pytest.raises(TypeError):                                 # keyword-only after out_path
        ImageProcessor("x.bsq", "y.bsq", [1] * WL.size)
    # MiniWasi arguments are passed to the model
    p4 = ImageProcessor(str(tmp_path / "in.bsq"), str(tmp_path / "out4.bsq"), vary=VARY, init=INIT,
                        n_jobs=1, progress=False, T=14, resampling="bandresampler", s_cdom=0.02)
    p4.run()
    assert p4.model.resampling == "bandresampler" and p4.model.s_cdom == 0.02 and float(p4.model.T) == 14
    other = MiniWasi(wavelengths=WL[:-1], T=14)
    with pytest.raises(ValueError):          # wavelengths must match the image
        ImageProcessor(str(tmp_path / "in.bsq"), str(tmp_path / "out3.bsq"), vary=VARY, init=INIT,
                       n_jobs=1, model=other).run()


def test_batch_image_processor(tmp_path, model):
    from spectral import envi
    rng = np.random.default_rng(5)
    (tmp_path / "in").mkdir()
    truths = {}
    for k in range(3):
        P = dict(C_0=0, C_x=rng.uniform(.3, 3, 6), C_y=rng.uniform(.05, .4, 6), C_3=rng.uniform(0, 8, 6))
        cube = model.forward(**P).reshape(2, 3, WL.size).astype(np.float32)
        meta = {"wavelength": list(WL), "fwhm": [5.0] * WL.size, "sza": [35], "vza": [12]}
        envi.save_image(str(tmp_path / "in" / f"img{k}.hdr"), cube, dtype=np.float32, interleave="bsq",
                        ext=".bsq", metadata=meta, force=True)
        truths[k] = P["C_3"]
    kw = dict(vary=VARY, init=INIT, output_wcs=["C_3", "C_x", "C_y"])
    b = BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out"), T=14, **kw, n_workers=1, chunk=2)
    stats = b.run()
    assert stats["images"] == 3 and stats["errors"] == 0 and stats["pixels"] == 18
    for k in range(3):
        out = envi.open(str(tmp_path / "out" / f"img{k}.hdr")).load()
        np.testing.assert_allclose(np.asarray(out)[..., 0].ravel(), truths[k], rtol=1e-4)   # C_3
    import csv
    rows = list(csv.DictReader(open(tmp_path / "out" / "batch_summary.csv")))
    assert [r["image"] for r in sorted(rows, key=lambda r: r["image"])] == ["img0", "img1", "img2"]

    # resume: nothing left to do; a selected subset is found by name
    assert b.run()["images"] == 0
    sub = BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out_sub"), T=14, **kw,
                              images=["img1"], n_workers=1)
    assert sub.run()["images"] == 1 and (tmp_path / "out_sub" / "img1.bsq").exists()
    # T per image: the image with the wrong T is not recovered, the others are (shared model reset)
    tb = BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out_T"), T={"img0": 14, "img1": 30, "img2": 14},
                             **kw, n_workers=1, chunk=3)
    assert tb.run()["errors"] == 0
    for k in range(3):
        out = np.asarray(envi.open(str(tmp_path / "out_T" / f"img{k}.hdr")).load())[..., 0].ravel()
        assert np.allclose(out, truths[k], rtol=1e-4) == (k != 1)
    with pytest.raises(TypeError, match="unknown argument"):
        BatchImageProcessor("in", "out", n_jobs=4)


def test_batch_missing_or_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="Input folder not found"):
        BatchImageProcessor(str(tmp_path / "nope"), str(tmp_path / "out")).run()
    (tmp_path / "empty").mkdir()
    with pytest.warns(UserWarning, match="No ENVI images"):
        assert BatchImageProcessor(str(tmp_path / "empty"), str(tmp_path / "out")).run()["images"] == 0


def test_batch_mixed_band_setups(tmp_path):
    """Images with different wavelengths and with the same wavelengths but different FWHMs,
    alternating within one chunk: each must be fitted with the model of its own band setup."""
    from spectral import envi
    rng = np.random.default_rng(11)
    (tmp_path / "in").mkdir()
    setups = [(WL, 5.0), (WL, 20.0), (WL[::3], 10.0)]
    truths = {}
    for k in range(6):
        wl, fw = setups[k % 3]
        m = MiniWasi(wavelengths=wl, FWHMs=np.full(wl.size, fw), sza=35, vza=12, T=14)
        P = dict(C_0=0, C_x=rng.uniform(.3, 3, 4), C_y=rng.uniform(.05, .4, 4), C_3=rng.uniform(1, 8, 4))
        cube = m.forward(**P).reshape(2, 2, wl.size).astype(np.float32)
        meta = {"wavelength": list(wl), "fwhm": [fw] * wl.size, "sza": [35], "vza": [12]}
        envi.save_image(str(tmp_path / "in" / f"img{k}.hdr"), cube, dtype=np.float32, interleave="bsq",
                        ext=".bsq", metadata=meta, force=True)
        truths[k] = P["C_3"]
    b = BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out"), T=14,
                            vary=VARY, init=INIT, output_wcs=["C_3"], n_workers=1, chunk=6)
    assert b.run()["errors"] == 0
    for k in range(6):
        out = np.asarray(envi.open(str(tmp_path / "out" / f"img{k}.hdr")).load())
        np.testing.assert_allclose(out[..., 0].ravel(), truths[k], rtol=1e-4)


def test_wasi_files():
    """All data files are readable and the extras are in WASI format (Latin-1, CRLF, tab-separated)."""
    from miniwasi import resampling
    for name in (resampling.WATER, resampling.DAW_DT, resampling.BB_PHY_NORM, resampling.CDOM_NORM) + resampling.PHYTO:
        wl, v = resampling.read_spectrum(name)
        assert wl.size > 100 and np.all(np.isfinite(v)), name
    for name in ("CYANO_PC.A",):
        raw = (resampling.data_dir / name).read_bytes()
        raw.decode("latin-1")
        assert b"\r\n" in raw and b"\n\n" not in raw.replace(b"\r\n", b"\n")[-3:]
    a = MiniWasi(wavelengths=WL).a_phy_spec_res
    assert a.shape == (WL.size, 7) and np.all(np.isfinite(a))


def test_resampling_wasi():
    """Gaussian resampling as WASI 7 (resample_Gauss of WASI 5.2 without its factor 1.0025), written out with
    WASI's loop, and compared with the diatom spectrum resampled by WASI 7 itself (OLCI bands, 4 digits)."""
    from miniwasi import resampling
    wl, y = resampling.read_spectrum(resampling.WATER)
    centres, fwhm = np.array([442.5, 560.0, 681.25]), np.array([10.0, 10.0, 7.5])
    expected = []
    for c, f in zip(centres, fwhm):
        s, yy = f / 2.35, 0.0
        for i in range(wl.size):
            if abs(wl[i] - c) < 3 / 2.35 * f:
                dy = abs(wl[i] - wl[i - 1]) if i > 0 else abs(wl[1] - wl[0])
                yy += y[i] / s / np.sqrt(2 * np.pi) * np.exp(-0.5 * ((wl[i] - c) / s) ** 2) * dy
        expected.append(yy)
    np.testing.assert_allclose(resampling.resample(resampling.WATER, centres, fwhm, method="wasi"), expected,
                               rtol=1e-12)
    # WASI 7 output (C:/WASI7/DATA/tmp/resample/dia.a, Sentinel-3 OLCI bands 400-708.75 nm)
    olci = np.array([400, 412.5, 442.5, 490, 510, 560, 620, 665, 673.75, 681.25, 708.75])
    olci_fwhm = np.array([15, 10, 10, 10, 10, 10, 10, 10, 7.5, 7.5, 10])
    wasi7_dia = np.array([0.02928, 0.03322, 0.03580, 0.02565, 0.02109, 0.01209, 0.01080, 0.01963, 0.02403,
                          0.02102, 0.006267])
    np.testing.assert_allclose(resampling.resample("DIA.A", olci, olci_fwhm, zero_outside=True, method="wasi"),
                               wasi7_dia, rtol=5e-4)
    # the default (bandresampler, as earlier miniwasi versions) is close to it
    default = resampling.resample(resampling.WATER, centres, fwhm)
    np.testing.assert_array_equal(default, resampling.resample(resampling.WATER, centres, fwhm, method="bandresampler"))
    np.testing.assert_allclose(default, expected, rtol=0.05)
    assert MiniWasi(wavelengths=centres, FWHMs=fwhm).resampling == "bandresampler"
    assert MiniWasi(wavelengths=centres, FWHMs=fwhm, resampling="wasi").resampling == "wasi"
    with pytest.raises(ValueError):
        resampling.resample(resampling.WATER, centres, fwhm, method="boxcar")
    # window not covered by the file: NaN (phytoplankton: 0 outside the file instead)
    assert np.isnan(resampling.resample(resampling.BB_PHY_NORM, [352.0], [10.0], method="wasi"))
    assert np.isfinite(resampling.resample_phyto(np.array([352.0, 900.0]), 10.0, method="wasi")).all()


# ---- comparison with WASI7 ------------------------------------------------------------------------
# Forward R_rs spectra exported from WASI7 (*.FWD, 1 nm, deep water, above surface; WASI settings in
# the WASI7.INI saved with each run). WASI did not resample these spectra (flag_resample = 0), so
# miniwasi uses "bandresampler", which with FWHMs=None reproduces the file values on a 1 nm grid.
WASI_FWD_DIR = Path(__file__).resolve().parents[1] / "miniwasi" / "data" / "tests"
WASI_FWD_CASES = {
    # file: (MiniWasi settings, concentrations)
    "rho_L_test.FWD": (dict(sza=80, vza=80), dict(C_0=2, C_x=1, C_y=0.1)),   # WASI rho_L = 0.347 (Fresnel, 80 deg): glint only, not in R_rs
    "Cmie_test.FWD": (dict(sza=0, vza=0), dict(C_0=2, C_mie=1, C_y=0.1)),    # C_mie with bb_Mie = 0.0042, n = -1
}


def read_wasi_fwd(path):
    """Wavelengths and values of a WASI .FWD file (data lines: "wavelength <tab> value")."""
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                pass
    return np.array(rows).T


@pytest.mark.parametrize("fname", sorted(WASI_FWD_CASES))
def test_forward_matches_wasi7(fname):
    settings, conc = WASI_FWD_CASES[fname]
    wl, rrs_wasi = read_wasi_fwd(WASI_FWD_DIR / fname)
    m = MiniWasi(resampling="bandresampler", **settings)      # default wavelengths 400-899 nm
    rrs = m.forward(**conc)
    ref = np.interp(m.wavelengths, wl, rrs_wasi)
    # WASI writes 6 decimals: atol covers the rounding of the small NIR values
    np.testing.assert_allclose(rrs, ref, rtol=1e-3, atol=1e-6)


# ---- viewing geometry --------------------------------------------------------------------------------
def _write_image(path, meta_extra):
    from spectral import envi
    cube = np.full((2, 3, WL.size), 0.004, np.float32)
    meta = {"wavelength": list(WL), "fwhm": [5.0] * WL.size, **meta_extra}
    envi.save_image(str(path.with_suffix(".hdr")), cube, dtype=np.float32, interleave="bsq", ext=".bsq",
                    metadata=meta, force=True)
    return str(path.with_suffix(".bsq"))


def test_geometry_header_argument_default(tmp_path):
    import warnings
    from spectral import envi
    kw = dict(vary={"C_x": True}, init={"C_x": 1}, output_wcs=["C_x"], n_jobs=1, progress=False)
    # header with braces and as a plain value ("sza = 31", as in some ENVI files)
    img = _write_image(tmp_path / "a", {"sza": [35], "vza": [12]})
    p = ImageProcessor(img, str(tmp_path / "a_out.bsq"), **kw); p.run()
    assert p.angles == {"sza": 35.0, "vza": 12.0} and p.defaulted == []
    import re
    hdr_txt = re.sub(r"(?m)^sza = .*$", "sza = 31", (tmp_path / "a.hdr").read_text())
    hdr_txt = re.sub(r"(?m)^vza = .*$", "vza = 47", hdr_txt)
    (tmp_path / "a.hdr").write_text(hdr_txt)
    p = ImageProcessor(img, str(tmp_path / "a_out.bsq"), **kw); p.run()
    assert p.angles == {"sza": 31.0, "vza": 47.0}
    # given values win over the header (no warning; noted if they differ)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = ImageProcessor(img, str(tmp_path / "a_out.bsq"), sza=0, vza=0, **kw); p.run()
    assert p.angles == {"sza": 0.0, "vza": 0.0}
    assert p.angle_source == {"sza": "argument (header differs)", "vza": "argument (header differs)"}
    assert float(envi.read_envi_header(str(tmp_path / "a_out.hdr"))["sza"][0]) == 0
    p = ImageProcessor(img, str(tmp_path / "a_out.bsq"), sza=31, vza=47, **kw); p.run()
    assert p.angle_source == {"sza": "argument", "vza": "argument"}
    # header without angles: the given values are used
    img_c = _write_image(tmp_path / "c", {})
    p = ImageProcessor(img_c, str(tmp_path / "c_out.bsq"), sza=20, vza=5, **kw); p.run()
    assert p.angles == {"sza": 20.0, "vza": 5.0} and p.angle_source == {"sza": "argument", "vza": "argument"}
    assert envi.read_envi_header(str(tmp_path / "c_out.hdr"))["angle source"] == "sza: argument, vza: argument"
    # missing in the header: defaults with a warning; written to the output header
    img = _write_image(tmp_path / "b", {})
    with pytest.warns(UserWarning, match="neither in the header nor given"):
        p = ImageProcessor(img, str(tmp_path / "b_out.bsq"), **kw); p.run()
    assert p.angles == {"sza": 30.0, "vza": 0.0} and p.defaulted == ["sza", "vza"]
    out = envi.read_envi_header(str(tmp_path / "b_out.hdr"))
    assert float(out["sza"][0]) == 30 and float(out["vza"][0]) == 0


def test_bands_header_argument_spacing(tmp_path):
    import warnings
    from spectral import envi
    from spectral.algorithms.resampling import build_fwhm
    kw = dict(vary={"C_x": True}, init={"C_x": 1}, output_wcs=["C_x"], n_jobs=1, progress=False, sza=35, vza=12)
    img = _write_image(tmp_path / "a", {})
    # header only: used as is (no warning)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = ImageProcessor(img, str(tmp_path / "a0.bsq"), **kw); p.run()
    assert p.band_source == {"wavelength": "header", "fwhm": "header"}
    ref = p.results
    # header and given values: the given values win (no warning); noted if they differ from the header
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = ImageProcessor(img, str(tmp_path / "a1.bsq"), wavelengths=WL, FWHMs=5, **kw)
        np.testing.assert_array_equal(p.run(), ref)
    assert p.band_source == {"wavelength": "argument", "fwhm": "argument"}
    p = ImageProcessor(img, str(tmp_path / "a2.bsq"), wavelengths=WL + 3, FWHMs=20, **kw)
    assert not np.array_equal(p.run(), ref)
    np.testing.assert_allclose(p.model.wavelengths, WL + 3)
    assert p.band_source == {"wavelength": "argument (header differs)", "fwhm": "argument (header differs)"}
    out = envi.read_envi_header(str(tmp_path / "a2.hdr"))
    np.testing.assert_allclose([float(x) for x in out["input fwhm"]], 20)
    # header without fwhm: given FWHMs (one value for all bands) gives the same result as the header
    txt = (tmp_path / "a.hdr").read_text()
    import re
    (tmp_path / "a.hdr").write_text(re.sub(r"(?ms)^fwhm = \{.*?\}\n", "", txt))
    p = ImageProcessor(img, str(tmp_path / "a3.bsq"), FWHMs=5, **kw)
    np.testing.assert_array_equal(p.run(), ref)
    assert p.band_source == {"wavelength": "header", "fwhm": "argument"}
    out = envi.read_envi_header(str(tmp_path / "a3.hdr"))
    assert out["band source"] == "wavelength: header, fwhm: argument"
    np.testing.assert_allclose([float(x) for x in out["input fwhm"]], 5)
    # neither: band spacing, with a warning
    with pytest.warns(UserWarning, match="no 'fwhm'"):
        p = ImageProcessor(img, str(tmp_path / "a4.bsq"), **kw); p.run()
    out = envi.read_envi_header(str(tmp_path / "a4.hdr"))
    np.testing.assert_allclose([float(x) for x in out["input fwhm"]], build_fwhm(WL))
    # header without wavelength: given wavelengths; none at all or the wrong number: error
    (tmp_path / "a.hdr").write_text(re.sub(r"(?ms)^wavelength = \{.*?\}\n", "", (tmp_path / "a.hdr").read_text()))
    p = ImageProcessor(img, str(tmp_path / "a5.bsq"), wavelengths=WL, FWHMs=5, **kw)
    np.testing.assert_array_equal(p.run(), ref)
    with pytest.raises(ValueError, match="no 'wavelength'"):
        ImageProcessor(img, str(tmp_path / "a6.bsq"), **kw).run()
    with pytest.raises(ValueError, match="values given for"):
        ImageProcessor(img, str(tmp_path / "a6.bsq"), wavelengths=WL[:-1], **kw).run()

    # batch: given values for the image without wavelength / fwhm, header for the other one
    import pandas as pd
    (tmp_path / "in").mkdir()
    for f in ("a.hdr", "a.bsq"):
        (tmp_path / "in" / f).write_bytes((tmp_path / f).read_bytes())
    _write_image(tmp_path / "in" / "b", {})
    with pytest.warns(UserWarning, match="2 images had bands or angles"):
        BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out"), wavelengths=WL, FWHMs=5, n_workers=1,
                            vary={"C_x": True}, init={"C_x": 1}, output_wcs=["C_x"], sza=35, vza=12).run()
    s = pd.read_csv(tmp_path / "out" / "batch_summary.csv").set_index("image")
    assert s.loc["a", "input_notes"] == "wavelength=argument fwhm=argument sza=argument vza=argument"
    # b: header with the same bands (given values win, noted as argument), no angles in the header
    assert s.loc["b", "input_notes"] == "wavelength=argument fwhm=argument sza=argument vza=argument"
    assert s.error.isna().all()
    np.testing.assert_array_equal(np.asarray(envi.open(str(tmp_path / "out" / "a.hdr")).load()), ref)


def test_batch_geometry(tmp_path):
    import pandas as pd
    (tmp_path / "in").mkdir()
    _write_image(tmp_path / "in" / "with_angles", {"sza": [35], "vza": [12]})
    _write_image(tmp_path / "in" / "without_angles", {})
    kw = dict(vary={"C_x": True}, init={"C_x": 1}, output_wcs=["C_x"])
    with pytest.warns(UserWarning, match="1 images had no sza"):
        BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out"), **kw, n_workers=1).run()
    s = pd.read_csv(tmp_path / "out" / "batch_summary.csv").set_index("image")
    assert s.loc["with_angles", "sza"] == 35 and pd.isna(s.loc["with_angles", "default_angles"])
    assert s.loc["without_angles", "sza"] == 30 and s.loc["without_angles", "default_angles"] == "sza vza"
    # per-image dict: the image without angles gets them, the other keeps its header values
    BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out2"), **kw, n_workers=1,
                        sza={"without_angles": 50}, vza={"without_angles": 20}).run()
    s = pd.read_csv(tmp_path / "out2" / "batch_summary.csv").set_index("image")
    assert (s.loc["without_angles", "sza"], s.loc["without_angles", "vza"]) == (50, 20)
    assert s.loc["with_angles", "sza"] == 35
    assert s.loc["without_angles", "input_notes"] == "sza=argument vza=argument"
    # a number for all images: used for all images, also where the header has angles (given values win)
    BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out3"), **kw, n_workers=1, sza=0, vza=0).run()
    s = pd.read_csv(tmp_path / "out3" / "batch_summary.csv").set_index("image")
    assert (s.loc["with_angles", "sza"], s.loc["without_angles", "sza"]) == (0, 0)
    assert s.loc["with_angles", "input_notes"] == "sza=argument_header_differs vza=argument_header_differs"
    # a summary with other columns (older miniwasi) is kept under a new name, not appended to
    (tmp_path / "out2" / "batch_summary.csv").write_text("image,valid_pixels\nx,1\n")
    BatchImageProcessor(str(tmp_path / "in"), str(tmp_path / "out2"), **kw, n_workers=1,
                        skip_existing=False).run()
    assert len(list((tmp_path / "out2").glob("batch_summary_old_*.csv"))) == 1
    assert pd.read_csv(tmp_path / "out2" / "batch_summary.csv").columns[-1] == "error"


# ---- BIL / BIP input ---------------------------------------------------------------------------------
def test_bil_bip_input(tmp_path, model):
    from spectral import envi
    P = random_params(12, seed=5)
    cube = model.forward(**P).reshape(3, 4, WL.size).astype(np.float32)
    meta = {"wavelength": list(WL), "fwhm": [5.0] * WL.size, "sza": [35], "vza": [12]}
    kw = dict(vary=VARY, init=INIT, output_wcs=["C_x", "C_y", "C_3"], n_jobs=1, progress=False, T=14)
    res = {}
    for fmt in ("bsq", "bil", "bip"):
        envi.save_image(str(tmp_path / f"in_{fmt}.hdr"), cube, dtype=np.float32, interleave=fmt, ext=f".{fmt}",
                        metadata=meta, force=True)
        # output extension is always set to .bsq
        (tmp_path / "single").mkdir(exist_ok=True)
        p = ImageProcessor(str(tmp_path / f"in_{fmt}.{fmt}"), str(tmp_path / "single" / f"out_{fmt}.{fmt}"), **kw)
        res[fmt] = p.run()
        assert p.out_path.endswith(f"out_{fmt}.bsq") and (tmp_path / "single" / f"out_{fmt}.bsq").exists()
        assert envi.read_envi_header(str(tmp_path / "single" / f"out_{fmt}.hdr"))["interleave"] == "bsq"
    np.testing.assert_array_equal(res["bil"], res["bsq"])
    np.testing.assert_array_equal(res["bip"], res["bsq"])

    # batch: all three formats found; names without extension resolved
    import pandas as pd
    b = BatchImageProcessor(str(tmp_path), str(tmp_path / "batch"), n_workers=1,
                            **{k: v for k, v in kw.items() if k not in ("n_jobs", "progress")})
    assert sorted(os.path.basename(x) for x in b._pending_images()) == ["in_bil.bil", "in_bip.bip", "in_bsq.bsq"]
    b.run()
    s = pd.read_csv(tmp_path / "batch" / "batch_summary.csv")
    assert set(s.image) == {"in_bsq", "in_bil", "in_bip"} and s.error.isna().all()
    for name in ("in_bsq", "in_bil", "in_bip"):
        assert (tmp_path / "batch" / f"{name}.bsq").exists()
    b2 = BatchImageProcessor(str(tmp_path), str(tmp_path / "batch2"), images=["in_bil", "in_bip.bip"])
    assert [os.path.basename(x) for x in b2._pending_images()] == ["in_bil.bil", "in_bip.bip"]



# ---- standard errors of sums (C_phy, C_nap) ---------------------------------------------------------
def test_stderr_sums(model):
    """stderr of C_phy = C_0 + ... + C_6 and C_nap = C_x + C_mie from the full covariance s^2 (J^T W J)^-1."""
    rng = np.random.default_rng(3)
    truth = dict(C_x=1.2, C_mie=0.6, C_y=0.2, C_3=4.0, C_5=2.0)
    y = model.forward(**truth) * (1 + rng.normal(0, 0.01, WL.size))           # noisy: cost > 0
    free = ["C_x", "C_mie", "C_y", "C_3", "C_5"]
    fit = model.invert(y, vary={n: True for n in free}, init={**truth, "C_3": 5, "C_5": 5}, progress=False)
    assert all(0 < fit["params"][n] < 50 for n in free)                       # no parameter on a bound
    # independent computation at the solution
    r = model.forward(**fit["params"]) - y
    J = model._jacobian(free)                                                   # (L, P)
    cov = np.sum(r ** 2) / (WL.size - len(free)) * np.linalg.inv(J.T @ J)
    se = lambda idx: np.sqrt(cov[np.ix_(idx, idx)].sum())
    np.testing.assert_allclose(fit["stderr"]["C_phy"], se([3, 4]), rtol=1e-4)
    np.testing.assert_allclose(fit["stderr"]["C_nap"], se([0, 1]), rtol=1e-4)
    np.testing.assert_allclose(fit["stderr"]["C_3"], se([3]), rtol=1e-4)
    # trade-off between the classes: the sum is better constrained than independent classes suggest
    assert fit["stderr"]["C_phy"] < np.hypot(fit["stderr"]["C_3"], fit["stderr"]["C_5"])

    # one fitted member: the sum's error equals that member's; C_mie fixed -> C_nap = C_x
    f1 = model.invert(y, vary={"C_x": True, "C_y": True, "C_3": True}, init={**truth, "C_5": 2.0}, progress=False)
    assert np.isclose(f1["stderr"]["C_phy"], f1["stderr"]["C_3"]) and np.isclose(f1["stderr"]["C_nap"], f1["stderr"]["C_x"])
    # no fitted phytoplankton class: NaN
    f2 = model.invert(y, vary={"C_x": True, "C_y": True}, init=truth, progress=False)
    assert np.isnan(f2["stderr"]["C_phy"]) and np.isfinite(f2["stderr"]["C_nap"])
    # no degrees of freedom left (3 fitted bands, 3 free parameters): all NaN
    w = np.zeros(WL.size); w[[5, 20, 40]] = 1
    f3 = model.invert(y, weights=w, vary={"C_x": True, "C_y": True, "C_3": True}, init=truth, progress=False)
    assert all(np.isnan(v) for v in f3["stderr"].values())
    # many spectra: same values as one by one
    fN = model.invert(np.vstack([y, y]), vary={n: True for n in free}, init={**truth, "C_3": 5, "C_5": 5}, progress=False)
    np.testing.assert_allclose(fN["stderr"]["C_phy"], fit["stderr"]["C_phy"], rtol=1e-8)
