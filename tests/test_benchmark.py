import csv
import glob
import os

import numpy as np
import pytest
from click.testing import CliRunner

from turbcompress.benchmark import COLUMNS, ConfigError, load_config, run_benchmark
from turbcompress.cli import cli

from .conftest import require

SHAPE = (16, 8, 12)


def _smooth(seed=0):
    x, y, z = np.meshgrid(*[np.linspace(0, 1, n) for n in SHAPE], indexing="ij")
    return np.sin((5 + seed) * x) * np.cos(3 * y) + z


@pytest.fixture
def bench(tmp_path):
    """data/ with two F-ordered float32 fields and a non-field file, and cfg/ for configs."""
    data = tmp_path / "data"
    data.mkdir()
    for i, name in enumerate(["pre", "vex"]):
        _smooth(i).astype(np.float32).ravel(order="F").tofile(data / f"{name}_fld_0001.bin")
    np.zeros(4, np.float32).tofile(data / "grid.bin")
    (tmp_path / "cfg").mkdir()
    return tmp_path


DATASET = """
[[dataset]]
name = "smooth"
dir = "../data"
shape = [16, 8, 12]
dtype = "float32"
order = "F"
"""

RUNS = """
[[run]]
codec = "zfp"
mode = "fixed_accuracy"
params = [1e-2, 1e-4]

[[run]]
codec = "zfp"
mode = "fixed_rate"
params = [8]
"""


def _write(bench, text, name="bench.toml"):
    path = bench / "cfg" / name
    path.write_text(text)
    return str(path)


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_config_resolves_dir_relative_to_config_and_selects_fields(bench, monkeypatch):
    monkeypatch.chdir(bench / "data")  # dir must not depend on the working directory
    cfg = load_config(_write(bench, DATASET + RUNS))
    (ds,) = cfg.datasets
    assert ds.dir == str(bench / "data")
    assert [os.path.basename(f) for f in ds.files] == ["pre_fld_0001.bin", "vex_fld_0001.bin"]
    assert (ds.shape, ds.dtype, ds.order) == (SHAPE, "float32", "F")
    assert [(r.codec, r.mode, r.params) for r in cfg.runs] == [
        ("zfp", "fixed_accuracy", [1e-2, 1e-4]), ("zfp", "fixed_rate", [8.0])]
    assert cfg.n_points == 2 * 3


def test_config_expands_env_vars(bench, monkeypatch):
    monkeypatch.setenv("TURB_DATA", str(bench / "data"))
    text = DATASET.replace('"../data"', '"${TURB_DATA}"') + RUNS
    assert load_config(_write(bench, text)).datasets[0].dir == str(bench / "data")


def test_config_explicit_files_and_limit(bench):
    files = DATASET + 'files = ["vex_fld_0001.bin", "pre_fld_0001.bin"]\n' + RUNS
    ds = load_config(_write(bench, files)).datasets[0]
    assert [os.path.basename(f) for f in ds.files] == ["vex_fld_0001.bin", "pre_fld_0001.bin"]
    limited = load_config(_write(bench, DATASET + "limit = 1\n" + RUNS)).datasets[0]
    assert [os.path.basename(f) for f in limited.files] == ["pre_fld_0001.bin"]


def test_config_order_defaults_to_f(bench):
    text = DATASET.replace('order = "F"\n', '') + RUNS
    assert load_config(_write(bench, text)).datasets[0].order == "F"


def test_config_mode_defaults_to_codec_default(bench):
    cfg = load_config(_write(bench, DATASET + '[[run]]\ncodec = "zfp"\nparams = [1e-3]\n'))
    assert cfg.runs[0].mode == "fixed_accuracy"


@pytest.mark.parametrize("edit, message", [
    (lambda t: t.replace('shape = [16, 8, 12]\n', ''), "missing.*shape"),
    (lambda t: t.replace('params = [8]', 'parms = [8]'), "unknown key.*parms"),
    (lambda t: t.replace('params = [8]', 'params = []'), "params"),
    (lambda t: t.replace('params = [8]', 'params = ["8"]'), "params"),
    (lambda t: t.replace('codec = "zfp"\nmode = "fixed_rate"', 'codec = "nope"\nmode = "x"'), "unknown codec 'nope'"),
    (lambda t: t.replace('mode = "fixed_rate"', 'mode = "abs"'), "zfp has no mode 'abs'"),
    (lambda t: t.replace('dtype = "float32"', 'dtype = "float64"'), "pre_fld_0001.bin.*size"),
    (lambda t: t.replace('order = "F"', 'order = "X"'), "order"),
    (lambda t: t.replace('"../data"', '"../nope"'), "nope"),
    (lambda t: t.replace('"../data"', '"${TURBCOMPRESS_UNSET_VAR}"'), "TURBCOMPRESS_UNSET_VAR.*is not set"),
    (lambda t: t.replace('order = "F"', 'order = "F"\nshap = [1]'), "unknown key.*shap"),
    (lambda t: t.replace('order = "F"', 'order = "F"\nfiles = ["missing.bin"]'), "missing.bin"),
    (lambda t: t.replace('order = "F"', 'order = "F"\nfiles = ["pre_fld_0001.bin"]\npattern = "*.bin"'),
     "files.*pattern"),
    (lambda t: t + t[:t.index("[[run]]")], "duplicate dataset name 'smooth'"),
    (lambda t: t[:t.index("[[run]]")], "no \\[\\[run\\]\\]"),
    (lambda t: t + "\nstray = 1\n", "unknown key.*stray"),
])
def test_config_errors(bench, edit, message):
    with pytest.raises(ConfigError, match=message):
        load_config(_write(bench, edit(DATASET + RUNS)))


def test_config_bad_toml(bench):
    with pytest.raises(ConfigError, match="bench.toml"):
        load_config(_write(bench, "[[dataset]\n"))


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def test_run_writes_one_row_per_point(bench):
    cfg = load_config(_write(bench, DATASET + RUNS))
    out = str(bench / "out")
    res = run_benchmark(cfg, out)
    rows = _rows(res.csv_path)
    assert list(rows[0]) == COLUMNS
    assert len(rows) == cfg.n_points == 6
    assert res.failed == 0
    assert [(r["file"], r["mode"], float(r["param"])) for r in rows[:3]] == [
        ("pre_fld_0001.bin", "fixed_accuracy", 1e-2),
        ("pre_fld_0001.bin", "fixed_accuracy", 1e-4),
        ("pre_fld_0001.bin", "fixed_rate", 8.0),
    ]
    for r in rows:
        assert r["status"] == "ok" and r["dataset"] == "smooth"
        assert int(r["original_bytes"]) == np.prod(SHAPE) * 4
        ratio = float(r["compression_ratio"])
        assert ratio == pytest.approx(int(r["original_bytes"]) / int(r["compressed_bytes"]))
        assert float(r["bits_per_value"]) == pytest.approx(32 / ratio)
        assert float(r["compress_mb_s"]) > 0 and float(r["decompress_mb_s"]) > 0
        assert float(r["psnr_db"]) > 0
    fixed_rate = [r for r in rows if r["mode"] == "fixed_rate"]
    assert all(float(r["bits_per_value"]) == pytest.approx(8, rel=0.05) for r in fixed_rate)
    assert sorted(os.listdir(out)) == sorted(
        ["bench.toml", "results.csv", "ratio_vs_error.png", os.path.basename(res.log_path)])
    assert open(os.path.join(out, "bench.toml")).read() == open(cfg.path).read()
    log = open(res.log_path).read()
    assert "smooth/pre_fld_0001.bin:zfp:fixed_rate:8.0" in log
    assert log.rstrip().endswith("status:           complete")


def test_error_tracks_the_bound_for_each_codec(bench, codec):
    text = DATASET + f'[[run]]\ncodec = "{codec.name}"\nmode = "{codec.mode}"\nparams = [1e-2, 1e-3, 1e-4, 1e-5]\n'
    res = run_benchmark(load_config(_write(bench, text)), str(bench / "out"))
    for f in ("pre_fld_0001.bin", "vex_fld_0001.bin"):
        rows = [r for r in _rows(res.csv_path) if r["file"] == f]
        errs = [float(r["max_abs_error"]) for r in rows]
        ratios = [float(r["compression_ratio"]) for r in rows]
        assert all(e <= float(r["param"]) for e, r in zip(errs, rows))
        assert errs == sorted(errs, reverse=True) and errs[-1] < errs[0]
        assert ratios[-1] < ratios[0]  # sz3 sizes are not strictly monotone on a field this small


def test_failing_point_is_recorded_and_run_continues(bench, monkeypatch):
    import turbcompress.codecs.zfp as zfp
    real = zfp.compress

    def flaky(array, mode, param):
        if param == 1e-4:
            raise RuntimeError("boom")
        return real(array, mode, param)

    monkeypatch.setattr(zfp, "compress", flaky)
    res = run_benchmark(load_config(_write(bench, DATASET + RUNS)), str(bench / "out"))
    rows = _rows(res.csv_path)
    assert len(rows) == 6 and res.failed == 2
    bad = [r for r in rows if r["status"] == "failed"]
    assert [float(r["param"]) for r in bad] == [1e-4, 1e-4]
    assert all(r["error"] == "RuntimeError: boom" and r["compression_ratio"] == "" for r in bad)
    assert open(res.log_path).read().rstrip().endswith("complete with failures")


def test_csv_is_complete_after_each_row(bench):
    out = bench / "out"
    seen = []

    def progress(row):
        seen.append(len(_rows(out / "results.csv")))

    run_benchmark(load_config(_write(bench, DATASET + RUNS)), str(out), progress=progress)
    assert seen == [1, 2, 3, 4, 5, 6]


def test_mixed_codecs_in_one_run(bench):
    require("sz3")
    text = DATASET + RUNS + '[[run]]\ncodec = "sz3"\nmode = "psnr"\nparams = [60, 80]\n'
    res = run_benchmark(load_config(_write(bench, text)), str(bench / "out"))
    rows = _rows(res.csv_path)
    assert len(rows) == 10 and res.failed == 0
    psnr = [float(r["psnr_db"]) for r in rows if r["mode"] == "psnr"]
    assert psnr[0] >= 60 and psnr[1] >= 80
    assert "sz3 " in open(res.log_path).read()


def test_existing_nonempty_out_dir_is_refused(bench):
    out = bench / "out"
    out.mkdir()
    (out / "results.csv").write_text("old\n")
    with pytest.raises(FileExistsError):
        run_benchmark(load_config(_write(bench, DATASET + RUNS)), str(out))
    assert (out / "results.csv").read_text() == "old\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_dry_run_writes_nothing(bench, monkeypatch):
    monkeypatch.chdir(bench)
    before = sorted(os.listdir(bench))
    r = CliRunner().invoke(cli, ["benchmark", _write(bench, DATASET + RUNS), "--dry-run"])
    assert r.exit_code == 0, r.output
    assert "pre_fld_0001.bin" in r.output and "grid.bin" not in r.output
    assert "6 points" in r.output
    assert sorted(os.listdir(bench)) == before


def test_cli_run_default_out_dir(bench, monkeypatch):
    monkeypatch.chdir(bench)
    r = CliRunner().invoke(cli, ["benchmark", _write(bench, DATASET + RUNS)])
    assert r.exit_code == 0, r.output
    (out,) = glob.glob(str(bench / "benchmarks" / "results" / "bench-*"))
    assert len(_rows(os.path.join(out, "results.csv"))) == 6
    assert out in r.output


def test_cli_bad_config_fails_before_any_work(bench, monkeypatch):
    monkeypatch.chdir(bench)
    text = DATASET + RUNS + DATASET.replace('"smooth"', '"other"').replace("[16, 8, 12]", "[8, 8, 8]")
    r = CliRunner().invoke(cli, ["benchmark", _write(bench, text), "--out", str(bench / "out")])
    assert r.exit_code == 1
    assert "size" in r.output
    assert not (bench / "out").exists() and not (bench / "benchmarks").exists()


def test_cli_exits_1_when_a_point_fails(bench, monkeypatch):
    import turbcompress.codecs.zfp as zfp
    monkeypatch.setattr(zfp, "compress", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    r = CliRunner().invoke(cli, ["benchmark", _write(bench, DATASET + RUNS), "--out", str(bench / "out")])
    assert r.exit_code == 1
    assert "6 failed" in r.output


def test_std_mode_run(bench, codec):
    text = DATASET + f'[[run]]\ncodec = "{codec.name}"\nmode = "std"\nparams = [1e-2, 1e-3]\n'
    res = run_benchmark(load_config(_write(bench, text)), str(bench / "out"))
    assert res.failed == 0
    rows = _rows(res.csv_path)
    assert len(rows) == 4
    for r in rows:
        std = _smooth(0 if r["file"].startswith("pre") else 1).std()
        assert float(r["field_std"]) == pytest.approx(std, rel=1e-5)
        assert float(r["abs_bound"]) == pytest.approx(float(r["param"]) * std, rel=1e-5)
        assert 0 < float(r["max_abs_error"]) <= float(r["abs_bound"])
