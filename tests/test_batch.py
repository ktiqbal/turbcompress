import glob
import json
import os

from importlib.metadata import version

import numpy as np
import pytest
from click.testing import CliRunner

from turbcompress.batch import batch_compress, batch_decompress, select_files
from turbcompress.cli import cli
from turbcompress.manifest import Manifest

SHAPE = (8, 8, 8)


def _field(path, shape=SHAPE, seed=0):
    arr = np.random.default_rng(seed).random(shape).astype(np.float32)
    arr.tofile(path)
    return arr


@pytest.fixture
def data_dir(tmp_path):
    """5 field files, one wrong-size field file, and non-field solver files."""
    d = tmp_path / "data"
    d.mkdir()
    for i in range(5):
        _field(d / f"vex_fld_{i:04d}.bin", seed=i)
    np.zeros(10, np.float32).tofile(d / "vey_fld_0000.bin")  # wrong size for SHAPE
    np.zeros(4, np.float32).tofile(d / "grid.bin")
    np.zeros(4, np.float32).tofile(d / "fld_u.bin")
    (d / "dir_fld_1.bin").mkdir()  # matches the regex but is not a regular file
    return str(d)


def _names(paths):
    return [os.path.basename(p) for p in paths]


def _invoke(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


def _log(out_dir):
    logs = sorted(glob.glob(os.path.join(out_dir, "run_*.txt")))
    assert logs, "no run log written"
    with open(logs[-1]) as f:
        return f.read()


# ---------------------------------------------------------------------------
# select_files
# ---------------------------------------------------------------------------


def test_select_filters_and_sorts(data_dir):
    sel = select_files(data_dir, "*.bin")
    assert _names(sel.files) == [f"vex_fld_{i:04d}.bin" for i in range(5)] + ["vey_fld_0000.bin"]
    assert sorted(sel.skipped) == ["dir_fld_1.bin", "fld_u.bin", "grid.bin"]
    assert sel.limited == [] and sel.n_fields == 6


def test_select_limit(data_dir):
    sel = select_files(data_dir, "*_fld_*.bin", limit=2)
    assert _names(sel.files) == ["vex_fld_0000.bin", "vex_fld_0001.bin"]
    assert len(sel.limited) == 4
    assert sel.limit_str(2) == "2 (2 of 6 selected field files)"


def test_select_no_regex_keeps_all_regular_files(data_dir):
    sel = select_files(data_dir, "*.bin", field_regex=None)
    assert "grid.bin" in _names(sel.files)
    assert sel.skipped == ["dir_fld_1.bin"]


@pytest.mark.parametrize("kwargs, exc", [
    ({"pattern": "a/b"}, ValueError),
    ({"pattern": "nomatch*"}, FileNotFoundError),
    ({"pattern": "grid*"}, FileNotFoundError),     # matches, but no field files
    ({"pattern": "*.bin", "limit": 0}, ValueError),
])
def test_select_errors(data_dir, kwargs, exc):
    with pytest.raises(exc):
        select_files(data_dir, **kwargs)


def test_select_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        select_files(str(tmp_path / "nope"), "*.bin")


# ---------------------------------------------------------------------------
# batch_compress (library)
# ---------------------------------------------------------------------------


def test_batch_compress_keeps_going_and_records(data_dir, tmp_path):
    out = str(tmp_path / "out")
    res = batch_compress(data_dir, out, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3, compute_error=True)

    assert res.failed == ["vey_fld_0000.bin"]
    assert len(res.results) == 6
    assert sorted(os.listdir(out)) == sorted(
        [f"vex_fld_{i:04d}.bin.zfp" for i in range(5)]
        + [f"vex_fld_{i:04d}.bin.zfp.meta.json" for i in range(5)]
        + ["manifest.csv", os.path.basename(res.log_path)]
    )  # no .tmp leftovers, nothing for the failed file

    log = _log(out)
    assert "vey_fld_0000.bin - - - FAILED: ValueError" in log
    assert "files_ok:         5 / 6" in log
    assert log.rstrip().endswith("status:           complete with failures")

    m = Manifest.load(res.manifest_path)
    assert [e.status for e in m.entries] == ["ok"] * 5 + ["failed"]
    assert m.entries[-1].compression_ratio is None and "values" in m.entries[-1].error
    assert all(e.max_abs_error <= 1e-3 for e in m.entries[:5])
    assert {e.run_id for e in m.entries} == {os.path.basename(res.log_path)[4:-4]}
    assert {(e.codec, e.mode, e.param) for e in m.entries} == {("zfp", "fixed_accuracy", 1e-3)}
    assert {e.codec_version for e in m.entries} == {version("zfpy")}
    assert "codec:            zfp" in log
    assert f"zfp {version('zfpy')}" in log


def test_batch_compress_default_output_dir_and_complete_status(data_dir):
    res = batch_compress(data_dir, None, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3, limit=2)
    assert res.output_dir == os.path.join(data_dir, "zfp-compressed")
    assert res.failed == []
    assert _log(res.output_dir).rstrip().endswith("status:           complete")


def test_manifest_appends_across_runs(data_dir, tmp_path):
    out = str(tmp_path / "out")
    r1 = batch_compress(data_dir, out, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3, limit=2)
    r2 = batch_compress(data_dir, out, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3, limit=3)
    assert r1.log_path != r2.log_path
    m = Manifest.load(os.path.join(out, "manifest.csv"))
    assert len(m.entries) == 5
    assert len({e.run_id for e in m.entries}) == 2


def test_old_manifest_header_is_refused_before_writing(data_dir, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    old = out / "manifest.csv"
    old_text = (
        "source_file,compressed_file,metadata_file,zfp_mode,zfp_param,compression_ratio,"
        "max_abs_error,timestamp,status,error,run_id\n"
        "a.bin,a.bin.zfp,a.bin.zfp.meta.json,fixed_accuracy,0.001,3.0,,2026-01-01,ok,,x\n"
    )
    old.write_text(old_text)
    with pytest.raises(ValueError, match="different column layout"):
        batch_compress(data_dir, str(out), SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3)
    assert os.listdir(out) == ["manifest.csv"]
    assert old.read_text() == old_text


def test_batch_compress_workers(data_dir, tmp_path):
    out = str(tmp_path / "out")
    res = batch_compress(data_dir, out, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3, n_workers=2)
    # results come back in input order even with a pool
    assert _names(r["source_file"] for r in res.results) == _names(res.selection.files)
    assert res.failed == ["vey_fld_0000.bin"]


# ---------------------------------------------------------------------------
# batch_decompress (library)
# ---------------------------------------------------------------------------


def test_batch_decompress_roundtrip(data_dir, tmp_path):
    out = str(tmp_path / "out")
    batch_compress(data_dir, out, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-4, limit=2)
    res = batch_decompress(out)
    assert res.output_dir == os.path.join(out, "decompressed")
    assert res.failed == []
    assert res.selection.skipped == []  # sidecars and manifest are not even glob matches
    for name in ["vex_fld_0000.bin", "vex_fld_0001.bin"]:
        orig = np.fromfile(os.path.join(data_dir, name), np.float32)
        rec = np.fromfile(os.path.join(res.output_dir, name), np.float32)
        assert np.abs(orig - rec).max() <= 1e-4


def test_batch_decompress_refuses_to_overwrite_source(data_dir, tmp_path):
    out = str(tmp_path / "out")
    batch_compress(data_dir, out, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3, limit=1)
    src = os.path.join(data_dir, "vex_fld_0000.bin")
    before = open(src, "rb").read()
    res = batch_decompress(out, data_dir)
    assert res.failed == ["vex_fld_0000.bin.zfp"]
    assert "refusing to overwrite" in res.results[0]["error"]
    assert open(src, "rb").read() == before


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _bc(data_dir, *extra):
    return _invoke("batch-compress", data_dir, "--codec", "zfp", "--shape", 8, 8, 8, "--param", "1e-3", *extra)


def test_cli_default_limit_is_3(data_dir):
    r = _bc(data_dir)
    assert r.exit_code == 0, r.output
    out = os.path.join(data_dir, "zfp-compressed")
    assert sorted(glob.glob(os.path.join(out, "*.zfp"))) == [
        os.path.join(out, f"vex_fld_{i:04d}.bin.zfp") for i in range(3)
    ]
    assert "3 (3 of 6 selected field files)" in r.output


def test_cli_limit_all_exits_1_on_failure(data_dir, tmp_path):
    r = _bc(data_dir, tmp_path / "out", "--limit", "all")
    assert r.exit_code == 1
    assert "FAILED  vey_fld_0000.bin" in r.output
    assert "files ok         : 5 / 6" in r.output


@pytest.mark.parametrize("bad", ["0", "-1", "abc", "1.5"])
def test_cli_limit_rejects_bad_values(data_dir, bad):
    r = _bc(data_dir, "--limit", bad)
    assert r.exit_code == 2
    assert "--limit" in r.output


def test_cli_dry_run_writes_nothing(data_dir, tmp_path):
    before = sorted(os.listdir(data_dir))
    out = tmp_path / "out"
    r = _bc(data_dir, out, "--limit", "all", "--dry-run", "--pattern", "*.bin")
    assert r.exit_code == 0, r.output
    assert sorted(os.listdir(data_dir)) == before
    assert not out.exists()
    assert "does not exist, would be created" in r.output
    assert "vey_fld_0000.bin  (size 40 bytes != 2,048" in r.output
    assert "grid.bin" in r.output and "dir_fld_1.bin" in r.output


def test_cli_dry_run_flags_existing_outputs(data_dir):
    assert _bc(data_dir, "--limit", "1").exit_code == 0
    r = _bc(data_dir, "--limit", "2", "--dry-run")
    assert "vex_fld_0000.bin  (existing .zfp would be overwritten)" in r.output
    assert "vex_fld_0001.bin\n" in r.output


def test_cli_field_regex_override(data_dir, tmp_path):
    r = _invoke("batch-compress", data_dir, tmp_path / "o", "--codec", "zfp", "--shape", 4, "--param", "1e-3",
                "--pattern", "*.bin", "--field-regex", r"^(grid|fld_u)\.bin$", "--limit", "all")
    assert r.exit_code == 0, r.output
    assert sorted(os.listdir(tmp_path / "o"))[:2] == ["fld_u.bin.zfp", "fld_u.bin.zfp.meta.json"]


def test_cli_batch_decompress_dry_run_and_run(data_dir, tmp_path):
    out = tmp_path / "c"
    assert _bc(data_dir, out, "--limit", "2").exit_code == 0
    r = _invoke("batch-decompress", out, data_dir, "--dry-run")
    assert r.exit_code == 0
    assert "output is the original source file -- would be refused" in r.output
    r = _invoke("batch-decompress", out)
    assert r.exit_code == 0, r.output
    assert sorted(f for f in os.listdir(out / "decompressed") if f.endswith(".bin")) == [
        "vex_fld_0000.bin", "vex_fld_0001.bin"]
    zfp_size = os.path.getsize(out / "vex_fld_0000.bin.zfp")
    raw_size = os.path.getsize(out / "decompressed" / "vex_fld_0000.bin")
    assert f"{zfp_size:,} -> {raw_size:,} bytes" in r.output


# ---------------------------------------------------------------------------
# --shape parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_args, n", [
    (["512"], 512),
    (["8", "8", "8"], 512),
    (["8,8,8"], 512),
    (["--shape=8,8,8"], 512),
    (["2", "4", "8", "8"], 512),
])
def test_cli_shape_forms(tmp_path, shape_args, n):
    in_path = tmp_path / "f.bin"
    np.zeros(n, np.float32).tofile(in_path)
    out = tmp_path / "f.bin.zfp"
    args = shape_args if shape_args[0].startswith("--") else ["--shape", *shape_args]
    r = _invoke("compress", in_path, out, "--codec", "zfp", *args, "--param", "1e-3", "--json")
    assert r.exit_code == 0, r.output
    assert int(np.prod(json.loads(r.output)["shape"])) == n


def test_cli_shape_before_positionals(tmp_path):
    in_path = tmp_path / "f.bin"
    _field(in_path)
    r = _invoke("compress", "--codec", "zfp", "--shape", 8, 8, 8, "--param", "1e-3", in_path, tmp_path / "o.zfp")
    assert r.exit_code == 0, r.output
    assert (tmp_path / "o.zfp").exists()


@pytest.mark.parametrize("shape_args", [["1", "2", "3", "4", "5"], ["0", "8"], ["a"]])
def test_cli_shape_rejects_bad(tmp_path, shape_args):
    in_path = tmp_path / "f.bin"
    _field(in_path)
    r = _invoke("compress", in_path, tmp_path / "o.zfp", "--codec", "zfp", "--shape", *shape_args, "--param", "1e-3")
    assert r.exit_code == 2
    assert not (tmp_path / "o.zfp").exists()


# ---------------------------------------------------------------------------
# --codec / --mode
# ---------------------------------------------------------------------------


def test_cli_codec_is_required(data_dir):
    r = _invoke("batch-compress", data_dir, "--shape", 8, 8, 8, "--param", "1e-3")
    assert r.exit_code == 2
    assert "--codec" in r.output


def test_cli_mode_must_belong_to_codec(data_dir):
    r = _bc(data_dir, "--mode", "abs")
    assert r.exit_code == 2
    assert "fixed_accuracy" in r.output
    assert not os.path.exists(os.path.join(data_dir, "zfp-compressed"))
