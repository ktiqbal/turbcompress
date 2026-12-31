import glob
import json
import os

import numpy as np
import pytest
from click.testing import CliRunner

import turbcompress.batch
from turbcompress.batch import batch_compress, batch_decompress, select_files
from turbcompress.codecs import get_codec
from turbcompress.cli import cli
from turbcompress.manifest import Manifest
from turbcompress.metadata import FieldMetadata

from .conftest import require

SHAPE = (8, 8, 8)


def _field(path, shape=SHAPE, seed=0):
    arr = np.random.default_rng(seed).random(shape).astype(np.float32)
    arr.ravel(order="F").tofile(path)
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


def test_batch_compress_keeps_going_and_records(data_dir, tmp_path, codec):
    out = str(tmp_path / "out")
    res = batch_compress(data_dir, out, SHAPE, "float32", codec.name, codec.mode, codec.loose, compute_error=True)

    assert res.failed == ["vey_fld_0000.bin"]
    assert len(res.results) == 6
    assert sorted(os.listdir(out)) == sorted(
        [f"vex_fld_{i:04d}.bin{codec.ext}" for i in range(5)]
        + [f"vex_fld_{i:04d}.bin{codec.ext}.meta.json" for i in range(5)]
        + ["manifest.csv", os.path.basename(res.log_path)]
    )  # no .tmp leftovers, nothing for the failed file
    assert all(os.path.exists(r["source_file"]) for r in res.results)  # nothing deleted without delete=True

    log = _log(out)
    assert "vey_fld_0000.bin - - - FAILED: ValueError" in log
    assert "files_ok:         5 / 6" in log
    assert log.rstrip().endswith("status:           complete with failures")

    m = Manifest.load(res.manifest_path)
    assert [e.status for e in m.entries] == ["ok"] * 5 + ["failed"]
    assert m.entries[-1].compression_ratio is None and "values" in m.entries[-1].error
    assert all(0 < e.max_abs_error <= codec.loose for e in m.entries[:5])
    assert {e.run_id for e in m.entries} == {os.path.basename(res.log_path)[4:-4]}
    assert {(e.codec, e.mode, e.param) for e in m.entries} == {(codec.name, codec.mode, codec.loose)}
    codec_version = get_codec(codec.name).version()
    assert {e.codec_version for e in m.entries} == {codec_version}
    assert f"codec:            {codec.name}" in log
    assert f"{codec.name} {codec_version}" in log


def test_batch_compress_default_output_dir_and_complete_status(data_dir, codec):
    res = batch_compress(data_dir, None, SHAPE, "float32", codec.name, codec.mode, codec.loose, limit=2)
    assert res.output_dir == os.path.join(data_dir, f"{codec.name}-compressed")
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


def test_batch_decompress_roundtrip(data_dir, tmp_path, codec):
    out = str(tmp_path / "out")
    batch_compress(data_dir, out, SHAPE, "float32", codec.name, codec.mode, 1e-4, limit=2)
    res = batch_decompress(out)
    assert res.output_dir == os.path.join(out, "decompressed")
    assert res.failed == []
    assert res.selection.skipped == []  # sidecars and manifest are not even glob matches
    for name in ["vex_fld_0000.bin", "vex_fld_0001.bin"]:
        orig = np.fromfile(os.path.join(data_dir, name), np.float32)
        rec = np.fromfile(os.path.join(res.output_dir, name), np.float32)
        assert np.abs(orig - rec).max() <= 1e-4


def test_batch_decompress_refuses_to_overwrite_source(data_dir, tmp_path, codec):
    out = str(tmp_path / "out")
    batch_compress(data_dir, out, SHAPE, "float32", codec.name, codec.mode, codec.loose, limit=1)
    src = os.path.join(data_dir, "vex_fld_0000.bin")
    before = open(src, "rb").read()
    res = batch_decompress(out, data_dir)
    assert res.failed == [f"vex_fld_0000.bin{codec.ext}"]
    assert "refusing to overwrite" in res.results[0]["error"]
    assert open(src, "rb").read() == before


def _mixed_dir(data_dir, tmp_path):
    """zfp-compressed vex_fld_0000/1 and sz3-compressed vex_fld_0002 in one directory."""
    require("sz3")
    out = str(tmp_path / "mixed")
    batch_compress(data_dir, out, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-4, limit=2)
    sel = select_files(data_dir, "vex_fld_0002.bin")
    batch_compress(data_dir, out, SHAPE, "float32", "sz3", "abs", 1e-4, selection=sel)
    return out


def test_batch_decompress_mixed_codecs_uses_each_sidecar(data_dir, tmp_path):
    out = _mixed_dir(data_dir, tmp_path)
    res = batch_decompress(out, limit=None)
    assert res.failed == []
    assert _names(res.selection.files) == ["vex_fld_0000.bin.zfp", "vex_fld_0001.bin.zfp", "vex_fld_0002.bin.sz3"]
    for i in range(3):
        name = f"vex_fld_{i:04d}.bin"
        orig = np.fromfile(os.path.join(data_dir, name), np.float32)
        rec = np.fromfile(os.path.join(res.output_dir, name), np.float32)
        assert 0 < np.abs(orig - rec).max() <= 1e-4
    log = _log(res.output_dir)
    assert f"zfp {get_codec('zfp').version()}" in log and f"sz3 {get_codec('sz3').version()}" in log


def test_batch_decompress_refuses_two_inputs_for_one_output(data_dir, tmp_path):
    # vex_fld_0000.bin.zfp and vex_fld_0000.bin.sz3 would both write vex_fld_0000.bin
    out = _mixed_dir(data_dir, tmp_path)
    sel = select_files(data_dir, "vex_fld_0000.bin")
    batch_compress(data_dir, out, SHAPE, "float32", "sz3", "abs", 1e-4, selection=sel)
    with pytest.raises(ValueError, match=r"vex_fld_0000\.bin\.sz3, vex_fld_0000\.bin\.zfp -> vex_fld_0000\.bin;"):
        batch_decompress(out, limit=None)
    assert not os.path.exists(os.path.join(out, "decompressed"))
    res = batch_decompress(out, pattern="*.sz3")
    assert res.failed == [] and len(res.results) == 2


def test_batch_decompress_missing_sidecar_fails_that_file(data_dir, tmp_path, codec):
    out = str(tmp_path / "out")
    batch_compress(data_dir, out, SHAPE, "float32", codec.name, codec.mode, codec.loose, limit=2)
    os.remove(os.path.join(out, f"vex_fld_0000.bin{codec.ext}.meta.json"))
    res = batch_decompress(out)
    assert res.failed == [f"vex_fld_0000.bin{codec.ext}"]
    assert "meta.json" in res.results[0]["error"]
    assert sorted(os.listdir(res.output_dir)) == sorted([os.path.basename(res.log_path), "vex_fld_0001.bin"])


def test_batch_f_order_float32_roundtrip(tmp_path, codec):
    shape = (16, 8, 12)
    x, y, z = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    d = tmp_path / "data"
    d.mkdir()
    fields = {}
    for i, name in enumerate(["pre", "vex"]):
        arr = (np.sin((6 + i) * x) * np.cos(3 * y) + z).astype(np.float32)
        arr.ravel(order="F").tofile(d / f"{name}_fld_0001.bin")
        fields[f"{name}_fld_0001.bin"] = arr
    res = batch_compress(str(d), None, shape, "float32", codec.name, codec.mode, 1e-4, order="F")
    assert res.failed == []
    dec = batch_decompress(res.output_dir)
    assert dec.failed == []
    for name, arr in fields.items():
        rec = np.fromfile(os.path.join(dec.output_dir, name), np.float32).reshape(shape, order="F")
        assert np.abs(rec - arr).max() <= 1e-4


def test_batch_compress_defaults_to_f_order(data_dir, tmp_path, codec):
    out = str(tmp_path / "out")
    batch_compress(data_dir, out, SHAPE, "float32", codec.name, codec.mode, codec.loose, limit=1)
    assert FieldMetadata.from_json(os.path.join(out, f"vex_fld_0000.bin{codec.ext}.meta.json")).order == "F"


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


def test_cli_batch_roundtrip_per_codec(data_dir, tmp_path, codec):
    r = _invoke("batch-compress", data_dir, "--codec", codec.name, "--shape", 8, 8, 8,
                "--param", codec.loose, "--limit", 2)
    assert r.exit_code == 0, r.output
    out = os.path.join(data_dir, f"{codec.name}-compressed")
    assert sorted(f for f in os.listdir(out) if f.endswith(codec.ext)) == [
        f"vex_fld_{i:04d}.bin{codec.ext}" for i in range(2)]
    r = _invoke("batch-decompress", out)
    assert r.exit_code == 0, r.output
    rec = np.fromfile(os.path.join(out, "decompressed", "vex_fld_0001.bin"), np.float32)
    assert np.abs(rec - np.fromfile(os.path.join(data_dir, "vex_fld_0001.bin"), np.float32)).max() <= codec.loose


def test_cli_batch_decompress_reports_output_clash(data_dir, tmp_path):
    out = _mixed_dir(data_dir, tmp_path)
    sel = select_files(data_dir, "vex_fld_0000.bin")
    batch_compress(data_dir, out, SHAPE, "float32", "sz3", "abs", 1e-4, selection=sel)
    r = _invoke("batch-decompress", out, "--dry-run")
    assert r.exit_code == 0, r.output
    assert "vex_fld_0000.bin.sz3  (same output as vex_fld_0000.bin.zfp -- run would be refused" in r.output
    r = _invoke("batch-decompress", out)
    assert r.exit_code == 1
    assert "several inputs would decompress to the same file" in r.output
    assert not os.path.exists(os.path.join(out, "decompressed"))


def test_cli_mode_must_belong_to_codec(data_dir):
    r = _bc(data_dir, "--mode", "abs")
    assert r.exit_code == 2
    assert "fixed_accuracy" in r.output
    assert not os.path.exists(os.path.join(data_dir, "zfp-compressed"))


# ---------------------------------------------------------------------------
# log_dir
# ---------------------------------------------------------------------------


def test_log_dir_holds_log_and_manifest_in_place(data_dir, tmp_path, codec):
    logs = str(tmp_path / "logs")
    before = set(os.listdir(data_dir))
    res = batch_compress(data_dir, data_dir, SHAPE, "float32", codec.name, codec.mode, codec.loose,
                         log_dir=logs, limit=2)
    assert res.failed == []
    assert set(os.listdir(data_dir)) - before == {
        f"vex_fld_{i:04d}.bin{codec.ext}{m}" for i in range(2) for m in ("", ".meta.json")}
    assert sorted(os.listdir(logs)) == ["manifest.csv", os.path.basename(res.log_path)]
    assert res.manifest_path == os.path.join(logs, "manifest.csv")
    assert f"log_dir:          {logs}" in _log(logs)


def test_explicit_manifest_overrides_log_dir(data_dir, tmp_path):
    manifest = str(tmp_path / "m.csv")
    batch_compress(data_dir, str(tmp_path / "out"), SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3,
                   log_dir=str(tmp_path / "logs"), manifest_path=manifest, limit=1)
    assert os.path.exists(manifest)
    assert not os.path.exists(tmp_path / "logs" / "manifest.csv")


def test_batch_decompress_log_dir(data_dir, tmp_path):
    comp, dec, logs = (str(tmp_path / n) for n in ("c", "d", "logs"))
    batch_compress(data_dir, comp, SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3, limit=2)
    res = batch_decompress(comp, dec, log_dir=logs)
    assert res.failed == []
    assert sorted(os.listdir(dec)) == ["vex_fld_0000.bin", "vex_fld_0001.bin"]
    assert os.listdir(logs) == [os.path.basename(res.log_path)]


def test_cli_log_dir(data_dir, tmp_path):
    comp, dec, logs = (tmp_path / n for n in ("c", "d", "logs"))
    r = _bc(data_dir, comp, "--limit", "2", "--log-dir", logs / "comp")
    assert r.exit_code == 0, r.output
    assert not glob.glob(str(comp / "run_*.txt")) and not (comp / "manifest.csv").exists()
    assert (logs / "comp" / "manifest.csv").exists() and glob.glob(str(logs / "comp" / "run_*.txt"))
    r = _invoke("batch-decompress", comp, dec, "--log-dir", logs / "dec")
    assert r.exit_code == 0, r.output
    assert not glob.glob(str(dec / "run_*.txt")) and glob.glob(str(logs / "dec" / "run_*.txt"))


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


def test_delete_removes_only_verified_sources(data_dir, tmp_path, codec):
    originals = {i: np.fromfile(os.path.join(data_dir, f"vex_fld_{i:04d}.bin"), np.float32) for i in range(5)}
    logs = str(tmp_path / "logs")
    res = batch_compress(data_dir, data_dir, SHAPE, "float32", codec.name, codec.mode, codec.loose,
                         log_dir=logs, delete=True)

    assert res.failed == ["vey_fld_0000.bin"]
    assert res.n_deleted == 5
    left = sorted(f for f in os.listdir(data_dir) if not f.endswith((codec.ext, ".meta.json")))
    assert left == ["dir_fld_1.bin", "fld_u.bin", "grid.bin", "vey_fld_0000.bin"]

    dec = batch_decompress(data_dir, str(tmp_path / "dec"))
    assert dec.failed == []
    for i, orig in originals.items():
        rec = np.fromfile(tmp_path / "dec" / f"vex_fld_{i:04d}.bin", np.float32)
        assert np.abs(rec - orig).max() <= codec.loose

    log = _log(logs)
    assert sum(line.endswith(" ok deleted") for line in log.splitlines()) == 5
    assert "sources_deleted:  5" in log
    assert "delete_source:    True" in log
    assert all(e.max_abs_error is not None for e in Manifest.load(res.manifest_path).entries[:5])


def test_delete_keeps_source_when_error_exceeds_bound(data_dir, tmp_path, monkeypatch):
    real = turbcompress.batch.decompress_bytes
    monkeypatch.setattr(turbcompress.batch, "decompress_bytes", lambda data, meta: real(data, meta) + 2e-3)
    sel = select_files(data_dir, "vex_fld_0000.bin")
    res = batch_compress(data_dir, str(tmp_path / "out"), SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3,
                         selection=sel, delete=True)
    assert res.failed == ["vex_fld_0000.bin"] and res.n_deleted == 0
    assert "exceeds the tolerance" in res.results[0]["error"]
    assert os.path.exists(os.path.join(data_dir, "vex_fld_0000.bin"))


def test_delete_keeps_source_that_changed_during_compression(data_dir, tmp_path, monkeypatch):
    real = turbcompress.batch.compress_file

    def compress_then_modify(in_path, *args):
        meta = real(in_path, *args)
        st = os.stat(in_path)
        os.utime(in_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        return meta

    monkeypatch.setattr(turbcompress.batch, "compress_file", compress_then_modify)
    sel = select_files(data_dir, "vex_fld_0000.bin")
    res = batch_compress(data_dir, str(tmp_path / "out"), SHAPE, "float32", "zfp", "fixed_accuracy", 1e-3,
                         selection=sel, delete=True)
    assert res.failed == ["vex_fld_0000.bin"] and res.n_deleted == 0
    assert "source changed" in res.results[0]["error"]
    assert os.path.exists(os.path.join(data_dir, "vex_fld_0000.bin"))


@pytest.mark.parametrize("codec_name, mode, ghost", [
    ("zfp", "fixed_rate", (0, 0, 0)),
    ("sz3", "rel", (0, 0, 0)),
    ("zfp", "fixed_accuracy", (1, 0, 0)),
])
def test_delete_rejected_before_writing(data_dir, tmp_path, codec_name, mode, ghost):
    require(codec_name)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="--delete"):
        batch_compress(data_dir, str(out), SHAPE, "float32", codec_name, mode, 1e-3, ghost=ghost, delete=True)
    assert not out.exists()

    for extra in ((), ("--dry-run",)):
        r = _invoke("batch-compress", data_dir, out, "--codec", codec_name, "--mode", mode, "--shape", 8, 8, 8,
                    "--param", "1e-3", "--ghost", *ghost, "--delete", *extra)
        assert r.exit_code == 2, r.output
        assert "--delete" in r.output
        assert not out.exists()
    assert len([f for f in os.listdir(data_dir) if f.startswith("vex_")]) == 5


def test_cli_delete_dry_run_then_run(data_dir, tmp_path):
    logs = tmp_path / "logs"
    r = _bc(data_dir, data_dir, "--limit", "2", "--log-dir", logs, "--delete", "--dry-run")
    assert r.exit_code == 0, r.output
    assert "2 source file(s) would be deleted after verification" in r.output
    assert os.path.exists(os.path.join(data_dir, "vex_fld_0000.bin")) and not logs.exists()

    r = _bc(data_dir, data_dir, "--limit", "2", "--log-dir", logs, "--delete")
    assert r.exit_code == 0, r.output
    assert "sources deleted  : 2" in r.output
    assert not os.path.exists(os.path.join(data_dir, "vex_fld_0000.bin"))
    assert not os.path.exists(os.path.join(data_dir, "vex_fld_0001.bin"))
    assert os.path.exists(os.path.join(data_dir, "vex_fld_0002.bin"))


# ---------------------------------------------------------------------------
# std mode
# ---------------------------------------------------------------------------


def test_std_mode_uses_each_files_own_std(tmp_path, codec):
    data = tmp_path / "data"
    data.mkdir()
    scales = {"u": 10.0, "v": 0.5, "p": 1e-3}
    fields = {}
    for name, scale in scales.items():
        fields[name] = (scale * np.random.default_rng(1).standard_normal(SHAPE)).astype(np.float32)
        fields[name].ravel(order="F").tofile(data / f"{name}_fld_0001.bin")

    res = batch_compress(str(data), None, SHAPE, "float32", codec.name, "std", 1e-3, n_workers=2, delete=True)
    assert res.failed == [] and res.n_deleted == 3
    entries = {os.path.basename(e.source_file)[0]: e for e in Manifest.load(res.manifest_path).entries}
    for name, arr in fields.items():
        e = entries[name]
        std = arr.astype(np.float64).std()
        assert (e.mode, e.param) == ("std", 1e-3)
        assert e.field_std == pytest.approx(std)
        assert e.abs_bound == pytest.approx(1e-3 * std)
        assert 0 < e.max_abs_error <= e.abs_bound


def test_std_mode_delete_checks_the_scaled_bound_not_kappa(tmp_path, monkeypatch):
    # std ~ 1e-3, so an error of 1e-5 is within kappa = 1e-3 but above kappa * std ~ 1e-6
    path = tmp_path / "p_fld_0001.bin"
    (1e-3 * np.random.default_rng(0).standard_normal(SHAPE)).ravel(order="F").tofile(path)
    real = turbcompress.batch.decompress_bytes
    monkeypatch.setattr(turbcompress.batch, "decompress_bytes", lambda data, meta: real(data, meta) + 1e-5)
    res = batch_compress(str(tmp_path), None, SHAPE, "float64", "zfp", "std", 1e-3, delete=True)
    assert res.failed == ["p_fld_0001.bin"] and res.n_deleted == 0
    assert path.exists()
