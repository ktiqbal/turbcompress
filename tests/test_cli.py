import json
import os
import re
import tempfile

import numpy as np
import pytest
from click.testing import CliRunner

from turbcompress.cli import cli

from .conftest import require


def _write_field(path, shape=(8, 8, 8)):
    arr = np.random.default_rng(0).random(shape).astype(np.float64)
    arr.ravel(order="F").tofile(path)
    return arr


def test_compress_and_info():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_path = os.path.join(tmpdir, "field.bin.zfp")
        _write_field(in_path)

        result = runner.invoke(
            cli,
            ["compress", in_path, out_path, "--codec", "zfp",
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_accuracy", "--param", "1e-4"],
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(out_path)

        result2 = runner.invoke(cli, ["info", out_path])
        assert result2.exit_code == 0
        assert "fixed_accuracy" in result2.output
        assert "zfp" in result2.output


def test_compress_decompress_roundtrip_cli():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_path = os.path.join(tmpdir, "field.bin.zfp")
        rec_path = os.path.join(tmpdir, "field_rec.bin")
        arr = _write_field(in_path)

        runner.invoke(
            cli,
            ["compress", in_path, out_path, "--codec", "zfp",
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_accuracy", "--param", "1e-6"],
        )
        result = runner.invoke(cli, ["decompress", out_path, rec_path])
        assert result.exit_code == 0, result.output

        rec = np.fromfile(rec_path, dtype=np.float64).reshape(8, 8, 8, order="F")
        assert np.abs(arr - rec).max() < 1e-4


def test_verify_pass():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        _write_field(in_path)

        result = runner.invoke(
            cli,
            ["verify", in_path, "--codec", "zfp",
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_accuracy", "--param", "1e-4",
             "--threshold", "1e-2"],
        )
        assert result.exit_code == 0, result.output
        assert "PASS" in result.output


def test_verify_fail_exits_1():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        _write_field(in_path)

        result = runner.invoke(
            cli,
            ["verify", in_path, "--codec", "zfp",
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_rate", "--param", "0.5",
             "--threshold", "1e-15"],
        )
        assert result.exit_code == 1
        assert "FAIL" in result.output


def test_sweep_writes_csv():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_csv = os.path.join(tmpdir, "sweep.csv")
        _write_field(in_path)

        result = runner.invoke(
            cli,
            ["sweep", in_path, "--codec", "zfp",
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_accuracy",
             "--values", "1e-2", "--values", "1e-3", "--values", "1e-4",
             "--out", out_csv],
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(out_csv)
        with open(out_csv) as f:
            lines = f.readlines()
        assert len(lines) == 4  # header + 3 data rows


def test_info_json_output():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_path = os.path.join(tmpdir, "field.bin.zfp")
        _write_field(in_path)

        runner.invoke(
            cli,
            ["compress", in_path, out_path, "--codec", "zfp",
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_accuracy", "--param", "1e-4"],
        )
        result = runner.invoke(cli, ["info", out_path, "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["shape"] == [8, 8, 8]
        assert (data["codec"], data["mode"]) == ("zfp", "fixed_accuracy")


def _smooth_field(shape=(16, 8, 12)):
    x, y, z = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    return np.sin(3 * x) * np.cos(2 * y) + z


@pytest.mark.parametrize("command", ["verify", "sweep"])
def test_order_f_matches_c_layout(command, codec):
    # The same field stored F-ordered and read with --order F (the default) must
    # compress exactly as the C-ordered copy; reading it as C scrambles it.
    arr = _smooth_field()
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        c_path = os.path.join(tmpdir, "c.bin")
        f_path = os.path.join(tmpdir, "f.bin")
        arr.tofile(c_path)
        arr.ravel(order="F").tofile(f_path)

        def compressed_bytes(path, order):
            common = ["--codec", codec.name, "--shape", "16", "8", "12", "--dtype", "float64",
                      *(["--order", order] if order else []), "--mode", codec.mode, "--json"]
            if command == "verify":
                args = ["verify", path, *common, "--param", "1e-6", "--threshold", "1e-6"]
            else:
                args = ["sweep", path, *common, "--values", "1e-6",
                        "--out", os.path.join(tmpdir, "s.csv")]
            result = runner.invoke(cli, args)
            assert result.exit_code == 0, result.output
            out = json.loads(result.output)
            return (out if command == "verify" else out[0])["compressed_bytes"]

        c_bytes = compressed_bytes(c_path, "C")
        assert compressed_bytes(f_path, "F") == c_bytes
        assert compressed_bytes(f_path, None) == c_bytes
        assert compressed_bytes(f_path, "C") > c_bytes


def test_compress_json_is_the_sidecar(tmp_path):
    in_path = str(tmp_path / "field.bin")
    out_path = str(tmp_path / "field.bin.zfp")
    _write_field(in_path)
    r = CliRunner().invoke(cli, ["compress", in_path, out_path, "--codec", "zfp",
                                 "--shape", "8", "8", "8", "--dtype", "float64",
                                 "--param", "1e-4", "--json"])
    assert r.exit_code == 0, r.output
    with open(out_path + ".meta.json") as f:
        assert json.loads(r.output) == json.load(f)
    assert json.loads(r.output)["order"] == "F"


def test_mode_defaults_to_codec_default(tmp_path, codec):
    in_path = str(tmp_path / "field.bin")
    _write_field(in_path)
    r = CliRunner().invoke(cli, ["verify", in_path, "--codec", codec.name, "--shape", "8", "8", "8",
                                 "--dtype", "float64", "--param", "1e-4", "--threshold", "1e-3", "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["mode"] == codec.mode


def test_sz3_compress_info_decompress(tmp_path):
    require("sz3")
    in_path = str(tmp_path / "field.bin")
    out_path = str(tmp_path / "field.bin.sz3")
    arr = _write_field(in_path)
    runner = CliRunner()
    r = runner.invoke(cli, ["compress", in_path, out_path, "--codec", "sz3", "--shape", "8", "8", "8",
                            "--dtype", "float64", "--mode", "rel", "--param", "1e-3"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli, ["info", out_path])
    assert r.exit_code == 0, r.output
    assert "sz3" in r.output and "rel" in r.output
    r = runner.invoke(cli, ["decompress", out_path, str(tmp_path / "rec.bin")])
    assert r.exit_code == 0, r.output
    rec = np.fromfile(tmp_path / "rec.bin").reshape(arr.shape, order="F")
    assert np.abs(arr - rec).max() <= 1e-3 * (arr.max() - arr.min())


def test_sz3_rejects_zfp_mode(tmp_path):
    require("sz3")
    in_path = str(tmp_path / "field.bin")
    _write_field(in_path)
    r = CliRunner().invoke(cli, ["compress", in_path, str(tmp_path / "o.sz3"), "--codec", "sz3",
                                 "--shape", "8", "8", "8", "--mode", "fixed_accuracy", "--param", "1e-3"])
    assert r.exit_code == 2
    assert "abs, rel, psnr, l2norm" in r.output
    assert not (tmp_path / "o.sz3").exists()


# ---------------------------------------------------------------------------
# tensor-compress / tensor-decompress
# ---------------------------------------------------------------------------


def _tensor_inputs(tmp_path):
    """Packed stress file: xx, xy, xz, yy, yz, zz + one extra array + 24 trailer bytes."""
    from turbcompress import conformation as cf

    from .test_conformation import spd_sample

    shape = (6, 5, 4)
    n = 120
    C = spd_sample(n, L2=3600.0)
    tau = cf.conformation_to_stress(C, 2e-6, cf.peterlin_f(C["xx"] + C["yy"] + C["zz"], cf.Model("fene-p", 3600.0, "L2")))
    path = str(tmp_path / "fls")
    with open(path, "wb") as f:
        for c in ("xx", "xy", "xz", "yy", "yz", "zz"):
            f.write(tau[c].tobytes())
        f.write(np.zeros(n).tobytes() + b"\0" * 24)
    comps = [f"--comp={c}={path}:{k}" for k, c in enumerate(("xx", "xy", "xz", "yy", "yz", "zz"))]
    return comps + ["--shape", "6", "5", "4", "--dtype", "float64", "--arrays-per-file", "7",
                    "--trailer-bytes", "24", "--model", "fene-p", "--L2", "3600", "--modulus", "2e-6",
                    "--tol", "1e-3"]


def test_tensor_compress_verify_and_decompress(tmp_path):
    require("sz3")
    args = _tensor_inputs(tmp_path)
    prefix = str(tmp_path / "out" / "snap")
    res = CliRunner().invoke(cli, ["tensor-compress", prefix, *args, "--codec", "sz3", "--verify"])
    assert res.exit_code == 0, res.output
    assert "plan       : matlog(xx,yy,zz,xy,xz,yz) + trace field + trace correction" in res.output
    assert "verify     : PASS" in res.output
    assert os.path.exists(prefix + ".tensor.json") and os.path.exists(prefix + ".verify.json")
    res = CliRunner().invoke(cli, ["tensor-decompress", prefix + ".tensor.json", str(tmp_path / "rec")])
    assert res.exit_code == 0, res.output
    assert sorted(os.listdir(tmp_path / "rec")) == sorted(f"snap.tau_{c}.bin" for c in ("xx", "yy", "zz", "xy", "xz", "yz"))
    res = CliRunner().invoke(cli, ["tensor-decompress", prefix + ".tensor.json", str(tmp_path / "recC"),
                                   "--output", "conformation"])
    assert res.exit_code == 0, res.output
    assert os.path.exists(tmp_path / "recC" / "snap.C_xx.bin")


def test_tensor_compress_json_output(tmp_path):
    require("zfp")
    res = CliRunner().invoke(cli, ["tensor-compress", str(tmp_path / "s"), *_tensor_inputs(tmp_path),
                                   "--codec", "zfp", "--json"])
    assert res.exit_code == 0, res.output
    d = json.loads(res.stdout)
    assert d["verify"] is None
    assert [f["name"] for f in d["group"]["fields"]][-1] == "trace_u"
    assert (d["group"]["model"], d["group"]["L2"], d["group"]["peterlin"]) == ("fene-p", 3600.0, "L2")
    res = CliRunner().invoke(cli, ["tensor-compress", str(tmp_path / "s3"), *_tensor_inputs(tmp_path),
                                   "--codec", "zfp", "--peterlin", "L2-3", "--json"])
    assert json.loads(res.stdout)["group"]["peterlin"] == "L2-3"


def test_tensor_compress_dry_run_writes_nothing(tmp_path):
    require("sz3")
    args = _tensor_inputs(tmp_path)
    res = CliRunner().invoke(cli, ["tensor-compress", str(tmp_path / "out" / "s"), *args, "--codec", "sz3", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "psi_xx" in res.output and "dry run" in res.output
    assert not os.path.exists(tmp_path / "out")


def _drop(opt):
    def f(args):
        i = args.index(opt)
        return args[:i] + args[i + 2:]
    return f


def _set(opt, value):
    def f(args):
        i = args.index(opt)
        return args[:i + 1] + [value] + args[i + 2:]
    return f


def _add(*extra):
    return lambda args: args + list(extra)


@pytest.mark.parametrize("change,match", [
    (_drop("--L2"), "needs --L2"),
    (_set("--model", "oldroyd-b"), "--L2 and --peterlin only apply"),
    (_drop("--modulus"), "modulus G > 0"),
    (_add("--input", "conformation"), "only used with stress"),
    (_set("--tol", "0"), "tol must be > 0"),
    (_add("--no-trace-field"), "cannot be disabled"),
    (_add("--no-matrix-log", "--no-trace-correction"), "trace correction"),
    (_add("--diag-mode", "independent"), "has no effect"),
    (_add("--comp", "ab=x"), "COMP=FILE"),
    (_add("--comp", "xx=other"), "more than once"),
])
def test_tensor_compress_usage_errors_exit_2(tmp_path, change, match):
    require("sz3")
    args = change(_tensor_inputs(tmp_path))
    res = CliRunner().invoke(cli, ["tensor-compress", str(tmp_path / "s"), *args, "--codec", "sz3"])
    assert res.exit_code == 2, res.output
    assert re.search(match, res.output), res.output
    assert not os.path.exists(tmp_path / "s.tensor.json")


def test_tensor_compress_size_mismatch_exits_1(tmp_path):
    require("sz3")
    args = _tensor_inputs(tmp_path)
    i = args.index("--trailer-bytes")
    args[i + 1] = "16"
    res = CliRunner().invoke(cli, ["tensor-compress", str(tmp_path / "s"), *args, "--codec", "sz3"])
    assert res.exit_code == 1
    assert "bytes" in res.output


def test_tensor_decompress_stress_output_of_conformation_group_exits_2(tmp_path):
    require("sz3")
    path = tmp_path / "xx.bin"
    np.full(24, 2.0).tofile(path)
    res = CliRunner().invoke(cli, ["tensor-compress", str(tmp_path / "s"), f"--comp=xx={path}", "--shape", "2", "3", "4",
                                   "--dtype", "float64", "--input", "conformation", "--model", "oldroyd-b",
                                   "--tol", "1e-3", "--codec", "sz3"])
    assert res.exit_code == 0, res.output
    res = CliRunner().invoke(cli, ["tensor-decompress", str(tmp_path / "s.tensor.json"), str(tmp_path / "r"),
                                   "--output", "stress"])
    assert res.exit_code == 2
    assert not os.path.exists(tmp_path / "r")


def test_cli_import_does_not_load_tensor_modules():
    import subprocess
    import sys

    code = ("import sys, turbcompress.cli; "
            "print(any(m in sys.modules for m in ('turbcompress.conformation', 'turbcompress.tensor_pipeline')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": os.path.join(os.path.dirname(__file__), "..", "src")})
    assert out.stdout.strip() == "False"


def test_verify_threshold_defaults_to_the_bound(tmp_path, codec):
    path = str(tmp_path / "field.bin")
    arr = 0.01 * _write_field(path)
    arr.ravel(order="F").tofile(path)
    base = ["verify", path, "--codec", codec.name, "--shape", "8", "8", "8", "--dtype", "float64", "--json"]
    r = CliRunner().invoke(cli, [*base, "--mode", "std", "--param", "1e-2"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["max_abs_error_threshold"] == out["abs_bound"] == pytest.approx(1e-2 * arr.std())

    # an explicit threshold still wins
    r = CliRunner().invoke(cli, [*base, "--mode", "std", "--param", "1e-2", "--threshold", "1e-12"])
    assert r.exit_code == 1


def test_verify_needs_threshold_without_a_bound(tmp_path):
    path = str(tmp_path / "field.bin")
    _write_field(path)
    r = CliRunner().invoke(cli, ["verify", path, "--codec", "zfp", "--mode", "fixed_rate", "--param", "8",
                                 "--shape", "8", "8", "8", "--dtype", "float64"])
    assert r.exit_code == 2
    assert "--threshold is required" in r.output


def test_compress_and_info_show_std_bound(tmp_path, codec):
    path, out = str(tmp_path / "field.bin"), str(tmp_path / f"field.bin{codec.ext}")
    std = _write_field(path).std()
    r = CliRunner().invoke(cli, ["compress", path, out, "--codec", codec.name, "--mode", "std", "--param", "1e-3",
                                 "--shape", "8", "8", "8", "--dtype", "float64"])
    assert r.exit_code == 0, r.output
    assert f"field std {std:.6g} -> max abs error {1e-3 * std:.6g}" in r.output
    r = CliRunner().invoke(cli, ["info", out])
    assert "Abs bound" in r.output and "Field std" in r.output
