import json
import os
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
