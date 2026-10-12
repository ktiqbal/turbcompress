import json
import os
import tempfile

import numpy as np
import pytest
from click.testing import CliRunner

from turbcompress.cli import cli


def _write_field(path, shape=(8, 8, 8)):
    arr = np.random.default_rng(0).random(shape).astype(np.float64)
    arr.tofile(path)
    return arr


def test_compress_and_info():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_path = os.path.join(tmpdir, "field.bin.zfp")
        _write_field(in_path)

        result = runner.invoke(
            cli,
            ["compress", in_path, out_path,
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_accuracy", "--param", "1e-4"],
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(out_path)

        result2 = runner.invoke(cli, ["info", out_path])
        assert result2.exit_code == 0
        assert "fixed_accuracy" in result2.output


def test_compress_decompress_roundtrip_cli():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        out_path = os.path.join(tmpdir, "field.bin.zfp")
        rec_path = os.path.join(tmpdir, "field_rec.bin")
        arr = _write_field(in_path)

        runner.invoke(
            cli,
            ["compress", in_path, out_path,
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_accuracy", "--param", "1e-6"],
        )
        result = runner.invoke(cli, ["decompress", out_path, rec_path])
        assert result.exit_code == 0, result.output

        rec = np.fromfile(rec_path, dtype=np.float64).reshape(8, 8, 8)
        assert np.abs(arr - rec).max() < 1e-4


def test_verify_pass():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "field.bin")
        _write_field(in_path)

        result = runner.invoke(
            cli,
            ["verify", in_path,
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
            ["verify", in_path,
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
            ["sweep", in_path,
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
            ["compress", in_path, out_path,
             "--shape", "8", "8", "8", "--dtype", "float64",
             "--mode", "fixed_accuracy", "--param", "1e-4"],
        )
        result = runner.invoke(cli, ["info", out_path, "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["shape"] == [8, 8, 8]
        assert data["zfp_mode"] == "fixed_accuracy"


def _smooth_field(shape=(16, 8, 12)):
    x, y, z = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    return np.sin(3 * x) * np.cos(2 * y) + z


@pytest.mark.parametrize("command", ["verify", "sweep"])
def test_order_f_matches_c_layout(command):
    # The same field stored F-ordered and read with --order F must compress
    # exactly as the C-ordered copy; reading it as C scrambles it.
    arr = _smooth_field()
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        c_path = os.path.join(tmpdir, "c.bin")
        f_path = os.path.join(tmpdir, "f.bin")
        arr.tofile(c_path)
        arr.ravel(order="F").tofile(f_path)

        def compressed_bytes(path, order):
            common = ["--shape", "16", "8", "12", "--dtype", "float64",
                      "--order", order, "--mode", "fixed_accuracy", "--json"]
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
        assert compressed_bytes(f_path, "C") > c_bytes
