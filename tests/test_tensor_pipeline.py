import json
import os

import numpy as np
import pytest

from turbcompress import conformation as cf
from turbcompress import tensor_pipeline as tp
from turbcompress.io import RawLayout
from turbcompress.metadata import FieldMetadata, TensorMetadata, metadata_path_for
from turbcompress.tensor_pipeline import ComponentSource, TensorJob, compress_tensor, decompress_tensor

from .test_conformation import spd_sample

SHAPE = (10, 8, 6)
N = int(np.prod(SHAPE))
L2 = 3600.0
G = 2.2e-6
FENE = cf.Model("fene-p", L2, "L2")
OLDB = cf.Model("oldroyd-b")
PACKED_ORDER = ("xx", "xy", "xz", "yy", "yz", "zz")


def _grid(flat, order="F"):
    return {c: v.reshape(SHAPE, order=order) for c, v in flat.items()}


def _packed_stress(tmp_path, seed=0):
    """Wi16-like: all 6 stress components + an extra array + 24 trailer bytes in one file."""
    C = _grid(spd_sample(N, L2=L2, seed=seed))
    tau = cf.conformation_to_stress(C, G, cf.peterlin_f(C["xx"] + C["yy"] + C["zz"], FENE))
    path = str(tmp_path / "fls")
    with open(path, "wb") as f:
        for c in PACKED_ORDER:
            f.write(tau[c].ravel(order="F").tobytes())
        f.write(np.zeros(N).tobytes())
        f.write(np.array([1.0, 2.0, 3.0]).tobytes())
    sources = {c: ComponentSource(path, k) for k, c in enumerate(PACKED_ORDER)}
    return C, tau, sources, RawLayout(SHAPE, "float64", "F", arrays_per_file=7, trailer_bytes=24)


def _split_files(tmp_path, comps, values, dtype="float64", order="F"):
    """Judac-like: one raw file per component."""
    sources = {}
    for c in comps:
        path = str(tmp_path / f"{c}_fld.bin")
        values[c].astype(dtype).ravel(order=order).tofile(path)
        sources[c] = ComponentSource(path)
    return sources, RawLayout(SHAPE, dtype, order)


def _read(path, dtype="float64", order="F"):
    return np.fromfile(path, dtype=dtype).reshape(SHAPE, order=order)


def test_packed_stress_fene_p_roundtrip(tmp_path, codec):
    C, tau, sources, layout = _packed_stress(tmp_path)
    job = TensorJob(sources, layout, "stress", FENE, G, 1e-3, codec.name)
    out = str(tmp_path / "out" / "snap")
    group, report = compress_tensor(out, job, verify=True)
    assert report["passed"], report
    assert report["plan"] == "matlog(xx,yy,zz,xy,xz,yz) + trace field + trace correction"
    assert set(report["stress_error_stats"]) == set(cf.ALL6)
    assert group.counts == {"nonpositive_A_diag": 0, "floored_eigenvalues": 0, "clipped_trace": 0}
    assert json.load(open(out + ".verify.json"))["passed"]
    for f in group.fields:
        assert FieldMetadata.from_json(metadata_path_for(str(tmp_path / "out" / f.file))).param == f.eps

    paths = decompress_tensor(out + ".tensor.json", str(tmp_path / "rec"))
    assert sorted(os.path.basename(p) for p in paths.values()) == sorted(f"snap.tau_{c}.bin" for c in cf.ALL6)
    Cpaths = decompress_tensor(out + ".tensor.json", str(tmp_path / "recC"), output="conformation")
    Cr = {c: _read(p) for c, p in Cpaths.items()}
    lam = np.linalg.eigvalsh(cf.assemble(C))
    lam_r = np.linalg.eigvalsh(cf.assemble(Cr))
    assert (np.abs(lam_r - lam) / lam).max() <= (1 + 1e-3) ** 3 - 1
    f_r = cf.peterlin_f(Cr["xx"] + Cr["yy"] + Cr["zz"], FENE)
    tau_expected = cf.conformation_to_stress(Cr, G, f_r)
    for c in cf.ALL6:
        np.testing.assert_allclose(_read(paths[c]), tau_expected[c], rtol=1e-9, atol=1e-9 * G)


def test_split_conformation_float32_roundtrip(tmp_path, codec):
    comps = ("xx", "yy", "zz", "yz")
    C = _grid(spd_sample(N, L2=L2, seed=1))
    sources, layout = _split_files(tmp_path, comps, C, dtype="float32")
    job = TensorJob(sources, layout, "conformation", FENE, None, 1e-2, codec.name)
    out = str(tmp_path / "snap")
    group, report = compress_tensor(out, job, verify=True)
    assert report["passed"], report
    assert report["plan"] == "trace_comp(xx,yy,zz) + atanh_corr(yz)"
    assert [f.name for f in group.fields] == ["trace_u", "alr_xx", "alr_yy", "atanh_r_yz"]
    assert group.original_bytes == 4 * N * 4
    paths = decompress_tensor(out + ".tensor.json", str(tmp_path / "rec"))
    for c in comps:
        assert os.path.getsize(paths[c]) == N * 4
        assert paths[c].endswith(f"snap.C_{c}.bin")
    C32 = {c: C[c].astype(np.float32).astype(np.float64) for c in comps}
    for c in ("xx", "yy", "zz"):
        rec = _read(paths[c], "float32")
        assert (np.abs(rec - C32[c]) / C32[c]).max() <= 1e-2 + 1e-6


def test_oldroyd_b_stress_c_order_log_and_asinh(tmp_path, codec):
    C = _grid(spd_sample(N, seed=2), order="C")
    tau = cf.conformation_to_stress(C, G, 1.0)
    sources, layout = _split_files(tmp_path, ("xx", "xy"), tau, order="C")
    job = TensorJob(sources, layout, "stress", OLDB, G, 1e-3, codec.name)
    _, report = compress_tensor(str(tmp_path / "s"), job, verify=True)
    assert report["passed"] and report["plan"] == "log(xx) + asinh(xy)"
    paths = decompress_tensor(str(tmp_path / "s.tensor.json"), str(tmp_path / "rec"), output="conformation")
    rec = _read(paths["xx"], order="C")
    assert (np.abs(rec - C["xx"]) / C["xx"]).max() <= 1e-3


def test_off_diagonals_only(tmp_path, codec):
    C = _grid(spd_sample(N, seed=3))
    sources, layout = _split_files(tmp_path, ("xy", "yz"), C)
    job = TensorJob(sources, layout, "conformation", OLDB, None, 1e-3, codec.name)
    _, report = compress_tensor(str(tmp_path / "s"), job, verify=True)
    assert report["passed"] and report["plan"] == "asinh(xy,yz)"


def _field_bytes(prefix, group):
    return {f.name: open(os.path.join(os.path.dirname(prefix), f.file), "rb").read() for f in group.fields}


def test_chunking_gives_identical_results(tmp_path, codec):
    _, _, sources, layout = _packed_stress(tmp_path)
    job = TensorJob(sources, layout, "stress", FENE, G, 1e-3, codec.name)
    results = []
    layer = SHAPE[0] * SHAPE[1]
    for compress_slab, decompress_slab in ((N, layer), (2 * layer, N), (layer, 4 * layer)):
        prefix = str(tmp_path / f"s{compress_slab}" / "snap")
        group, _ = compress_tensor(prefix, job, slab_points=compress_slab)
        paths = decompress_tensor(prefix + ".tensor.json", str(tmp_path / f"r{compress_slab}"),
                                  slab_points=decompress_slab)
        results.append((_field_bytes(prefix, group), {c: open(p, "rb").read() for c, p in paths.items()}))
    for other in results[1:]:
        assert other == results[0]


def test_verify_fails_when_bound_is_not_met(tmp_path, codec, monkeypatch):
    C = _grid(spd_sample(N, seed=4))
    sources, layout = _split_files(tmp_path, ("xx", "yy"), C)
    real = tp.compress_array
    monkeypatch.setattr(tp, "compress_array", lambda a, out, codec_, mode, param, **kw: real(a, out, codec_, mode, param * 1000, **kw))
    job = TensorJob(sources, layout, "conformation", OLDB, None, 1e-3, codec.name)
    _, report = compress_tensor(str(tmp_path / "s"), job, verify=True)
    assert not report["passed"]
    assert not report["transformed"]["log_xx"]["passed"]
    assert not report["bounds"]["diag_max_rel_error"]["passed"]


def test_non_finite_input_writes_nothing(tmp_path, codec):
    C = _grid(spd_sample(N, seed=5))
    C["yy"] = C["yy"].copy()
    C["yy"][3, 2, 1] = np.nan
    sources, layout = _split_files(tmp_path, ("xx", "yy"), C)
    job = TensorJob(sources, layout, "conformation", OLDB, None, 1e-3, codec.name)
    with pytest.raises(ValueError, match="yy has non-finite"):
        compress_tensor(str(tmp_path / "out" / "s"), job)
    assert not os.path.exists(tmp_path / "out")


def test_group_file_is_written_last_and_stale_one_removed(tmp_path, codec, monkeypatch):
    C = _grid(spd_sample(N, seed=6))
    sources, layout = _split_files(tmp_path, ("xx", "yy"), C)
    job = TensorJob(sources, layout, "conformation", OLDB, None, 1e-3, codec.name)
    prefix = str(tmp_path / "s")
    compress_tensor(prefix, job)
    assert os.path.exists(prefix + ".tensor.json")
    calls = []
    real = tp.compress_array

    def failing(*a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real(*a, **kw)

    monkeypatch.setattr(tp, "compress_array", failing)
    with pytest.raises(RuntimeError):
        compress_tensor(prefix, job)
    assert not os.path.exists(prefix + ".tensor.json")


def test_input_floors_are_counted_in_group(tmp_path, codec):
    C = _grid(spd_sample(N, seed=7))
    C["xx"] = C["xx"].copy()
    C["xx"][0, 0, 0] = -1.0
    sources, layout = _split_files(tmp_path, ("xx", "yy", "xy"), C)
    job = TensorJob(sources, layout, "conformation", OLDB, None, 1e-3, codec.name)
    group, _ = compress_tensor(str(tmp_path / "s"), job)
    assert group.counts["floored_diagonals"] == 1
    assert group.input_stats["min_diagonal"] == -1.0


@pytest.fixture
def compressed_group(tmp_path, codec):
    C = _grid(spd_sample(N, seed=8))
    sources, layout = _split_files(tmp_path, ("xx", "yy", "xy"), C)
    job = TensorJob(sources, layout, "conformation", OLDB, None, 1e-3, codec.name)
    group, _ = compress_tensor(str(tmp_path / "snap"), job)
    return str(tmp_path / "snap.tensor.json"), group


def test_tampered_field_file_is_rejected(tmp_path, compressed_group):
    group_path, group = compressed_group
    path = tmp_path / group.fields[0].file
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="checksum"):
        decompress_tensor(group_path, str(tmp_path / "rec"))
    assert not os.path.exists(tmp_path / "rec")


def test_sidecar_mismatch_is_rejected(tmp_path, compressed_group):
    group_path, group = compressed_group
    side = metadata_path_for(str(tmp_path / group.fields[1].file))
    d = json.load(open(side))
    d["param"] *= 2
    json.dump(d, open(side, "w"))
    with pytest.raises(ValueError, match="sidecar does not match"):
        decompress_tensor(group_path, str(tmp_path / "rec"))


def test_recorded_eps_mismatch_is_rejected(tmp_path, compressed_group):
    group_path, _ = compressed_group
    d = json.load(open(group_path))
    d["fields"][0]["eps"] *= 2
    json.dump(d, open(group_path, "w"))
    with pytest.raises(ValueError, match="do not match the routing"):
        decompress_tensor(group_path, str(tmp_path / "rec"))


def test_stress_output_refused_for_conformation_group(tmp_path, compressed_group):
    group_path, _ = compressed_group
    with pytest.raises(ValueError, match="needs a modulus"):
        decompress_tensor(group_path, str(tmp_path / "rec"), output="stress")


def test_decompress_refuses_to_overwrite_a_source(tmp_path, codec):
    C = _grid(spd_sample(N, seed=9))
    path = tmp_path / "snap.C_xx.bin"
    C["xx"].ravel(order="F").tofile(path)
    job = TensorJob({"xx": ComponentSource(str(path))}, RawLayout(SHAPE, "float64"), "conformation",
                    OLDB, None, 1e-3, codec.name)
    compress_tensor(str(tmp_path / "snap"), job)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="overwrite source"):
        decompress_tensor(str(tmp_path / "snap.tensor.json"), str(tmp_path))
    assert path.read_bytes() == before


def _job(**kw):
    d = dict(sources={c: ComponentSource("/x", k) for k, c in enumerate(cf.ALL6)},
             layout=RawLayout(SHAPE, "float64", arrays_per_file=6), quantity="stress", model=FENE,
             modulus=G, tol=1e-3, codec="sz3")
    d.update(kw)
    return TensorJob(**d)


@pytest.mark.parametrize("kw,match", [
    (dict(tol=0.0), "tol"),
    (dict(quantity="velocity"), "quantity"),
    (dict(modulus=None), "modulus G > 0"),
    (dict(modulus=-1.0), "modulus G > 0"),
    (dict(quantity="conformation"), "only used with stress"),
    (dict(sources={c: ComponentSource("/x", k) for k, c in enumerate(("xx", "yy", "xy"))}), "all three diagonal"),
    (dict(trace_field=False), "cannot be disabled"),
    (dict(sources={"xx": ComponentSource("/x", 6)}, model=OLDB), "out of range"),
    (dict(sources={"xx": ComponentSource("/x", 0), "yy": ComponentSource("/x", 0)}, model=OLDB), "both point"),
    (dict(use_matrix_log=False, diag_mode="trace-comp", trace_correction=True), "trace correction"),
])
def test_check_settings_rejects(kw, match):
    with pytest.raises(ValueError, match=match):
        tp.check_settings(_job(**kw))


def test_check_inputs_rejects_size_mismatch_and_missing(tmp_path):
    path = tmp_path / "a.bin"
    np.zeros(N + 1).tofile(path)
    job = _job(sources={"xx": ComponentSource(str(path))}, layout=RawLayout(SHAPE, "float64"), model=OLDB)
    with pytest.raises(ValueError, match="bytes"):
        tp.check_inputs(job)
    job = _job(sources={"xx": ComponentSource(str(tmp_path / "nope"))}, layout=RawLayout(SHAPE, "float64"), model=OLDB)
    with pytest.raises(FileNotFoundError):
        tp.check_inputs(job)


def test_group_records_requested_settings_and_resolved_plan(tmp_path, codec):
    _, _, sources, layout = _packed_stress(tmp_path)
    job = TensorJob(sources, layout, "stress", FENE, G, 1e-3, codec.name, trace_correction=False)
    compress_tensor(str(tmp_path / "s"), job)
    g = TensorMetadata.from_json(str(tmp_path / "s.tensor.json"))
    assert (g.trace_field, g.trace_correction) == (None, False)
    assert g.plan == {c: "matlog" for c in cf.ALL6}
    assert g.sources["yy"] == {"path": os.path.abspath(sources["yy"].path), "index": 3}
    _, p, _ = tp.load_group(str(tmp_path / "s.tensor.json"))
    assert p.trace_field and not p.trace_correction
