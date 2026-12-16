import numpy as np
import numpy.testing as npt
import pytest

from hdf5dict import HDF5Dict


@pytest.mark.parametrize(
    "value",
    [
        3,
        2.5,
        True,
        "hello",
        None,
        ["a", "b"],
        [1, "a"],
        [],
        {"x": 1, "y": "z"},
    ],
)
def test_roundtrip_python_values(tmp_path, value):
    f = tmp_path / "t.h5"
    HDF5Dict().save_dict(f, {"v": value})
    out = HDF5Dict().load_dict(f)["v"]
    assert out == value
    assert type(out) is type(value)


@pytest.mark.parametrize(
    "value, expected_type",
    [(np.int64(7), int), (np.float32(1.5), float), (np.bool_(True), bool)],
)
def test_numpy_scalars_come_back_as_python(tmp_path, value, expected_type):
    f = tmp_path / "t.h5"
    HDF5Dict().save_dict(f, {"v": value})
    out = HDF5Dict().load_dict(f)["v"]
    assert out == value
    assert type(out) is expected_type


@pytest.mark.parametrize("value", [np.arange(5.0), np.ones((3, 4)), np.array(3.0)])
def test_roundtrip_arrays(tmp_path, value):
    f = tmp_path / "t.h5"
    HDF5Dict().save_dict(f, {"v": value})
    npt.assert_array_equal(HDF5Dict().load_dict(f)["v"], value)


def test_sequences_of_arrays(tmp_path):
    f = tmp_path / "t.h5"
    data = {"l": [np.zeros(2), np.ones(3)], "t": (np.zeros(2), np.ones(3))}
    HDF5Dict().save_dict(f, data)
    out = HDF5Dict().load_dict(f)
    assert isinstance(out["l"], list)
    assert isinstance(out["t"], tuple)
    for k, seq in data.items():
        for a, b in zip(out[k], seq, strict=True):
            npt.assert_array_equal(a, b)


def test_nested_dict_with_array(tmp_path):
    f = tmp_path / "t.h5"
    HDF5Dict().save_dict(f, {"d": {"a": np.arange(3), "b": 2}})
    out = HDF5Dict().load_dict(f)["d"]
    npt.assert_array_equal(out["a"], np.arange(3))
    assert out["b"] == 2


def test_load_dict_keys(tmp_path):
    f = tmp_path / "t.h5"
    HDF5Dict().save_dict(f, {"arr": np.arange(2), "s": 4, "name": "x"})
    out = HDF5Dict().load_dict(f, keys=["arr"])
    assert list(out) == ["arr"]


def test_load_item(tmp_path):
    f = tmp_path / "t.h5"
    HDF5Dict().save_dict(f, {"d": {"a": np.arange(3)}, "s": 4})
    h5 = HDF5Dict()
    npt.assert_array_equal(h5.load_item(f, "d/a"), np.arange(3))
    assert h5.load_item(f, "/::s") == 4
    with HDF5Dict() as opened:
        opened.open(f)
        npt.assert_array_equal(opened.load_item(None, "d/a"), np.arange(3))


def test_save_load_array(tmp_path):
    f = tmp_path / "t.h5"
    HDF5Dict().save_array(f, np.arange(4))
    npt.assert_array_equal(HDF5Dict().load_array(f), np.arange(4))
