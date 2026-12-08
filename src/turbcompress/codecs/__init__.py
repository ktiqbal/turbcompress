"""Codec registry.

Each codec is a module turbcompress.codecs.<name> exposing MODES, DEFAULT_MODE,
ABSOLUTE_BOUND_MODES (modes whose param is a guaranteed max absolute error),
compress(array, mode, param) -> bytes, decompress(data, shape, dtype) -> ndarray,
version() -> str and error_grows_with_param(mode) -> bool. Modules are imported
on first use, so a codec whose library is not installed only fails when used.
"""
from __future__ import annotations

import importlib
from types import ModuleType

# name -> extension of its compressed files
_EXTENSIONS = {
    "zfp": ".zfp",
    "sz3": ".sz3",
}


class CodecUnavailable(RuntimeError):
    pass


def codec_names() -> list[str]:
    return list(_EXTENSIONS)


def extension(name: str) -> str:
    _check_name(name)
    return _EXTENSIONS[name]


def get_codec(name: str) -> ModuleType:
    _check_name(name)
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ImportError as e:
        raise CodecUnavailable(
            f"codec {name!r} needs a library that is not installed ({e}); "
            f"install it with: pip install -e '.[{name}]'"
        ) from e


def check_mode(name: str, mode: str) -> None:
    modes = get_codec(name).MODES
    if mode not in modes:
        raise ValueError(f"{name} has no mode {mode!r}; choose from {', '.join(modes)}")


def has_absolute_bound(name: str, mode: str) -> bool:
    return mode in get_codec(name).ABSOLUTE_BOUND_MODES


def _check_name(name: str) -> None:
    if name not in _EXTENSIONS:
        raise ValueError(f"unknown codec {name!r}; choose from {', '.join(_EXTENSIONS)}")
