"""Codec registry.

Each codec is a module turbcompress.codecs.<name> exposing MODES, DEFAULT_MODE,
ABSOLUTE_BOUND_MODES (modes whose param is a guaranteed max absolute error),
compress(array, mode, param) -> bytes, decompress(data, shape, dtype) -> ndarray,
version() -> str and error_grows_with_param(mode) -> bool. Modules are imported
on first use, so a codec whose library is not installed only fails when used.

STD_MODE is not a codec mode: it works with every codec that has an absolute-bound
mode, and pipeline.resolve_mode turns it into that mode before the codec is called.
"""
from __future__ import annotations

import importlib
from types import ModuleType

# name -> extension of its compressed files
_EXTENSIONS = {
    "zfp": ".zfp",
    "sz3": ".sz3",
}


# param is kappa_eps; the absolute error bound is kappa_eps * std(field)
STD_MODE = "std"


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


def available_modes(name: str) -> tuple[str, ...]:
    c = get_codec(name)
    return (*c.MODES, STD_MODE) if c.ABSOLUTE_BOUND_MODES else tuple(c.MODES)


def check_mode(name: str, mode: str) -> None:
    modes = available_modes(name)
    if mode not in modes:
        raise ValueError(f"{name} has no mode {mode!r}; choose from {', '.join(modes)}")


def has_absolute_bound(name: str, mode: str) -> bool:
    absolute = get_codec(name).ABSOLUTE_BOUND_MODES
    return mode in absolute or (mode == STD_MODE and bool(absolute))


def error_grows_with_param(name: str, mode: str) -> bool:
    check_mode(name, mode)
    return mode == STD_MODE or get_codec(name).error_grows_with_param(mode)


def _check_name(name: str) -> None:
    if name not in _EXTENSIONS:
        raise ValueError(f"unknown codec {name!r}; choose from {', '.join(_EXTENSIONS)}")
