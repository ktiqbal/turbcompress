from dataclasses import dataclass

import pytest

from turbcompress.codecs import CodecUnavailable, extension, get_codec


@dataclass(frozen=True)
class CodecCase:
    name: str
    mode: str
    tight: float  # an absolute error bound
    loose: float  # a looser absolute error bound, for small but lossy files

    @property
    def ext(self) -> str:
        return extension(self.name)


CASES = [
    CodecCase("zfp", "fixed_accuracy", 1e-6, 1e-3),
    CodecCase("sz3", "abs", 1e-6, 1e-3),
]


def require(name: str) -> None:
    try:
        get_codec(name)
    except CodecUnavailable as e:
        pytest.skip(str(e))


@pytest.fixture(params=CASES, ids=[c.name for c in CASES])
def codec(request) -> CodecCase:
    require(request.param.name)
    return request.param
