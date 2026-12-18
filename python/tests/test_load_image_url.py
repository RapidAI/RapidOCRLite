import gzip
import zlib
from io import BytesIO

import numpy as np
import pytest
import requests
from PIL import Image
from urllib3.response import HTTPResponse

from rapidocr.utils.load_image import LoadImage, LoadImageError


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.fromarray(np.array([[0, 128], [255, 64]], dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


@pytest.mark.parametrize(
    "encoding,compress", [("gzip", gzip.compress), ("deflate", zlib.compress)]
)
def test_url_content_encoding(monkeypatch, encoding, compress):
    data = _png_bytes()
    response = requests.Response()
    response.status_code = 200
    response.raw = HTTPResponse(
        body=BytesIO(compress(data)),
        headers={"Content-Encoding": encoding},
        preload_content=False,
        decode_content=False,
    )
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response)

    loader = LoadImage()
    np.testing.assert_array_equal(
        loader("https://example.org/image.jpg"), loader(data)
    )


def test_url_http_error_raises_load_image_error(monkeypatch):
    url = "https://example.org/missing.jpg"
    response = requests.Response()
    response.status_code = 404
    response.url = url
    response.raw = HTTPResponse(body=BytesIO(b""), preload_content=False)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response)

    with pytest.raises(LoadImageError) as exc_info:
        LoadImage()(url)

    assert str(exc_info.value).startswith("Failed to load image from URL")
    assert isinstance(exc_info.value.__cause__, requests.HTTPError)


def test_url_request_error_raises_load_image_error(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise requests.Timeout("timed out")

    monkeypatch.setattr(requests, "get", raise_timeout)

    with pytest.raises(LoadImageError) as exc_info:
        LoadImage()("https://example.org/slow.jpg")

    assert str(exc_info.value).startswith("Failed to load image from URL")
    assert isinstance(exc_info.value.__cause__, requests.Timeout)
