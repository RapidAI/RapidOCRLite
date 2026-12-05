import io

import numpy as np
import pytest
from PIL import Image

from rapidocr.utils.load_image import LoadImage


def _la_image_and_expected():
    img = Image.new("LA", (5, 1))
    img.putdata([(64, 0), (64, 128), (128, 128), (64, 255), (64, 1)])
    white = Image.new("RGBA", img.size, "white")
    expected = Image.alpha_composite(white, img.convert("RGBA")).convert("RGB")
    return img, np.asarray(expected)


@pytest.mark.parametrize("input_type", ["pil", "bytes", "ndarray"])
def test_grayscale_alpha_blends_with_white(input_type):
    # main #782. LoadImage returns packed RGB here (main returns BGR);
    # for LA images the three channels are equal, so either layout matches.
    img, expected = _la_image_and_expected()
    if input_type == "pil":
        source = img
    elif input_type == "bytes":
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        source = buf.getvalue()
    else:
        source = np.asarray(img)
    result = LoadImage()(source)
    np.testing.assert_array_equal(result, expected)


def test_grayscale_alpha_blends_with_white_all_pairs():
    gray, alpha = np.meshgrid(
        np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8), indexing="ij"
    )
    la = np.dstack([gray, alpha])
    img = Image.fromarray(la, mode="LA")
    result = LoadImage()(img)
    white = Image.new("RGBA", img.size, "white")
    expected = Image.alpha_composite(white, img.convert("RGBA")).convert("RGB")
    np.testing.assert_array_equal(result, np.asarray(expected))
