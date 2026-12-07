import io

import numpy as np
import pytest
from PIL import Image

from rapidocr.utils.load_image import LoadImage, LoadImageError, _rgba_to_rgb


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


def test_rgba_background_ignores_semi_transparent_pixels():
    # main 524954e. A bright, faint halo must not flip the background to black.
    # LoadImage returns packed RGB here (main returns BGR); channels are equal.
    rgba = np.full((10, 10, 4), 255, dtype=np.uint8)
    rgba[..., :3] = (250, 250, 250)
    rgba[..., 3] = 10
    rgba[4:6, 4:6, :3] = (30, 30, 30)
    rgba[4:6, 4:6, 3] = 255

    result = LoadImage()(rgba)

    assert result[0, 0].tolist() == [254, 254, 254]  # white background
    assert result[4, 4].tolist() == [30, 30, 30]  # opaque dark text


def test_rgba_background_uses_most_opaque_pixels_without_opaque_data():
    rgba = np.full((10, 10, 4), 255, dtype=np.uint8)
    rgba[..., :3] = (250, 250, 250)
    rgba[..., 3] = 10
    rgba[4:6, 4:6, :3] = (30, 30, 30)
    rgba[4:6, 4:6, 3] = 128

    result = LoadImage()(rgba)

    assert result[0, 0].min() - result[4, 4].max() > 80


def test_rgba_bg_color_override():
    rgba = np.array([[[200, 200, 200, 128]]], dtype=np.uint8)

    default = _rgba_to_rgb(rgba)
    overridden = _rgba_to_rgb(rgba, bg_color=(255, 255, 255))

    assert default[0, 0, 0] == 100  # brightest alpha pixel is bright → black bg
    assert overridden[0, 0, 0] == 227


def test_bright_rgba_uses_black_background():
    rgba = np.array([[[255, 255, 255, 128]]], dtype=np.uint8)

    result = LoadImage()(rgba)

    assert result[0, 0].tolist() == [128, 128, 128]


@pytest.mark.parametrize("bg_color", [(255, 255), (0, 0, 0, 0), (0, 300, 0)])
def test_rgba_rejects_invalid_bg_color(bg_color):
    rgba = np.array([[[200, 200, 200, 128]]], dtype=np.uint8)

    with pytest.raises(LoadImageError, match="bg_color must be a 3-tuple"):
        _rgba_to_rgb(rgba, bg_color=bg_color)


def test_rgba_rejects_non_uint8_input():
    rgba = np.array([[[200, 200, 200, 128]]], dtype=np.uint16)

    with pytest.raises(LoadImageError, match="Expected an 8-bit RGBA image"):
        _rgba_to_rgb(rgba)

