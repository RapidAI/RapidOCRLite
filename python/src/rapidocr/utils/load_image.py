"""Image inputs accepted by rapidocr 3.x: path, URL, bytes, ndarray, PIL, memory, raw memory."""

from __future__ import annotations

import ctypes
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import requests
from PIL import Image, ImageOps


class LoadImageError(Exception):
    pass


class MemoryImage:
    """Encoded image passed by address and byte length, as on ``main``."""

    def __init__(self, address: int, length: int):
        self.address = address
        self.length = length


class RawMemoryImage:
    """Metadata needed to read an uncompressed pixel buffer by address, as on ``main``."""

    def __init__(
        self,
        address: int,
        length: int,
        width: int,
        height: int,
        pixel_format: str = "BGRA",
        stride: Optional[int] = None,
        bottom_up: bool = False,
    ):
        self.address = address
        self.length = length
        self.width = width
        self.height = height
        self.pixel_format = pixel_format
        self.stride = stride
        self.bottom_up = bottom_up


InputType = Union[
    str, np.ndarray, bytes, Path, Image.Image, MemoryImage, RawMemoryImage
]

_RAW_CHANNELS = {
    "GRAY": 1,
    "GRAY8": 1,
    "BGR": 3,
    "BGR24": 3,
    "RGB": 3,
    "RGB24": 3,
    "BGRA": 4,
    "BGRA32": 4,
    "BGRX": 4,
    "RGBA": 4,
    "RGBA32": 4,
    "RGBX": 4,
}


class LoadImage:
    def __call__(self, img: InputType) -> np.ndarray:
        if img is None or not isinstance(img, (str, Path, bytes, bytearray, np.ndarray, Image.Image, MemoryImage, RawMemoryImage)):
            raise LoadImageError(
                f"The img type {type(img)} does not in {InputType.__args__}"
            )
        # A raw buffer decodes to packed BGR, like an OpenCV ndarray.
        origin = np.ndarray if isinstance(img, RawMemoryImage) else type(img)
        array = self.load_img(img)
        return self.convert_img(array, origin)

    def load_img(self, img: InputType) -> np.ndarray:
        if isinstance(img, (str, Path)):
            text = str(img)
            if text.startswith("http://") or text.startswith("https://"):
                label = f"cannot decode image file {img}"
                try:
                    with requests.get(text, stream=True, timeout=60) as response:
                        response.raise_for_status()
                        # Pillow reads the raw stream and skips requests' decoder.
                        response.raw.decode_content = True
                        data = response.raw.read()
                except requests.RequestException as exc:
                    raise LoadImageError(
                        f"Failed to load image from URL {img}: {exc}"
                    ) from exc
                return self._decode_bytes(data, label)
            path = Path(text)
            if not path.exists():
                raise LoadImageError(f"{path} does not exist.")
            return self._decode_bytes(
                path.read_bytes(), f"cannot decode image file {img}"
            )
        if isinstance(img, (bytes, bytearray)):
            return self._decode_bytes(
                bytes(img), "cannot decode image from bytes"
            )
        if isinstance(img, np.ndarray):
            return img
        if isinstance(img, Image.Image):
            try:
                return self._pil_to_ndarray(img)
            except Exception as exc:
                raise LoadImageError(f"cannot decode image from PIL.Image: {exc}") from exc
        if isinstance(img, MemoryImage):
            return self._load_memory(img)
        if isinstance(img, RawMemoryImage):
            try:
                return self.load_raw_memory_image(img)
            except Exception as exc:
                raise LoadImageError(f"RawMemoryImage loading failed: {exc}") from exc
        raise LoadImageError(f"{type(img)} is not supported!")

    @staticmethod
    def load_raw_memory_image(img: RawMemoryImage) -> np.ndarray:
        """Read a raw pixel buffer and return packed BGR (alpha/padding dropped)."""

        if img.address <= 0 or img.length <= 0:
            raise LoadImageError("invalid memory address or length")
        if img.width <= 0 or img.height <= 0:
            raise LoadImageError("width and height must be positive")

        pixel_format = str(img.pixel_format).upper()
        channels = _RAW_CHANNELS.get(pixel_format)
        if channels is None:
            supported = ", ".join(_RAW_CHANNELS)
            raise LoadImageError(
                f"unsupported pixel format {img.pixel_format!r}; supported: {supported}"
            )

        row_bytes = img.width * channels
        stride = row_bytes if img.stride is None else img.stride
        if stride < row_bytes:
            raise LoadImageError(f"stride ({stride}) is smaller than row size ({row_bytes})")

        required_length = stride * img.height
        if img.length < required_length:
            raise LoadImageError(
                f"buffer is too small: need {required_length} bytes, got {img.length}"
            )

        raw = ctypes.string_at(img.address, required_length)
        rows = np.frombuffer(raw, dtype=np.uint8).reshape(img.height, stride)
        pixels = rows[:, :row_bytes]
        if img.bottom_up:
            pixels = pixels[::-1]
        if channels == 1:
            gray = pixels.reshape(img.height, img.width)
            return np.ascontiguousarray(np.stack([gray, gray, gray], axis=-1))
        pixels = pixels.reshape(img.height, img.width, channels)[:, :, :3]
        if pixel_format.startswith("RGB"):
            pixels = pixels[:, :, ::-1]
        return np.ascontiguousarray(pixels)

    @staticmethod
    def _pil_to_ndarray(image: Image.Image) -> np.ndarray:
        """Decode a PIL image to an array. P and CMYK must be converted first
        (main #773): their raw arrays hold palette indices or ink values, not
        the colours later steps expect. P goes to RGBA when the image has
        palette transparency (main 0199c5dc); otherwise it goes to RGB. CMYK
        goes to RGB.
        """

        image = ImageOps.exif_transpose(image) or image
        if image.mode == "1":
            image = image.convert("L")
        elif image.mode == "P":
            # main 0199c5dc: opaque palettes skip the alpha composite.
            image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        elif image.mode == "CMYK":
            image = image.convert("RGB")
        return np.asarray(image)

    def convert_img(self, img: np.ndarray, origin: type) -> np.ndarray:
        """Return packed RGB. The native engine swaps that to planar BGR.

        3.x returns packed BGR. A path/bytes/PIL image is RGB from Pillow, and
        3.x swaps it to BGR. An ndarray is left as BGR (OpenCV). Doing the
        opposite swap here feeds the native engine the same colors.
        """

        if img.dtype == np.bool_ or str(img.dtype) == "bool":
            img = img.astype(np.uint8) * 255
        if img.dtype.kind == "u" and img.dtype.itemsize == 2:
            img = self._uint16_to_uint8(img)
        if img.ndim == 2:
            plane = img
            rgb = np.stack([plane, plane, plane], axis=-1)
            return self._as_uint8(rgb)
        if img.ndim != 3:
            raise LoadImageError(f"The ndim({img.ndim}) of the img is not in [2, 3]")
        channels = img.shape[2]
        from_array = issubclass(origin, np.ndarray)
        if channels == 1:
            plane = img[:, :, 0]
            return self._as_uint8(np.stack([plane, plane, plane], axis=-1))
        if channels == 2:
            return self._as_uint8(_two_channel_to_rgb(img))
        if channels == 4:
            return self._as_uint8(_rgba_to_rgb(img))
        if channels != 3:
            raise LoadImageError(f"The channel({channels}) of the img is not in [1, 2, 3, 4]")
        rgb = img[:, :, ::-1] if from_array else img
        return np.ascontiguousarray(self._as_uint8(rgb))

    @staticmethod
    def _uint16_to_uint8(img: np.ndarray) -> np.ndarray:
        """Convert unsigned 16-bit images to 8-bit for OCR (main #777).

        16-bit images (PIL mode I;16, cv2.IMREAD_UNCHANGED) can hold values
        up to 65535, but the models expect 0-255. Values are scaled by the
        image maximum, not by a fixed 65535, so 12-bit data in a 16-bit
        container keeps its contrast. Full-range data maps exactly
        (v * 257 -> v), but an image whose brightest pixel is below 65535 is
        stretched: the result differs from cv2.imread(..., IMREAD_COLOR),
        which keeps the high byte. Arrays already within 0-255 are only cast.

        The maximum is taken over all channels, alpha included. If color and
        alpha use different effective bit depths, both are scaled by that
        single maximum; scale them separately before calling this helper if
        that is not wanted.
        """
        max_val = int(img.max()) if img.size else 0
        if max_val <= 255:
            return img.astype(np.uint8)
        img = img.astype(np.uint32) * 255 + max_val // 2
        return (img // max_val).astype(np.uint8)

    @staticmethod
    def _as_uint8(img: np.ndarray) -> np.ndarray:
        if img.dtype == np.uint8:
            return np.ascontiguousarray(img)
        return np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))

    def _decode_bytes(
        self, data: bytes, label: str = "cannot identify image file"
    ) -> np.ndarray:
        try:
            return self._pil_to_ndarray(Image.open(BytesIO(data)))
        except Exception as exc:
            raise LoadImageError(f"{label}: {exc}") from exc

    def _load_memory(self, img: MemoryImage) -> np.ndarray:
        if img.address <= 0 or img.length <= 0:
            raise LoadImageError(
                "MemoryImage loading failed: invalid memory address or length"
            )
        encoded = ctypes.string_at(img.address, img.length)
        return self._decode_bytes(encoded, "MemoryImage loading failed")


def _two_channel_to_rgb(img: np.ndarray) -> np.ndarray:
    """Gray+alpha composite used by 3.x ``cvt_two_to_three`` (channels are equal).

    Partial alpha is weighted against a white background (main #782). Treating
    any nonzero alpha as fully opaque washed out antialiased edges.
    """

    if img.dtype != np.uint8:
        raise LoadImageError("Expected an 8-bit grayscale image with alpha")
    gray = img[..., 0].astype(np.int32)
    alpha = img[..., 1].astype(np.int32)
    # Match 3.x: cv2.multiply(gray, alpha, scale=1/255) then add (255 - alpha).
    # Rounding here is required; truncating the float product mismatches
    # Pillow's white-background composite for many partial-alpha values.
    foreground = (gray * alpha + 127) // 255
    blended = np.clip(foreground + (255 - alpha), 0, 255).astype(np.uint8)
    return np.stack([blended, blended, blended], axis=-1)


def _normalize_bg_color(bg_color: tuple[int, int, int]) -> tuple[int, int, int]:
    try:
        normalized = tuple(int(c) for c in bg_color)
    except (TypeError, ValueError) as exc:
        raise LoadImageError("bg_color must be a 3-tuple of ints") from exc
    if len(normalized) != 3 or any(not 0 <= c <= 255 for c in normalized):
        raise LoadImageError("bg_color must be a 3-tuple of ints in 0..255")
    return normalized


def _pick_rgba_background(
    rgb: np.ndarray, alpha: np.ndarray
) -> tuple[int, int, int]:
    """Pick a contrasting background from the most opaque pixels (main 524954e).

    Low-alpha halos must not decide the background: a bright, faint halo
    would otherwise flip the whole image to black and erase dark text.
    Fully transparent images keep a white background.
    """

    max_alpha = int(alpha.max()) if alpha.size else 0
    if max_alpha == 0:
        return (255, 255, 255)
    pixels = rgb[alpha == max_alpha]
    luminance = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
    return (255, 255, 255) if float(luminance.mean()) < 128 else (0, 0, 0)


def _rgba_to_rgb(
    img: np.ndarray, bg_color: Optional[tuple[int, int, int]] = None
) -> np.ndarray:
    """Contrast background from 3.x, returned as RGB for the native engine.

    The default background is taken from the most opaque pixels (main 524954e),
    not from every nonzero-alpha pixel.
    """

    if img.dtype != np.uint8:
        raise LoadImageError("Expected an 8-bit RGBA image")
    rgb = img[:, :, :3]
    alpha = img[:, :, 3]
    chosen = _normalize_bg_color(
        _pick_rgba_background(rgb, alpha) if bg_color is None else bg_color
    )
    bg = np.array(chosen, dtype=np.float32)
    alpha_norm = alpha.astype(np.float32) / 255.0
    blended = rgb.astype(np.float32) * alpha_norm[..., None] + bg * (1.0 - alpha_norm[..., None])
    return np.clip(blended, 0, 255).astype(np.uint8)
