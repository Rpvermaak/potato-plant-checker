import io
import numpy as np
import pytest
import torchvision.transforms as T
from PIL import Image
from pathlib import Path
from preprocess import IMAGE_SIZE, MEAN, STD, load_image, prepare_image

# Any photo made by prepare_data.py.
SAMPLE = "data/processed/tanzania/healthy/healthy1000.jpg"


# helpers: build test images in memory, as bytes (like an upload) 

def sideways_jpeg_bytes() -> bytes:
    """A 300x100 JPEG whose EXIF says 'rotate 90 degrees' (Orientation = 6)."""
    img = Image.new("RGB", (300, 100))
    exif = img.getexif()
    exif[0x0112] = 6            # 0x0112 is the EXIF Orientation tag
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def png_bytes(mode: str) -> bytes:
    """A small PNG in the given mode, e.g. 'RGBA' (transparent) or 'L' (grey)."""
    buf = io.BytesIO()
    Image.new(mode, (50, 50)).save(buf, "PNG")
    return buf.getvalue()


# tests 

def test_prepare_image_shape_and_dtype():
    x = prepare_image(Image.new("RGB", (640, 480)))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32

def test_load_image_applies_exif_rotation():
    # 300x100 image saved with EXIF Orientation=6 (rotate 90) comes back 100x300
    assert load_image(sideways_jpeg_bytes()).size == (100, 300)

def test_load_image_rgba_and_greyscale_become_rgb():
    assert load_image(png_bytes(mode="RGBA")).mode == "RGB"
    assert load_image(png_bytes(mode="L")).mode == "RGB"

def test_load_image_rejects_non_image():
    with pytest.raises(ValueError):
        load_image(b"%PDF-1.4 not an image")

@pytest.mark.skipif(not Path(SAMPLE).exists(), reason="needs the data (processed.zip, see README)")
def test_matches_torchvision_eval_transform():
    img = Image.open(SAMPLE)  # any processed image
    tv = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
    np.testing.assert_allclose(prepare_image(img)[0], tv(img).numpy(), atol=2e-2)