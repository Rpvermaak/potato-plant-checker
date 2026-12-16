# 1. imports
import io
import numpy as np
from PIL import Image, ImageOps


# 2. Constants

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# 3. Functions

def load_image(data: bytes) -> Image.Image:
    """Open photo bytes, turn it upright, convert to RGB. Raise ValueError("not an image") if the image cannot be opened."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()                       # actually read the pixels, so a broken file fails here
    except OSError as e:
        raise ValueError("not an image") from e
    img = ImageOps.exif_transpose(img)              # apply the phone's rotation note
    return img.convert("RGB")


def prepare_image(img: Image.Image) -> np.ndarray:
    """Resize to IMAGE_SIZE, scale to 0-1, normalise with MEAN/STD, return shape (1, 3, IMAGE_SIZE, IMAGE_SIZE) float32."""
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0        # pixels 0-255 -> 0-1, shape (224, 224, 3)
    x = (x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    x = x.transpose(2, 0, 1)                           # (H, W, C) -> (C, H, W)
    return x[np.newaxis, ...] 