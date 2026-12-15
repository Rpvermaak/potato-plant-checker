import pytest
import pandas as pd
from prepare_data import CLASS_MAP, build_manifest, assign_splits, resize_all
from PIL import Image

@pytest.fixture
def manifest_100():
    # 4 groups of 25 rows = 100 rows. Each group is a (source,label) pair.
    groups = [
        ("tanzania", "early_blight"),
        ("tanzania", "late_blight"),
        ("indonesia", "pest"),
        ("indonesia", "healthy")
    ]
    rows = []
    i = 0
    for source, label in groups:
        for j in range(25):
            rows.append({
                "source": source,
                "label": label,
                "path": f"{source}/{label}/img_{i}.jpg"
            })
            i += 1
    return pd.DataFrame(rows)

@pytest.fixture
def fake_df(tmp_path):
    # Make a folder for the input images, apart from the output folder the test uses.
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # One photo that is Not 256x256 and NOT RGB, so resize_all will have to handle it.
    img_path = raw_dir / "img_0.jpg"
    Image.new("L", (300, 200)).save(img_path)

    # A one-row manifest, with the same column build_manifest makes.
    return pd.DataFrame([{
        "path": str(img_path),
        "label": "healthy",
        "source": "indonesia"
    }])

@pytest.fixture
def fake_raw(tmp_path):
    # 1. Which class folders to create?
    #    Loop over CLASS_MAP: each key gives you (source, folder).
    for source, folder in CLASS_MAP:
        # Path: tmp_path / source / folder
        path = tmp_path / source / folder
        path.mkdir(parents=True, exist_ok=True)
        # Create a few dummy images
        for i in range(5):
            img_path = path / f"img_{i}.jpg"
            Image.new("RGB", (10, 10)).save(img_path)

    # Add a .JPG file to one of the folders
    jpg_path = tmp_path / "indonesia" / "Pest" / "img_5.JPG" 
    Image.new("RGB", (10, 10)).save(jpg_path)
    # Add a folder not in CLASS_MAP with an image
    extra_path = tmp_path / "indonesia" / "Nematode"
    extra_path.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (10, 10)).save(extra_path / "img_0.jpg")

    # Add a __MACOSX junk folder with a fake ._something.jpg
    macosx_path = tmp_path / "tanzania" / "__MACOSX" / "earlyblt"
    macosx_path.mkdir(parents=True, exist_ok=True)
    (macosx_path / "._img_0.jpg").write_bytes(b"not an image")
    # Return the temporary raw directory
    return tmp_path

def test_build_manifest_caps_tanzania_and_keeps_all_indonesia(fake_raw):
    df = build_manifest(fake_raw, per_class_tanzania=3)
    assert (df[df.source == "tanzania"].label.value_counts() == 3).all()
    assert set(df[df.source == "indonesia"].label) == {"healthy", "late_blight", "pest"}
    assert "nematode" not in set(df.label)

def test_build_manifest_is_reproducible(fake_raw):
    assert build_manifest(fake_raw, 3).equals(build_manifest(fake_raw, 3))

def test_assign_splits_proportions_and_no_overlap(manifest_100):
    df = assign_splits(manifest_100)
    assert set(df.split) == {"train", "val", "test"}
    assert abs((df.split == "train").mean() - 0.70) < 0.05
    assert df.path.is_unique

def test_resize_all_makes_256_rgb(fake_df, tmp_path):
    out = resize_all(fake_df, tmp_path)
    img = Image.open(out.processed_path.iloc[0])
    assert img.size == (256, 256) and img.mode == "RGB"

def test_build_manifest_finds_JPG_and_skips_junk(fake_raw):
    df= build_manifest(fake_raw, per_class_tanzania=3)
    assert len(df[df.source == "indonesia"]) == 3 * 5 + 1  # 3 folders x 5 images + 1 .JPG

