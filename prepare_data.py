# 1. Imports
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
from PIL import Image, ImageOps

# 2. Constants   

CLASS_MAP = {
    ("tanzania", "earlyblt"): "early_blight",
    ("tanzania", "lateblt"): "late_blight",
    ("tanzania", "healthy"): "healthy",
    ("indonesia", "Healthy"): "healthy",
    ("indonesia", "Phytopthora"): "late_blight", # misspelled in the source data; don't fix it here
    ("indonesia", "Pest"): "pest"
}

# 3. Functions  

def build_manifest(raw_dir: Path, per_class_tanzania: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Build a manifest of images with columns `path, label, source`"""
    # Make an empty list for the rows.
    rows = []
    # loop over CLASS_MAP.items().
    for (source, folder), mapped_label in CLASS_MAP.items():
        # Loop over all files in the directory for this source and label.
        for file_path in sorted((raw_dir / source / folder).glob("*")):
            # Only keep files with a .jpg suffix (case-insensitive).
            if file_path.suffix.lower() == ".jpg":
                rows.append({
                    "path": str(file_path),
                    "label": mapped_label,
                    "source": source
                })
    # Make a DataFrame from the rows.
    df = pd.DataFrame(rows)
    # Cap each Tanzania label at per_class_tanzania (with the seed), keep all Indonesia, join them.
    tanzania_df = df[df["source"] == "tanzania"].groupby("label").sample(n=per_class_tanzania, random_state=seed)
    indonesia_df = df[df["source"] == "indonesia"]
    final_df = pd.concat([tanzania_df, indonesia_df], ignore_index=True)
    # Return the final DataFrame.
    return final_df

def assign_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Add a `split` column: 70% train, 15% val, 15% test, stratified on label + source."""
    # 1. One column that says which group each row belongs to, e.g. "healthy_tanzania".
    strata = df["label"] + "_" + df["source"]
    
    # 2. First split: take the 15% test set off the whole manifest.
    df_full_train, df_test = train_test_split(
        df, test_size=0.15, random_state=seed, stratify=strata
    )

    # 3. Second split: share the remaining 85% out into train and val (val = 15% of the whole).
    df_train, df_val = train_test_split(
        df_full_train, test_size=0.15 / 0.85, random_state=seed, stratify=strata[df_full_train.index]
    )
    # 4. Assign the split labels to each subset.
    df_train = df_train.assign(split="train")
    df_val = df_val.assign(split="val")
    df_test = df_test.assign(split="test")

    return pd.concat([df_train, df_val, df_test], ignore_index=True)

def resize_all(df: pd.DataFrame, out_dir: Path, size: int = 256) -> pd.DataFrame:
    """Resize all images to the given size and save them to `out_dir`, adding a `processed_path` column."""
    processed_paths = []
    for raw_path in df["path"]:
        raw_path = Path(raw_path)

        # 1. Where the new file goes: out_dir / source / folder / filename
        #    The last 3 parts of the raw path are exactly source / folder / filename.
        new_path = out_dir.joinpath(*raw_path.parts[-3:])
        new_path.parent.mkdir(parents=True, exist_ok=True)

        # 2. Open, turn it upright, make it RGB, resize, save. 
        img = Image.open(raw_path)
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        img = img.resize((size, size))
        img.save(new_path, "JPEG", quality=90)

        # 3. Remember the new path as text.
        processed_paths.append(str(new_path))
        
    # 4. Return a new DataFrame with the processed paths.
    return df.assign(processed_path=processed_paths)

# 4. main() and the guard

def main():
    # 1. Find the photos and cap Tanzania (relative path, so path starts with data/raw/).
    df = build_manifest(Path("data/raw"))

    # 2. Add the train/val/test splits.
    df = assign_splits(df)

    # 3. Resize all images and save them to the processed directory.
    df = resize_all(df, Path("data/processed"))

    # 4. Keep only the relevant columns for the final manifest.
    df = df[["processed_path", "label", "source", "split"]]
    df.to_csv("data/manifest.csv", index=False)

    # 5. Print a summary of the splits.
    print(df["split"].value_counts())
    print(df.groupby("split")["label"].value_counts())
    print(len(df), "rows")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()

