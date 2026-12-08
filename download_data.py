# Import necessary libraries
# Paths, downloading, Unzipping, maybe copying in chunks
import os
import shutil
import urllib.request
import zipfile

# 2. Constants (top of file, CAPITAL names) 
#   - BASE_URL:  the Zenodo pattern, with a slot for the zip name

BASE_URL = "https://zenodo.org/records/8286529/files/<name>.zip?download=1"
#   - ZIP_NAMES: the three names you wrote down from Zenodo
ZIP_NAMES = ["earlyblt", "lateblt", "healthy"]
#  - OUT_DIR: where everything goes (data/raw/tanzania)
OUT_DIR = 'data/raw/tanzania'

# 3. def download (name)  -> str

def download(name) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    # - work out final path and the ".part" path
    final_path = os.path.join(OUT_DIR, f"{name}.zip")
    part_path = final_path + ".part"
    # If the final file already exists, say so and return early
    if os.path.exists(final_path):
        print(f"already downloaded {name} to {final_path}")
        return final_path
    print(f"Downloading {name}...")
    # - download the URL in chunks into the ".part" file
    req = urllib.request.Request(BASE_URL.replace("<name>", name))
    with urllib.request.urlopen(req, timeout=30) as response, open(part_path, "wb") as out_file:
        shutil.copyfileobj(response, out_file)
    # - rename ".part" to the final name
    os.rename(part_path, final_path)
    # return the final path
    return final_path

# 4. def unzip(zip_path) -> None
def unzip(zip_path: str) -> None:
    # extract everything into OUT_DIR
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(OUT_DIR)

# 5. def main() -> None

def main() -> None:
    #   - loop over ZIP_NAMES: download, then unzip
    for name in ZIP_NAMES:
        zip_path = download(name)
        #   - print something so you can see progress
        print(f"Downloaded {name} to {zip_path}")
        print(f"Unzipping {name}...")
        unzip(zip_path)
        print(f"Unzipped {name}")
    print("All files downloaded and unzipped.")

# 6. The guard
#  - call main() only when the file is run directly

if __name__ == "__main__":
    main()