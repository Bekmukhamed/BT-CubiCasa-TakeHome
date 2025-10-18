

import os
import zipfile
from typing import Optional


import requests
from requests.exceptions import RequestException
from tqdm import tqdm


def download_file(
    url: str,
    dest_path: str,
    chunk_size: int = 8192,
    timeout: int = 30,
    overwrite: bool = False,
) -> bool:
    """
    Stream-download a file with a progress bar.

    Returns:
        True if the file was successfully downloaded (or already exists and overwrite=False),
        False otherwise.
    """
    if os.path.exists(dest_path) and not overwrite:
        print(f"[WARNING]  File already exists at '{dest_path}'. Skipping download.")
        return True

    try:
        print(f"Starting download from {url}")
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            total_size = int(r.headers.get("content-length", 0))

            with open(dest_path, "wb") as f, tqdm(
                total=total_size,
                unit="iB",
                unit_scale=True,
                desc=os.path.basename(dest_path) or dest_path,
            ) as progress_bar:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    f.write(chunk)
                    progress_bar.update(len(chunk))

                if total_size != 0 and progress_bar.n != total_size:
                    print("[ERROR] Download incomplete: size mismatch.")
                    return False

        print(f"[SUCCESS] Download complete! File saved to '{dest_path}'")
        return True

    except RequestException as e:
        print(f"[ERROR] Network error during download: {e}")
    except OSError as e:
        print(f"[ERROR] File write error: {e}")
    return False


def extract_zip(zip_path: str, extract_to_dir: str, overwrite: bool = False) -> bool:
    """
    Extract a ZIP archive.

    Returns:
        True if extraction succeeded (or directory exists and overwrite=False),
        False otherwise.
    """
    if not os.path.exists(zip_path):
        print(f"[ERROR] Zip file not found: '{zip_path}'")
        return False

    if os.path.exists(extract_to_dir):
        if not overwrite:
            print(f"[WARNING]  Extract dir '{extract_to_dir}' already exists. Skipping unzip.")
            return True
    else:
        try:
            os.makedirs(extract_to_dir, exist_ok=True)
        except OSError as e:
            print(f"[ERROR] Could not create directory '{extract_to_dir}': {e}")
            return False

    try:
        print(f"Unzipping '{zip_path}' to '{extract_to_dir}'...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_to_dir)
        print("[SUCCESS] Unzipping complete!")
        return True
    except zipfile.BadZipFile:
        print(f"[ERROR] Invalid ZIP archive: '{zip_path}'")
    except OSError as e:
        print(f"[ERROR] File system error during extraction: {e}")
    except Exception as e:
        print(f"[ERROR] Unexpected error during extraction: {e}")
    return False


def fetch_and_unzip(
    url: str,
    zip_dest: str,
    extract_to_dir: str,
    *,
    overwrite_download: bool = False,
    overwrite_extract: bool = False,
) -> bool:
    """
    Convenience wrapper: download then extract.

    Returns:
        True if both steps succeed (or are skipped due to existing artifacts),
        False otherwise.
    """
    ok = download_file(url, zip_dest, overwrite=overwrite_download)
    if not ok:
        return False
    ok = extract_zip(zip_dest, extract_to_dir, overwrite=overwrite_extract)
    return ok


if __name__ == "__main__":
    # Defaults matching your original snippet
    ZENODO_URL = "https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1"
    ZIP_PATH = "cubicasa5k.zip"
    EXTRACT_DIR = "cubicasa5k_extracted"

    success = fetch_and_unzip(
        url=ZENODO_URL,
        zip_dest=ZIP_PATH,
        extract_to_dir=EXTRACT_DIR,
        overwrite_download=False,  # set True to re-download
        overwrite_extract=False,   # set True to re-extract
    )
    if not success:
        raise SystemExit(1)
