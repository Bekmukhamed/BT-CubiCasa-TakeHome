"""Fetch model weights hosted on a public Google Drive link (robust)."""

import os
import re
import requests
from tqdm import tqdm

UC_URL = "https://docs.google.com/uc?export=download"

def download_file_from_google_drive(file_id: str, destination: str):
    """
    Downloads a publicly shared file from Google Drive, handling the
    virus-scan interstitial and various token/cookie patterns.
    """
    session = requests.Session()
    params = {"id": file_id, "export": "download"}

    print(f"Attempting to download file to '{destination}'...")

    # 1) Initial request
    r = session.get(UC_URL, params=params, stream=True, allow_redirects=True)
    r.raise_for_status()

    # If it's already a file (Content-Disposition present), save directly.
    if _looks_like_file(r):
        _save_response_content(r, destination)
        return

    # 2) Try to extract confirm token or the form's action URL
    token = _extract_confirm_token(r)
    action_url = _extract_form_action(r) or UC_URL  # fallback to UC_URL

    # 3) Second request with confirm
    if token:
        params["confirm"] = token

    r2 = session.get(action_url, params=params, stream=True, allow_redirects=True)
    r2.raise_for_status()

    if not _looks_like_file(r2):
        # Still HTML → show a short snippet to help debug (quota, permission, etc.)
        snippet = r2.text[:500].replace("\n", " ")
        raise RuntimeError(
            "Download failed: received HTML instead of file. "
            "Check that the link is public and quota not exceeded. "
            f"Response snippet: {snippet!r}"
        )

    _save_response_content(r2, destination)
    print("✅ Download complete!")

def _looks_like_file(resp: requests.Response) -> bool:
    """
    Heuristic: actual file downloads typically carry 'Content-Disposition'
    or a non-HTML content-type. Prevents saving HTML pages as .pkl.
    """
    cd = resp.headers.get("Content-Disposition", "")
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype:
        return False
    return bool(cd) or "application/octet-stream" in ctype or "application/" in ctype

def _extract_confirm_token(resp: requests.Response) -> str | None:
    """
    Extract confirm token. Google uses either a cookie named 'download_warning'
    or a hidden input named 'confirm' on the interstitial page.
    """
    # Cookie route (older pattern)
    for k, v in resp.cookies.items():
        if k.startswith("download_warning"):
            return v

    # Hidden input route (current interstitial)
    if resp.text:
        m = re.search(r'name="confirm"\s+value="([^"]+)"', resp.text)
        if m:
            return m.group(1)
    return None

def _extract_form_action(resp: requests.Response) -> str | None:
    """
    Extract the <form action="..."> target (often drive.usercontent.google.com/download).
    """
    if not resp.text:
        return None
    m = re.search(r'<form[^>]+action="([^"]+)"', resp.text)
    if m:
        url = m.group(1)
        # Some pages give /download without scheme/host—requests can handle relative
        # when combined with the original; we just return as-is and let requests resolve.
        if url.startswith("/"):
            # Build absolute using the response URL’s origin
            from urllib.parse import urljoin
            return urljoin(resp.url, url)
        return url
    return None

def _save_response_content(resp: requests.Response, destination: str, chunk_size: int = 1 << 13):
    """
    Save response body to disk with a tqdm bar. Works even if Content-Length is missing.
    """
    total = int(resp.headers.get("Content-Length") or 0)
    # Overwrite file if it exists and looks like an HTML remnant from a prior run
    if os.path.exists(destination) and os.path.getsize(destination) < 2048:
        try: os.remove(destination)
        except OSError: pass

    with open(destination, "wb") as f, tqdm(
        desc=os.path.basename(destination),
        total=total if total > 0 else None,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            f.write(chunk)
            bar.update(len(chunk))

if __name__ == "__main__":
    # Example
    file_id = "1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK"
    destination_path = "model_best_val_loss_var.pkl"
    download_file_from_google_drive(file_id, destination_path)


