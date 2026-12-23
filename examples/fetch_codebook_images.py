"""
Downloads a batch of freely-licensed photos from the Pexels API into a
folder, for use as a mosaica codebook.

Setup:
    1. Get a free API key: https://www.pexels.com/api/
    2. Either pass it directly with --api-key, or set it once as an
       environment variable:
         export PEXELS_API_KEY=your_key_here     (Linux/macOS/Git Bash)
         setx PEXELS_API_KEY your_key_here         (Windows, permanent)

Usage:
    python -m mosaica.examples.fetch_codebook_images --query "nature" --count 200 --out-dir photos

Notes:
    - Requires the `requests` package: pip install requests
    - Re-running with the same --out-dir skips images already downloaded
      (tracked by Pexels photo ID in the filename), so it's safe to resume
      or top up an existing codebook later.
    - Downloads the "large" size (~1280px wide) rather than the full
      original — codebook tiles get resized down to a few dozen pixels
      anyway (see codebook/loader.py), so full-resolution originals would
      just waste bandwidth and disk space.
"""

import argparse
import os
import sys
import time

from dotenv import load_dotenv
import requests

load_dotenv()

PEXELS_SEARCH_URL = "https://api.pexels.com/v1/search"
PER_PAGE = 80  # Pexels' maximum results per request


def already_downloaded_ids(out_dir):
    """IDs of images already saved in out_dir, so re-runs don't re-download them."""
    ids = set()
    if not os.path.isdir(out_dir):
        return ids

    for name in os.listdir(out_dir):
        if name.startswith("pexels_") and "." in name:
            id_part = name[len("pexels_"):].split(".")[0]
            if id_part.isdigit():
                ids.add(int(id_part))

    return ids


def fetch_search_page(api_key, query, page):
    response = requests.get(
        PEXELS_SEARCH_URL,
        headers={"Authorization": api_key},
        params={"query": query, "per_page": PER_PAGE, "page": page},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def download_image(url, dest_path):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(response.content)


def run(api_key, query, count, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    skip_ids = already_downloaded_ids(out_dir)
    if skip_ids:
        print(f"Found {len(skip_ids)} already-downloaded images in {out_dir}/, will skip those.")

    downloaded = 0
    page = 1

    while downloaded < count:
        data = fetch_search_page(api_key, query, page)
        photos = data.get("photos", [])

        if not photos:
            print("No more results from Pexels for this query.")
            break

        for photo in photos:
            if downloaded >= count:
                break

            photo_id = photo["id"]
            if photo_id in skip_ids:
                continue

            url = photo["src"]["large"]
            dest_path = os.path.join(out_dir, f"pexels_{photo_id}.jpg")

            try:
                download_image(url, dest_path)
                downloaded += 1
                print(f"[{downloaded}/{count}] saved {dest_path}")
            except requests.RequestException as e:
                print(f"  skipped {photo_id}: download failed ({e})")

            time.sleep(0.1)  # be polite to the API rather than hammering it

        if data.get("next_page") is None:
            break

        page += 1

    print(f"\nDone. {downloaded} new image(s) saved to {out_dir}/")
    return downloaded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", required=True, help="Search term, e.g. 'nature', 'city', 'faces'")
    parser.add_argument("--count", type=int, default=100, help="How many images to download (default: 100)")
    parser.add_argument("--out-dir", default="photos", help="Folder to save images into (default: photos/)")
    parser.add_argument("--api-key", default=os.environ.get("PEXELS_API_KEY"),
                         help="Pexels API key (or set the PEXELS_API_KEY environment variable)")
    args = parser.parse_args()

    if not args.api_key:
        print("No API key provided. Pass --api-key or set the PEXELS_API_KEY environment variable.")
        print("Get a free key at: https://www.pexels.com/api/")
        sys.exit(1)

    run(args.api_key, args.query, args.count, args.out_dir)


if __name__ == "__main__":
    main()