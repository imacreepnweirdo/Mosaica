"""
Downloads freely-licensed photos from the official Pexels API into a folder.

Setup:
    1. Get a free API key: https://www.pexels.com/api/
    2. Put it in a file called .env (see .env.example), or set it as the
       PEXELS_API_KEY environment variable.

Usage:
    # photos for a codebook, from one search
    python -m mosaica.examples.fetch_codebook_images --query "nature" --count 200 --out-dir photos

    # the family test photos: the searches and family sets listed below
    python -m mosaica.examples.fetch_codebook_images --test-photos

Notes:
    - Needs the packages `requests` and `python-dotenv`.
    - manifest.json in the output folder says where every photo came from.
    - Re-running skips photos that are already there, so it is safe to resume.
    - Pexels allows 200 API requests an hour. One search is one request, and
      downloading the pictures themselves does not count.
    - These photos are for testing and demos, not for training a model.
"""

import argparse
import json
import os
import sys
import time
from urllib.parse import urlsplit

from dotenv import load_dotenv
import requests

load_dotenv()

PEXELS_SEARCH_URL = "https://api.pexels.com/v1/search"
PEXELS_PHOTO_URL = "https://api.pexels.com/v1/photos/"
PER_PAGE = 80  # Pexels' maximum results per request
MAX_PAGES = 5  # give up on a search after this many pages
MANIFEST_NAME = "manifest.json"
TEST_PHOTOS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_photos")

# (search term, landscape photos wanted, portrait photos wanted)
PEOPLE_SEARCHES = [
    ("family portrait", 8, 6),
    ("parents with children", 6, 5),
    ("grandparents with grandchildren", 6, 5),
    ("siblings", 5, 5),
    ("couple portrait", 5, 6),
    ("wedding couple", 5, 5),
    ("birthday party family", 6, 4),
    ("graduation family", 4, 5),
    ("group of friends", 7, 4),
    ("baby", 4, 4),
    ("family outdoors", 6, 4),
    ("Bangladeshi family", 5, 4),
    ("South Asian family", 5, 4),
    ("Indian family", 4, 4),
    ("Indian wedding", 3, 3),
    ("Black family", 4, 4),
    ("East Asian family", 3, 3),
    ("family at home evening", 4, 2),
    ("birthday candles dark", 3, 2),
    ("smiling woman portrait", 0, 3),
    ("elderly man portrait", 0, 3),
]
NO_PEOPLE_SEARCHES = [
    ("empty living room", 3, 2),
    ("garden flowers", 3, 2),
    ("empty beach", 3, 2),
    ("dog", 3, 2),
    ("home cooked food", 3, 2),
    ("mountain sunset", 3, 2),
]

# The same people in several photos, like a real customer's. Found by grouping
# search results by photographer_id, then checked by eye: same faces, same shoot.
FAMILY_SETS = {
    "family set: South Asian family at home": [
        9345633, 9345636, 9345661, 9345662, 9345663, 9345664, 9345666, 9345676,
        9345678, 9345679, 9346141, 9346145, 9346147, 9346163, 9346171, 9346193],
    "family set: outdoors with two babies": [
        30266175, 30266176, 30266178, 30266184, 30266188, 30266199, 30266205, 30266211,
        30266231, 30266236, 30266240],
    "family set: Black family in the living room": [
        12788352, 12788370, 12788381, 12788391, 12788396, 12788400, 12788466, 12788494,
        12788505, 12788651, 12788680],
}


class RateLimitReached(Exception):
    """Pexels said we have asked too often (HTTP status 429)."""


# --- talking to Pexels ---

def call_api(api_key, url, params=None):
    """One request to the Pexels API. The key is sent here and nowhere else."""
    response = requests.get(url, headers={"Authorization": api_key}, params=params, timeout=30)
    if response.status_code == 429:
        raise RateLimitReached()
    response.raise_for_status()
    return response.json()


def fetch_search_page(api_key, query, page, orientation=None):
    params = {"query": query, "per_page": PER_PAGE, "page": page}
    if orientation:
        params["orientation"] = orientation  # "landscape", "portrait" or "square"
    return call_api(api_key, PEXELS_SEARCH_URL, params)


def download_image(url, dest_path):
    """Save one picture. Needs no API key, so none is sent."""
    if urlsplit(url).hostname != "images.pexels.com":
        raise ValueError(f"not a Pexels picture address: {url}")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(response.content)


# --- the manifest: where each photo came from ---

def load_manifest(out_dir):
    """The manifest as a dictionary: photo id -> details."""
    path = os.path.join(out_dir, MANIFEST_NAME)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {entry["id"]: entry for entry in json.load(f)}


def save_manifest(out_dir, manifest):
    with open(os.path.join(out_dir, MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(list(manifest.values()), f, indent=1, ensure_ascii=False)


def manifest_entry(photo, file_name, search_term, people):
    return {
        "id": photo["id"],
        "file": file_name,
        "search_term": search_term,
        "people": people,  # was this a search for people? None = not known
        "photographer": photo["photographer"],
        "photographer_id": photo["photographer_id"],
        "page_url": photo["url"],
        "width": photo["width"],  # size of the original on Pexels; our copy is smaller
        "height": photo["height"],
    }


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


# --- collecting photos ---

class Collector:
    """Downloads photos into one folder and keeps its manifest up to date."""

    def __init__(self, api_key, out_dir, size="large"):
        """size: "large" is at most 940 x 650 pixels, "large2x" twice that."""
        os.makedirs(out_dir, exist_ok=True)
        self.api_key = api_key
        self.out_dir = out_dir
        self.size = size
        self.manifest = load_manifest(out_dir)
        self.have = already_downloaded_ids(out_dir)

    def save_photo(self, photo, search_term, people=None):
        """Download one photo. Returns False if we have it already or it failed."""
        photo_id = photo["id"]
        if photo_id in self.have:
            return False

        file_name = f"pexels_{photo_id}.jpg"
        try:
            download_image(photo["src"][self.size], os.path.join(self.out_dir, file_name))
        except (requests.RequestException, ValueError) as error:
            print(f"  skipped {photo_id}: download failed ({error})")
            return False

        self.have.add(photo_id)
        self.manifest[photo_id] = manifest_entry(photo, file_name, search_term, people)
        save_manifest(self.out_dir, self.manifest)
        time.sleep(0.1)  # be polite rather than hammering the server
        return True

    def search(self, query, count, orientation=None, people=None, max_per_photographer=None):
        """
        Download `count` new photos for one search term.

        max_per_photographer: one photographer often uploads a whole photo
            shoot; this keeps a single shoot from filling the results.
        """
        saved = 0
        per_photographer = {}

        for page in range(1, MAX_PAGES + 1):
            if saved >= count:
                break
            data = fetch_search_page(self.api_key, query, page, orientation)

            for photo in data.get("photos", []):
                if saved >= count:
                    break
                photographer = photo["photographer_id"]
                used = per_photographer.get(photographer, 0)
                if max_per_photographer is not None and used >= max_per_photographer:
                    continue
                if self.save_photo(photo, query, people):
                    saved += 1
                    per_photographer[photographer] = used + 1

            if data.get("next_page") is None:
                break

        print(f"{query!r} {orientation or ''}: {saved} of {count} new photos", flush=True)
        return saved

    def fetch_ids(self, photo_ids, label, people=None):
        """Download particular photos. Each one costs one API request."""
        saved = 0
        for photo_id in photo_ids:
            if photo_id not in self.have:
                saved += self.save_photo(call_api(self.api_key, f"{PEXELS_PHOTO_URL}{photo_id}"), label, people)
        print(f"{label!r}: {saved} new photos", flush=True)
        return saved


def fetch_test_photos(collector):
    """Run every test search that is not complete yet, then fetch the family sets."""
    done = {}  # (search term, orientation) -> photos we already have for it
    for entry in collector.manifest.values():
        orientation = "landscape" if entry["width"] >= entry["height"] else "portrait"
        key = (entry["search_term"], orientation)
        done[key] = done.get(key, 0) + 1

    for searches, people in ((PEOPLE_SEARCHES, True), (NO_PEOPLE_SEARCHES, False)):
        for term, landscape, portrait in searches:
            for orientation, wanted in (("landscape", landscape), ("portrait", portrait)):
                missing = wanted - done.get((term, orientation), 0)
                if missing > 0:
                    collector.search(term, missing, orientation, people, max_per_photographer=2)

    for label, photo_ids in FAMILY_SETS.items():
        collector.fetch_ids(photo_ids, label, people=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--query", help="Search term, e.g. 'nature', 'city', 'faces'")
    what.add_argument("--test-photos", action="store_true", help="Download the family test photos")
    parser.add_argument("--count", type=int, default=100, help="With --query: how many images (default: 100)")
    parser.add_argument("--out-dir", default=None,
                         help="Folder to save into (default: photos/, or examples/test_photos/ with --test-photos)")
    parser.add_argument("--size", choices=["large", "large2x"], default=None,
                         help="large: at most 940 x 650 pixels. large2x: twice that, the default for --test-photos")
    parser.add_argument("--api-key", default=os.environ.get("PEXELS_API_KEY"),
                         help="Pexels API key (or set the PEXELS_API_KEY environment variable)")
    args = parser.parse_args()

    if not args.api_key:
        print("No API key provided. Pass --api-key or set the PEXELS_API_KEY environment variable.")
        print("Get a free key at: https://www.pexels.com/api/")
        sys.exit(1)

    out_dir = args.out_dir or (TEST_PHOTOS_DIR if args.test_photos else "photos")
    size = args.size or ("large2x" if args.test_photos else "large")
    collector = Collector(args.api_key, out_dir, size)
    before = len(collector.have)

    try:
        if args.test_photos:
            fetch_test_photos(collector)
        else:
            collector.search(args.query, args.count)
    except RateLimitReached:
        # Everything saved so far is complete and in the manifest.
        print("\nPexels says we have reached its request limit. Stopping here; "
              "run the same command again in an hour to continue.")

    print(f"\nDone. {len(collector.have) - before} new image(s), {len(collector.have)} in total in {out_dir}")


if __name__ == "__main__":
    main()
