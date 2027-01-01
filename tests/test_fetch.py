"""
Check the Pexels downloader without touching the internet: requests.get is
swapped for a stand-in that plays the part of Pexels.

    python -m mosaica.tests.test_fetch
"""

import json
import os
import tempfile
from unittest.mock import patch

from mosaica.examples import fetch_codebook_images as fetch

SECRET = "not-a-real-key"


class FakeResponse:
    def __init__(self, data=None, content=b"", status_code=200):
        self.data, self.content, self.status_code = data, content, status_code

    def json(self):
        return self.data

    def raise_for_status(self):
        assert self.status_code == 200


class FakePexels:
    """Every search finds the same photos, 1 to 20. Photographer 1 took photos 1 to 10."""

    def __init__(self, searches_allowed=99):
        self.searches_allowed = searches_allowed
        self.downloads = []

    def photo(self, photo_id):
        return {"id": photo_id, "photographer": "Someone", "photographer_id": 1 if photo_id <= 10 else photo_id,
                "url": f"https://www.pexels.com/photo/{photo_id}/", "width": 400, "height": 300,
                "src": {"large": f"https://images.pexels.com/{photo_id}.jpg"}}

    def get(self, url, headers=None, params=None, timeout=None):
        if url.startswith("https://images.pexels.com/"):
            assert not headers, "the API key must not be sent to the picture server"
            self.downloads.append(url)
            return FakeResponse(content=b"picture")
        assert headers == {"Authorization": SECRET}
        if url.startswith(fetch.PEXELS_PHOTO_URL):
            return FakeResponse(self.photo(int(url.split("/")[-1])))
        if self.searches_allowed == 0:
            return FakeResponse(status_code=429)
        self.searches_allowed -= 1
        return FakeResponse({"photos": [self.photo(i) for i in range(1, 21)], "next_page": None})


def read_manifest(folder):
    with open(os.path.join(folder, fetch.MANIFEST_NAME), encoding="utf-8") as f:
        return json.load(f)


def test_no_duplicates():
    pexels = FakePexels()
    with tempfile.TemporaryDirectory() as folder, patch.object(fetch.requests, "get", pexels.get):
        collector = fetch.Collector(SECRET, folder)
        assert collector.search("family", 5) == 5
        assert collector.search("baby", 5) == 5                         # the same results: moves on to new ones
        assert fetch.Collector(SECRET, folder).search("baby", 99) == 10  # a later run still remembers them
        assert collector.fetch_ids([1, 2], "again") == 0
        assert len(pexels.downloads) == len(set(pexels.downloads)) == 20
    print("test_no_duplicates: OK")


def test_manifest():
    with tempfile.TemporaryDirectory() as folder, patch.object(fetch.requests, "get", FakePexels().get):
        fetch.Collector(SECRET, folder).search("family", 2, people=True)
        manifest = read_manifest(folder)
        assert manifest[0] == {
            "id": 1, "file": "pexels_1.jpg", "search_term": "family", "people": True, "photographer": "Someone",
            "photographer_id": 1, "page_url": "https://www.pexels.com/photo/1/", "width": 400, "height": 300}
        assert SECRET not in json.dumps(manifest)
        assert sorted(os.listdir(folder)) == ["manifest.json", "pexels_1.jpg", "pexels_2.jpg"]
    print("test_manifest: OK")


def test_photographer_limit():
    with tempfile.TemporaryDirectory() as folder, patch.object(fetch.requests, "get", FakePexels().get):
        fetch.Collector(SECRET, folder).search("family", 5, max_per_photographer=2)
        assert [entry["id"] for entry in read_manifest(folder)] == [1, 2, 11, 12, 13]
    print("test_photographer_limit: OK")


def test_stops_on_429():
    """The limit is reached on the third search: keep what we have and stop without a crash."""
    pexels = FakePexels(searches_allowed=2)
    arguments = ["fetch", "--test-photos", "--api-key", SECRET, "--size", "large"]
    with tempfile.TemporaryDirectory() as folder, patch.object(fetch.requests, "get", pexels.get), \
            patch("sys.argv", arguments + ["--out-dir", folder]):
        fetch.main()
        assert pexels.searches_allowed == 0
        assert len(read_manifest(folder)) == len(pexels.downloads) > 0
    print("test_stops_on_429: OK")


if __name__ == "__main__":
    with patch.object(fetch.time, "sleep"):  # no need to be polite to a stand-in
        test_no_duplicates()
        test_manifest()
        test_photographer_limit()
        test_stops_on_429()
    print("\nAll download tests passed.")
