"""
Decides the order of the photos, and which ones are important.

A customer can give a JSON file that lists the photos, first one first:

    [
      {"file": "wedding.jpg", "starred": true},
      {"file": "first day at school.jpg"},
      {"file": "holiday.jpg"}
    ]

Starred photos are drawn large. Without such a list no photo is starred, and
photos are ordered by the date they were taken, then by file name.
"""

import json
import os
import re
from datetime import datetime
from typing import NamedTuple


class PhotoOrder(NamedTuple):
    photos: list  # photo numbers (see Codebook in loader.py), first one first
    starred: list  # the numbers of the starred ones, in the same order
    messages: list  # how the order was found, and what is wrong with the list


def natural_key(name):
    """For sorting names the way people do: "photo 2" before "photo 10"."""
    # The brackets make split() keep the numbers: text, number, text, number, ...
    return [int(part) if part.isdecimal() else part for part in re.split(r"(\d+)", name.casefold())]


def read_photo_list(path):
    """Returns a list of (file name, starred). Raises ValueError with a clear message if it is not as it should be."""
    list_name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8-sig") as f:  # -sig: Windows Notepad can put a mark at the start
            entries = json.load(f)
    except OSError:
        raise ValueError(f"the photo list {path} could not be opened")
    except ValueError as error:
        raise ValueError(f"{list_name} is not a correct JSON file: {error}")
    if not isinstance(entries, list):
        raise ValueError(f"{list_name} must be a list of photos: [ ... ]")

    photos = []
    for number, entry in enumerate(entries, start=1):
        if not (isinstance(entry, dict) and isinstance(entry.get("file"), str)
                and isinstance(entry.get("starred", False), bool)):
            raise ValueError(f"photo {number} in {list_name} must look like "
                             '{"file": "beach.jpg"} or {"file": "beach.jpg", "starred": true}')
        photos.append((entry["file"], entry.get("starred", False)))
    return photos


def order_photos(names, dates, list_path=None, copies=None):
    """
    names: the file name of every photo. dates: when each was taken, or None.
    list_path: the customer's JSON file, if there is one.
    copies: left out copy -> the photo used in its place. The list may name either.
    """
    by_date = sorted(range(len(names)),
                     key=lambda i: (dates[i] is None, dates[i] or datetime.min, natural_key(names[i])))
    dated = sum(date is not None for date in dates)
    if dated == len(names):
        method = "the date they were taken"
    elif dated:
        method = f"the date they were taken, then the {len(names) - dated} without a date by file name"
    else:
        method = "file name, because none has a date"
    if list_path is None:
        return PhotoOrder(by_date, [], [f"photos ordered by {method}"])

    number_of = {name.casefold(): i for i, name in enumerate(names)}
    for copy, kept in (copies or {}).items():
        number_of[copy.casefold()] = number_of[kept.casefold()]
    listed, starred, missing = [], set(), []
    for name, is_starred in read_photo_list(list_path):
        number = number_of.get(name.casefold())
        if number is None:
            missing.append(name)
            continue
        if number not in listed:
            listed.append(number)
        if is_starred:
            starred.add(number)

    rest = [i for i in by_date if i not in listed]
    messages = [f"photos ordered by {os.path.basename(list_path)}: {len(listed)} photos, {len(starred)} starred"]
    if missing:
        messages.append(f"in the list, but not among the usable photos: {', '.join(missing)}")
    if rest:
        messages.append(f"{len(rest)} photos are not in the list and come last, by {method}")
    return PhotoOrder(listed + rest, [i for i in listed if i in starred], messages)
