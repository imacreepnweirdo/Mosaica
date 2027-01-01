# Family photos: measured settings

Eight family targets (portraits, couples, groups) made from one customer's 50 photos. Every number is the average over the eight. Scores that start with `wide_` blur by a part of the picture's width, so different grids can be compared; `analysis/metrics.py` explains every column.

```bash
python -m mosaica.analysis.family_eval       # the scores, slow; can be stopped and resumed
python -m mosaica.analysis.family_pictures   # one comparison picture per target
```

## What came out

| | color error near | structure | structure in faces | tile change | regular repeats |
|---|---|---|---|---|---|
| before: the old defaults | 14.3 | 0.629 | 0.859 | 6.2 | 25% |
| the new options at 100 across, without overlay | 8.4 | 0.793 | 0.922 | 7.1 | 11% |
| the new options at 100 across | 6.7 | 0.854 | 0.949 | 10.2 | 11% |
| the same, with the grid from the faces and the old limit of 60 (`--larger-tiles`) | 7.3 | 0.777 | 0.963 | 10.2 | 11% |

The defaults now are `--crops 7 --tiles-across auto --fill-order random --color-shift 0.45 --overlay 0.2`, where auto means 100 to 120. They were `--crops 1 --tiles-across 0 --fill-order rows --color-shift 0.3 --overlay 0`.

- **7 crops** lower color error (14.9 to 11.2 at 60 across) and need less recoloring. Some close crops show only a wall. Half heads are gone since the crops [keep clear of faces](#crops-that-do-not-cut-faces). That was measured later: below, only rows with "face-safe crops" include it.
- **The grid** matters most for faces. Without `--tiles-across` it depends on the photo's size: 54 to 117 tiles across here. So for the landscape groups, 80 across is coarser than before, and their faces score lower (0.82 to 0.76 and 0.83 to 0.75, without overlay).
- **Random order** removes the stripes in plain areas. It costs a little color accuracy.
- **Shift 0.6** scores better than 0.45 (color error 5.2 instead of 6.6), but turns people in the tiles visibly blue or pink where the customer has no photos of that color. From a distance the two look nearly the same.
- **Overlay** lowers color error automatically, so compare it with the row without overlay.

## How many tiles a face needs

Faces recognisable by eye, rated in shuffled order without knowing the setting. The ratings were made by Claude, not by people; for pictures rated twice, 22 of 26 got the same answer.

| face width | up close, no overlay | up close, overlay 0.2 | further back, no overlay | further back, overlay 0.2 |
|---|---|---|---|---|
| under 11 tiles | 0 of 32 | 0 of 32 | 0 of 32 | 0 of 32 |
| 11 to 14 | 0 of 8 | 1 of 8 | 3 of 8 | 1 of 8 |
| 14 to 18 | 1 of 8 | 4 of 8 | 5 of 8 | 8 of 8 |
| 18 or more | 7 of 7 | 7 of 7 | 6 of 7 | 7 of 7 |

So a face needs about **15 tiles** with overlay 0.2 and about **18** without. The same 24 faces (9 to 18 tiles) at overlay 0, 0.1, 0.2 and 0.3: 7, 8, 14 and 16 recognisable. A face structure below 0.90 was never recognisable, above 0.97 nearly always.

Faces in the two big groups are 8 to 11% of the picture's width. They need 170 to 190 tiles across, [smaller tiles on the faces](#smaller-tiles-on-small-faces), or a photo cropped closer to the people.

## Finding faces

YuNet (`faces/detector.py`) against the faces marked by hand, from `python -m mosaica.analysis.face_check`:

| target | marked by hand | found | missed | false | found width / marked width |
|---|---|---|---|---|---|
| old_man | 1 | 1 | - | - | 1.09 |
| woman_blue | 1 | 1 | - | - | 1.01 |
| baby | 1 | 1 | - | - | 1.04 |
| wedding_couple | 2 | 2 | - | - | 1.03 |
| couple_garlands | 2 | 2 | - | - | 0.96 |
| family_of_three | 3 | 3 | - | - | 0.96 |
| family_bench | 4 | 4 | - | - | 0.96 |
| graduation_group | 6 | 6 | - | - | 1.00 |

YuNet's own boxes leave out the ears: they were 15% narrower than the marked ones. The detector makes them wider, so that "15 tiles" means the same everywhere.

Checked by eye, by Claude, on the other photos:

- **The customer's 50 photos:** 111 of 112 faces found. Missed: a woman seen from the side, kissing someone. False: one pair of hands.
- **84 harder photos** (low light, side views, babies, many skin tones): about 183 of 196 faces found. Missed: faces lying on their side, half hidden, or seen from the side in the dark. False: a doll, and one man found twice.
- Dark and light skin made no visible difference, and candlelight was no problem.
- The limit of 0.7 for how sure YuNet must be comes from looking at doubtful cases: below it, about half were hands, flowers or hair.

## Crops that do not cut faces

A face is now completely in a tile, with its hair, or completely out of it. The first tile of a photo shows all the faces, if they fit.

| | tiles | tiles that cut a face | faces cut in some tile | photos with all faces in one tile | tiles with a whole face |
|---|---|---|---|---|---|
| customer's 50 photos, before | 340 | 149 | 90 of 112 | 40 of 43 | 123 |
| customer's 50 photos, now | 341 | 0 | 0 of 112 | 42 of 43 | 197 |
| all 245 test photos, before | 1641 | 713 | 434 of 588 | 161 of 202 | 611 |
| all 245 test photos, now | 1620 | 1 | 1 of 588 | 186 of 202 | 825 |

Only detected faces count, and the one that is still cut fills almost the whole photo. In 16 photos the faces are too far apart for one square tile.

Color matching got very slightly worse, at 100 tiles across:

| | color error near | structure | structure in faces | tile change |
|---|---|---|---|---|
| old crops, no overlay | 8.3 | 0.802 | 0.922 | 7.0 |
| face-safe crops, no overlay | 8.4 | 0.793 | 0.922 | 7.1 |
| old crops, overlay 0.2 | 6.6 | 0.862 | 0.949 | 10.1 |
| face-safe crops, overlay 0.2 | 6.7 | 0.854 | 0.949 | 10.2 |

- Just moving the crops away from faces cost more (8.9), because photos full of faces then gave fewer and more similar tiles. So the missing ones are filled up with the crops, also smaller ones, that bring in the most new color.
- Choosing **all** crops by new color matched much better (7.0), but those tiles show mostly walls, cloth and grass: 85 tiles with a whole face instead of 196. For a family gift that is the wrong trade.

## Smaller tiles on small faces

The two big groups, where a face is 8 to 11% of the picture's width. With small tiles, the normal grid stays at 120 across, and about 10% of its cells (those over the heads) get 2 x 2 smaller tiles. Overlay 0.2; the last column is the face with the lowest score of the ten.

| | width of the faces in tiles | structure in faces | the weakest face |
|---|---|---|---|
| 100 across | 8 to 11 | 0.896 | 0.811 |
| 120 across | 10 to 13 | 0.926 | 0.895 |
| 170 across | 14 to 19 | 0.954 | 0.916 |
| 120 across with small tiles | 19 to 26 small ones | 0.967 | 0.945 |

- By eye, every face is easy to recognise with small tiles, better than with 170 tiles across. At 120 the faces are patchy.
- **The join:** the small tiles lie in an oval around each head. A box was tried too, but its corners show as fine squares in the background. With the oval the change is hard to see from a normal distance, and visible from close by.
- **The price:** photos in the small tiles are half as wide, 1.7 mm on a 16-inch-wide print. And there, "no repeats within 2 tiles" means 2 small tiles.

## The grid from the faces, or always 100?

`--tiles-across auto` against 100 tiles across, both with the other defaults. In each pair the first number is for 100, the second for auto. The last column is what looks better by eye (Claude's).

| target | auto chooses | color error near | structure | structure in faces | looks better |
|---|---|---|---|---|---|
| old_man | 60 | 4.5, 6.1 | 0.861, 0.673 | 0.991, 0.985 | 100 |
| woman_blue | 60 | 10.6, 12.0 | 0.844, 0.655 | 0.969, 0.967 | 100 |
| baby | 60 | 5.4, 6.8 | 0.858, 0.682 | 0.979, 0.972 | 100 |
| wedding_couple | 79 | 7.5, 7.9 | 0.836, 0.762 | 0.962, 0.947 | 100 |
| couple_garlands | 71 | 8.8, 9.5 | 0.831, 0.722 | 0.943, 0.937 | 100 |
| family_of_three | 120 | 5.1, 4.9 | 0.848, 0.891 | 0.954, 0.965 | auto, a little |
| family_bench | 120 and small tiles | 5.5, 5.2 | 0.891, 0.926 | 0.897, 0.965 | auto, clearly |
| graduation_group | 120 and small tiles | 6.2, 5.9 | 0.866, 0.905 | 0.894, 0.968 | auto, clearly |

- **Auto is better for only three of the eight.** The average hides this: structure in faces goes up from 0.949 to 0.963, but only because the two big groups gain so much.
- In portraits and couples, auto makes the eyes, the mouth and everything around the face coarser. 16 tiles are about the least a face needs, not what looks best.
- What the big tiles are good for: on a 16-inch-wide print, the photos in them are 5 to 7 mm wide instead of 4, so they are easier to see.
- So auto now never goes below 100, which is the better choice for the first five here and changes nothing for the groups. The table shows the old limit of 60, which is still there as `--larger-tiles`.
- The faces in family_of_three get 16 to 18 tiles, so no small ones, and are now harder to recognise than those in the bigger groups. The limit of 15 for small tiles may be too low; a higher one was not tried.

## Every photo, and the soft order

Averages over three targets only (old_man, wedding_couple, family_of_three), with the defaults and the customer's 50 photos. "Follows the order" is the correlation between a tile's column and its photo's place in the order: 0 is not at all, 1 is perfectly.

| setting | photos used | color error near | color error far | structure | structure in faces | tile change | follows the order |
|---|---|---|---|---|---|---|---|
| without `--every-photo` | 49.0 | 6.3 | 4.7 | 0.776 | 0.966 | 9.0 | 0.0 |
| every photo (default) | 50.0 | 6.3 | 4.7 | 0.776 | 0.966 | 9.0 | 0.0 |
| `--soft-order 0.25` | 50.0 | 6.4 | 4.9 | 0.769 | 0.966 | 9.2 | 0.2 |
| `--soft-order 0.5` | 50.0 | 6.7 | 5.2 | 0.761 | 0.964 | 9.6 | 0.5 |
| `--soft-order 1` | 50.0 | 7.4 | 5.9 | 0.751 | 0.962 | 10.4 | 0.7 |

- **Using every photo is free here**, because only about one photo was missing and it changes one tile. With many unused photos it would cost more.
- **The soft order has a price at every strength.** At 0.5 it is small in the faces, but the color error far away grows by about a tenth. It stays off by default.

## Starred photos

The 12 starred photos on family_bench (120 across), on old_man and wedding_couple (100 across). Color error is the average Lab distance to the picture below them.

| target | color error, best color only | color error, spread out (default) |
|---|---|---|
| family_bench | 20.7 | 23.6 |
| old_man | 28.3 | 32.5 |
| wedding_couple | 24.7 | 26.6 |

- Spreading them costs 2 to 4 Lab, and every photo is easier to find. On old_man the face fills most of the picture, so they stay near the edges.
- **Gap around heads.** That table was made when a starred photo could touch hair. They now stay a third of the face's width away from a box with room for hair. All 12 still fit at full size on the targets that were checked, except old_man: his head fills the whole picture, so no starred photo is drawn large and the run says so.

## Prints

- family_bench on A3 with 3 mm bleed: Windows' PDF reader measures 426.00 x 303.00 mm, and 420.00 x 297.00 mm after cutting. The PNG is 425.96 x 303.02 mm, because it has whole pixels.
- Most memory used: 411 MB for A3 (18 megapixels), 439 MB for 16x24 inches (35 megapixels). The check before a print asks for 350 MB plus 10 bytes per pixel, because originals from phones are larger than the test photos.

## Copies of one photo

Photos are compared as 64 x 64 pictures, on 42 test photos that were saved again at five sizes, and on every pair of the test photos:

| pair | biggest difference | average difference |
|---|---|---|
| saved again at 1600 pixels | up to 8 | up to 0.8 |
| saved again at 800 pixels | up to 14 | up to 1.7 |
| saved again at 480 pixels | up to 19 | up to 3.1 |
| saved again at 320 pixels | up to 31 | up to 4.6 |
| two different photos | 127 and more | 19 and more |

Two photos count as one below 20 and 4. So some 320 pixel copies are missed. In the three same-family sets no two shots were merged.

## All settings

| setting | wide_near | wide_far | wide_structure | face_structure | tile_change | repeat_above | repeat_near | repeat_pattern | photos_used | top_photo |
|---|---|---|---|---|---|---|---|---|---|---|
| crops 1, grid from photo size, shift 0.3, overlay 0 | 14.3 | 11.9 | 0.629 | 0.859 | 6.2 | 0.0 | 0.0 | 25.2 | 49.4 | 5.4 |
| crops 1, 60 across, shift 0.3, overlay 0 | 14.9 | 11.9 | 0.521 | 0.783 | 6.0 | 0.0 | 0.0 | 23.8 | 49.2 | 5.5 |
| crops 7, 60 across, shift 0.3, overlay 0 | 11.2 | 7.8 | 0.560 | 0.814 | 4.2 | 0.0 | 0.0 | 24.3 | 49.1 | 5.5 |
| crops 1, 40 across, shift 0.3, overlay 0 | 16.8 | 11.9 | 0.357 | 0.682 | 5.8 | 0.0 | 0.0 | 21.8 | 48.4 | 5.7 |
| crops 1, 80 across, shift 0.3, overlay 0 | 14.1 | 11.9 | 0.638 | 0.838 | 6.1 | 0.0 | 0.0 | 25.5 | 49.2 | 5.4 |
| crops 1, 100 across, shift 0.3, overlay 0 | 13.8 | 11.9 | 0.709 | 0.866 | 6.2 | 0.0 | 0.0 | 26.1 | 49.4 | 5.4 |
| crops 1, 60 across, shift 0.45, overlay 0 | 12.5 | 9.6 | 0.554 | 0.810 | 8.9 | 0.0 | 0.0 | 23.8 | 49.2 | 5.5 |
| crops 1, 60 across, shift 0.6, overlay 0 | 10.3 | 7.4 | 0.585 | 0.831 | 11.7 | 0.0 | 0.0 | 23.8 | 49.2 | 5.5 |
| crops 1, 60 across, shift 0.3, overlay 0.1 | 13.4 | 10.7 | 0.576 | 0.819 | 8.0 | 0.0 | 0.0 | 23.8 | 49.2 | 5.5 |
| crops 1, 60 across, shift 0.3, overlay 0.2 | 11.9 | 9.5 | 0.634 | 0.853 | 10.4 | 0.0 | 0.0 | 23.8 | 49.2 | 5.5 |
| crops 1, 60 across, shift 0.3, overlay 0.3 | 10.4 | 8.3 | 0.694 | 0.884 | 13.0 | 0.0 | 0.0 | 23.8 | 49.2 | 5.5 |
| crops 1, 60 across, shift 0.3, overlay 0, random order | 15.5 | 12.6 | 0.525 | 0.786 | 6.3 | 0.0 | 0.0 | 10.3 | 49.4 | 4.5 |
| crops 7, 40 across, shift 0.3, overlay 0 | 13.6 | 7.9 | 0.392 | 0.702 | 4.0 | 0.0 | 0.0 | 22.0 | 48.5 | 5.6 |
| crops 7, 40 across, shift 0.6, overlay 0 | 11.1 | 5.1 | 0.414 | 0.728 | 7.8 | 0.0 | 0.0 | 22.0 | 48.5 | 5.6 |
| crops 7, 40 across, shift 0.6, overlay 0.2 | 8.9 | 4.1 | 0.533 | 0.804 | 10.7 | 0.0 | 0.0 | 22.0 | 48.5 | 5.6 |
| crops 7, 60 across, shift 0.6, overlay 0 | 8.3 | 4.9 | 0.602 | 0.842 | 8.2 | 0.0 | 0.0 | 24.3 | 49.1 | 5.5 |
| crops 7, 60 across, shift 0.6, overlay 0.2 | 6.6 | 3.9 | 0.703 | 0.892 | 10.9 | 0.0 | 0.0 | 24.3 | 49.1 | 5.5 |
| crops 1, 80 across, shift 0.6, overlay 0 | 9.2 | 7.3 | 0.724 | 0.889 | 11.9 | 0.0 | 0.0 | 25.5 | 49.2 | 5.4 |
| crops 1, 80 across, shift 0.6, overlay 0.2 | 7.3 | 5.8 | 0.804 | 0.926 | 14.7 | 0.0 | 0.0 | 25.5 | 49.2 | 5.4 |
| crops 7, 80 across, shift 0.3, overlay 0 | 10.0 | 7.9 | 0.692 | 0.875 | 4.4 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.3, overlay 0.1 | 9.0 | 7.1 | 0.734 | 0.897 | 6.0 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.3, overlay 0.2 | 8.0 | 6.3 | 0.776 | 0.918 | 8.1 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.3, overlay 0.3 | 7.0 | 5.5 | 0.818 | 0.936 | 10.4 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.45, overlay 0 | 8.4 | 6.3 | 0.721 | 0.892 | 6.4 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.45, overlay 0.1 | 7.5 | 5.7 | 0.761 | 0.911 | 7.8 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.45, overlay 0.2 | 6.7 | 5.0 | 0.800 | 0.928 | 9.6 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.45, overlay 0.3 | 5.8 | 4.4 | 0.838 | 0.944 | 11.6 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.6, overlay 0 | 6.9 | 4.8 | 0.747 | 0.905 | 8.5 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.6, overlay 0.1 | 6.2 | 4.3 | 0.784 | 0.922 | 9.5 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.6, overlay 0.2 | 5.5 | 3.8 | 0.820 | 0.937 | 11.0 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 80 across, shift 0.6, overlay 0.3 | 4.8 | 3.3 | 0.856 | 0.951 | 12.8 | 0.0 | 0.0 | 26.5 | 49.2 | 5.5 |
| crops 7, 100 across, shift 0.3, overlay 0 | 9.5 | 7.9 | 0.771 | 0.906 | 4.4 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.3, overlay 0.1 | 8.5 | 7.1 | 0.805 | 0.923 | 6.0 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.3, overlay 0.2 | 7.5 | 6.3 | 0.838 | 0.939 | 8.1 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.3, overlay 0.3 | 6.6 | 5.5 | 0.870 | 0.953 | 10.2 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.45, overlay 0 | 7.8 | 6.3 | 0.803 | 0.922 | 6.6 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.45, overlay 0.1 | 7.0 | 5.7 | 0.834 | 0.936 | 7.8 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.45, overlay 0.2 | 6.2 | 5.0 | 0.863 | 0.949 | 9.6 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.45, overlay 0.3 | 5.4 | 4.4 | 0.891 | 0.961 | 11.5 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.6, overlay 0 | 6.2 | 4.8 | 0.831 | 0.935 | 8.6 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.6, overlay 0.1 | 5.5 | 4.3 | 0.858 | 0.947 | 9.6 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.6, overlay 0.2 | 4.9 | 3.8 | 0.884 | 0.957 | 11.0 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 100 across, shift 0.6, overlay 0.3 | 4.3 | 3.3 | 0.908 | 0.967 | 12.7 | 0.0 | 0.0 | 27.3 | 49.5 | 5.5 |
| crops 7, 60 across, shift 0.3, overlay 0, random order | 11.7 | 8.5 | 0.561 | 0.810 | 4.5 | 0.0 | 0.0 | 10.6 | 49.6 | 5.0 |
| crops 7, 80 across, shift 0.3, overlay 0, random order | 10.7 | 8.6 | 0.688 | 0.877 | 4.6 | 0.0 | 0.0 | 11.1 | 49.8 | 4.9 |
| crops 7, 80 across, shift 0.45, overlay 0, random order | 8.9 | 6.8 | 0.719 | 0.893 | 6.9 | 0.0 | 0.0 | 11.1 | 49.8 | 4.9 |
| crops 7, 80 across, shift 0.45, overlay 0.1, random order | 8.0 | 6.1 | 0.759 | 0.911 | 8.2 | 0.0 | 0.0 | 11.1 | 49.8 | 4.9 |
| crops 7, 80 across, shift 0.45, overlay 0.2, random order | 7.1 | 5.4 | 0.798 | 0.928 | 10.1 | 0.0 | 0.0 | 11.1 | 49.8 | 4.9 |
| crops 7, 80 across, shift 0.6, overlay 0, random order | 7.2 | 5.2 | 0.746 | 0.906 | 9.0 | 0.0 | 0.0 | 11.1 | 49.8 | 4.9 |
| crops 7, 80 across, shift 0.6, overlay 0.1, random order | 6.5 | 4.7 | 0.783 | 0.922 | 10.1 | 0.0 | 0.0 | 11.1 | 49.8 | 4.9 |
| crops 7, 80 across, shift 0.6, overlay 0.2, random order | 5.7 | 4.1 | 0.819 | 0.937 | 11.6 | 0.0 | 0.0 | 11.1 | 49.8 | 4.9 |
| crops 7, 100 across, shift 0.45, overlay 0, random order | 8.3 | 6.9 | 0.802 | 0.922 | 7.0 | 0.0 | 0.0 | 11.5 | 49.8 | 4.8 |
| crops 7, 100 across, shift 0.45, overlay 0.1, random order | 7.4 | 6.2 | 0.833 | 0.937 | 8.3 | 0.0 | 0.0 | 11.5 | 49.8 | 4.8 |
| crops 7, 100 across, shift 0.45, overlay 0.2, random order | 6.6 | 5.5 | 0.862 | 0.949 | 10.1 | 0.0 | 0.0 | 11.5 | 49.8 | 4.8 |
| crops 7, 100 across, shift 0.6, overlay 0, random order | 6.5 | 5.2 | 0.831 | 0.935 | 9.2 | 0.0 | 0.0 | 11.5 | 49.8 | 4.8 |
| crops 7, 100 across, shift 0.6, overlay 0.1, random order | 5.9 | 4.7 | 0.858 | 0.947 | 10.2 | 0.0 | 0.0 | 11.5 | 49.8 | 4.8 |
| crops 7, 100 across, shift 0.6, overlay 0.2, random order | 5.2 | 4.1 | 0.884 | 0.958 | 11.7 | 0.0 | 0.0 | 11.5 | 49.8 | 4.8 |
| crops 7, 100 across, shift 0.45, overlay 0, random order, face-safe crops | 8.4 | 7.0 | 0.793 | 0.922 | 7.1 | 0.0 | 0.0 | 11.1 | 49.8 | 4.5 |
| crops 7, 100 across, shift 0.45, overlay 0.2, random order, face-safe crops | 6.7 | 5.6 | 0.854 | 0.949 | 10.2 | 0.0 | 0.0 | 11.1 | 49.8 | 4.5 |
| crops 7, grid from faces, shift 0.45, overlay 0, random order, face-safe crops, small tiles on faces | 9.1 | 7.0 | 0.700 | 0.944 | 7.0 | 0.0 | 1.1 | 11.0 | 49.6 | 4.5 |
| crops 7, grid from faces, shift 0.45, overlay 0.2, random order, face-safe crops, small tiles on faces | 7.3 | 5.6 | 0.777 | 0.963 | 10.2 | 0.0 | 1.1 | 11.0 | 49.6 | 4.5 |

Only family_bench and graduation_group:

| setting | wide_near | wide_far | wide_structure | face_structure | tile_change | repeat_above | repeat_near | repeat_pattern | photos_used | top_photo |
|---|---|---|---|---|---|---|---|---|---|---|
| crops 7, 100 across, shift 0.45, overlay 0, random order, face-safe crops | 7.4 | 5.6 | 0.822 | 0.842 | 5.9 | 0.0 | 0.0 | 10.7 | 50.0 | 4.2 |
| crops 7, 100 across, shift 0.45, overlay 0.2, random order, face-safe crops | 5.9 | 4.4 | 0.878 | 0.896 | 8.9 | 0.0 | 0.0 | 10.7 | 50.0 | 4.2 |
| crops 7, 120 across, shift 0.45, overlay 0, random order, face-safe crops | 7.0 | 5.6 | 0.871 | 0.886 | 6.1 | 0.0 | 0.0 | 10.8 | 50.0 | 4.2 |
| crops 7, 120 across, shift 0.45, overlay 0.2, random order, face-safe crops | 5.6 | 4.4 | 0.913 | 0.926 | 8.9 | 0.0 | 0.0 | 10.8 | 50.0 | 4.2 |
| crops 7, 170 across, shift 0.45, overlay 0, random order, face-safe crops | 6.8 | 5.7 | 0.923 | 0.930 | 6.3 | 0.0 | 0.0 | 11.2 | 50.0 | 4.2 |
| crops 7, 170 across, shift 0.45, overlay 0.2, random order, face-safe crops | 5.4 | 4.5 | 0.948 | 0.954 | 9.1 | 0.0 | 0.0 | 11.2 | 50.0 | 4.2 |
| crops 7, grid from faces, shift 0.45, overlay 0, random order, face-safe crops, small tiles on faces | 7.0 | 5.6 | 0.875 | 0.949 | 6.1 | 0.0 | 4.2 | 10.4 | 50.0 | 4.1 |
| crops 7, grid from faces, shift 0.45, overlay 0.2, random order, face-safe crops, small tiles on faces | 5.6 | 4.5 | 0.915 | 0.967 | 9.0 | 0.0 | 4.2 | 10.4 | 50.0 | 4.1 |

Faces: 7 crops, shift 0.6, overlay 0. Width in tiles, then structure.

| face | part of the width | 40 across | 60 across | 80 across | 100 across |
|---|---|---|---|---|---|
| old_man, man | 73% | 29 tiles: 0.98 | 44 tiles: 0.99 | 58 tiles: 0.99 | 73 tiles: 0.99 |
| woman_blue, woman | 59% | 24 tiles: 0.95 | 35 tiles: 0.96 | 47 tiles: 0.96 | 59 tiles: 0.97 |
| baby, baby | 31% | 12 tiles: 0.91 | 19 tiles: 0.95 | 25 tiles: 0.97 | 31 tiles: 0.98 |
| wedding_couple, groom | 19% | 8 tiles: 0.77 | 11 tiles: 0.88 | 15 tiles: 0.94 | 19 tiles: 0.94 |
| wedding_couple, bride | 22% | 9 tiles: 0.84 | 13 tiles: 0.92 | 17 tiles: 0.95 | 22 tiles: 0.96 |
| couple_garlands, man | 33% | 13 tiles: 0.88 | 20 tiles: 0.94 | 26 tiles: 0.96 | 33 tiles: 0.96 |
| couple_garlands, woman | 25% | 10 tiles: 0.82 | 15 tiles: 0.90 | 20 tiles: 0.94 | 25 tiles: 0.93 |
| family_of_three, mother | 14% | 5 tiles: 0.54 | 8 tiles: 0.75 | 11 tiles: 0.90 | 14 tiles: 0.93 |
| family_of_three, father | 14% | 6 tiles: 0.56 | 8 tiles: 0.78 | 11 tiles: 0.91 | 14 tiles: 0.95 |
| family_of_three, child | 15% | 6 tiles: 0.68 | 9 tiles: 0.84 | 12 tiles: 0.93 | 15 tiles: 0.96 |
| family_bench, man_left | 10% | 4 tiles: 0.26 | 6 tiles: 0.60 | 8 tiles: 0.74 | 10 tiles: 0.86 |
| family_bench, man_middle | 10% | 4 tiles: 0.44 | 6 tiles: 0.69 | 8 tiles: 0.82 | 10 tiles: 0.89 |
| family_bench, woman | 11% | 4 tiles: 0.43 | 7 tiles: 0.71 | 9 tiles: 0.84 | 11 tiles: 0.90 |
| family_bench, girl | 8% | 3 tiles: 0.28 | 5 tiles: 0.62 | 6 tiles: 0.65 | 8 tiles: 0.77 |
| graduation_group, grandfather | 9% | 4 tiles: 0.31 | 6 tiles: 0.43 | 8 tiles: 0.68 | 9 tiles: 0.81 |
| graduation_group, grandmother | 10% | 4 tiles: 0.46 | 6 tiles: 0.63 | 8 tiles: 0.74 | 10 tiles: 0.85 |
| graduation_group, girl | 10% | 4 tiles: 0.44 | 6 tiles: 0.64 | 8 tiles: 0.77 | 10 tiles: 0.87 |
| graduation_group, graduate | 9% | 4 tiles: 0.44 | 5 tiles: 0.50 | 7 tiles: 0.72 | 9 tiles: 0.76 |
| graduation_group, brother | 10% | 4 tiles: 0.37 | 6 tiles: 0.58 | 8 tiles: 0.77 | 10 tiles: 0.90 |
| graduation_group, woman | 10% | 4 tiles: 0.31 | 6 tiles: 0.65 | 8 tiles: 0.80 | 10 tiles: 0.88 |

Faces: 7 crops, shift 0.6, overlay 0.2. Width in tiles, then structure.

| face | part of the width | 40 across | 60 across | 80 across | 100 across |
|---|---|---|---|---|---|
| old_man, man | 73% | 29 tiles: 0.98 | 44 tiles: 0.99 | 58 tiles: 0.99 | 73 tiles: 0.99 |
| woman_blue, woman | 59% | 24 tiles: 0.97 | 35 tiles: 0.97 | 47 tiles: 0.98 | 59 tiles: 0.98 |
| baby, baby | 31% | 12 tiles: 0.94 | 19 tiles: 0.97 | 25 tiles: 0.98 | 31 tiles: 0.99 |
| wedding_couple, groom | 19% | 8 tiles: 0.84 | 11 tiles: 0.92 | 15 tiles: 0.96 | 19 tiles: 0.96 |
| wedding_couple, bride | 22% | 9 tiles: 0.89 | 13 tiles: 0.94 | 17 tiles: 0.97 | 22 tiles: 0.98 |
| couple_garlands, man | 33% | 13 tiles: 0.92 | 20 tiles: 0.96 | 26 tiles: 0.97 | 33 tiles: 0.97 |
| couple_garlands, woman | 25% | 10 tiles: 0.88 | 15 tiles: 0.93 | 20 tiles: 0.96 | 25 tiles: 0.95 |
| family_of_three, mother | 14% | 5 tiles: 0.69 | 8 tiles: 0.83 | 11 tiles: 0.93 | 14 tiles: 0.95 |
| family_of_three, father | 14% | 6 tiles: 0.70 | 8 tiles: 0.85 | 11 tiles: 0.94 | 14 tiles: 0.97 |
| family_of_three, child | 15% | 6 tiles: 0.78 | 9 tiles: 0.90 | 12 tiles: 0.96 | 15 tiles: 0.97 |
| family_bench, man_left | 10% | 4 tiles: 0.43 | 6 tiles: 0.72 | 8 tiles: 0.83 | 10 tiles: 0.91 |
| family_bench, man_middle | 10% | 4 tiles: 0.59 | 6 tiles: 0.79 | 8 tiles: 0.88 | 10 tiles: 0.93 |
| family_bench, woman | 11% | 4 tiles: 0.56 | 7 tiles: 0.81 | 9 tiles: 0.89 | 11 tiles: 0.94 |
| family_bench, girl | 8% | 3 tiles: 0.44 | 5 tiles: 0.73 | 6 tiles: 0.76 | 8 tiles: 0.85 |
| graduation_group, grandfather | 9% | 4 tiles: 0.47 | 6 tiles: 0.59 | 8 tiles: 0.78 | 9 tiles: 0.87 |
| graduation_group, grandmother | 10% | 4 tiles: 0.60 | 6 tiles: 0.75 | 8 tiles: 0.83 | 10 tiles: 0.90 |
| graduation_group, girl | 10% | 4 tiles: 0.58 | 6 tiles: 0.74 | 8 tiles: 0.85 | 10 tiles: 0.91 |
| graduation_group, graduate | 9% | 4 tiles: 0.58 | 5 tiles: 0.63 | 7 tiles: 0.80 | 9 tiles: 0.83 |
| graduation_group, brother | 10% | 4 tiles: 0.54 | 6 tiles: 0.71 | 8 tiles: 0.85 | 10 tiles: 0.94 |
| graduation_group, woman | 10% | 4 tiles: 0.49 | 6 tiles: 0.76 | 8 tiles: 0.87 | 10 tiles: 0.92 |
