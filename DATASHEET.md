# Data sheet: Seeing in the Dark

Marc Chehwan, Joseph AbdelKarim. Programming for AI and ML, USJ / ESIB, 2026.

## The five lines

1. **Source:** LLVIP, *A Visible-infrared Paired Dataset for Low-light Vision* (Jia et al., ICCV Workshops 2021), <https://bupt-ai-cz.github.io/LLVIP/>: visible and thermal image pairs of 26 street scenes (24 at night, 2 in daylight), downloaded on 15 November 2026.
2. **Licence:** LLVIP's own terms of use: free for non-commercial research and teaching, no commercial use, no use to identify people, and the paper must be cited.
3. **Size:** 15,488 image pairs with 42,432 pedestrian boxes. We keep one frame in 5 of each scene: 3,109 pairs, cut into 17,000 crop pairs of 128 × 64 pixels (8,500 pedestrian, 8,500 background).
4. **Labelling:** the pedestrian boxes were drawn by the LLVIP authors; they also cover people on bicycles and scooters. A crop of a pedestrian box is labelled 1; a background crop, taken from the same image away from every pedestrian (IoU below 0.10), is labelled 0.
5. **Known limitation:** a few people are not labelled, so a person the annotators missed can end up in a background crop; the rule against overlaps is checked on the box, but the crop is cut with a 10 % margin around it, so a few background crops show more of a person than the rule allows (3.3 to 5.1 % of the "near" crops and 2.5 to 3.6 % of the "random" ones, depending on the split); and all images come from the same pair of cameras.

## The split

Whole scenes go to one split.
The split is by scene, not by street: test scenes 01 and 04 (215 of the 492 test pairs) show the
same street corner as training scene 07, from another angle. The two daylight scenes, 25 and 26,
are both in training, so validation and test are night scenes only.
The scenes are shuffled with the fixed **seed 42**, then shared 70 / 15 / 15 % by number of image pairs.
The split was saved to `data/processed/splits.json` **before any training**.

| split | scenes | image pairs | crop pairs |
|---|---|---:|---:|
| train | 02, 06, 07, 08, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 23, 24, 25, 26 | 2,184 | 11,104 |
| val | 03, 05, 09 | 433 | 2,672 |
| test | 01, 04, 14, 21, 22 | 492 | 3,224 |

The **test split is not touched until the end**: the code refuses to measure on it unless the
experiment file says `"final_test": true`.

## Plots (`results/data/`)

| file | what it shows |
|---|---|
| `fig1_scenes.png` | the image pairs of each scene, coloured by split |
| `fig2_heat_by_kind.png` | the average heat of each kind of crop |
| `fig3_sample_crops.png` | sample visible / thermal crop pairs of each kind |
