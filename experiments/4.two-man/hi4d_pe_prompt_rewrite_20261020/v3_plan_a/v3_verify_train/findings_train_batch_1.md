# Train batch 1 — visual QC, all 24 panels opened (read-only)

Verdict counts (q1 = "Person 1" vs tile 3 / q1b = "Person 2" vs tile 4):
- MATCHES the fed tile: q1 17, q1b 16. MATCHES the other tile (swap): q1 1, q1b 1 (both n=6).
- MATCHES_NEITHER: 0 / 0. UNCLEAR: q1 6 (n=12,13,14,15,21,23), q1b 7 (+n=22).
- q2: ok 23, wrong_interaction 1 (n=6), copied_from_source 0.
- q4 flagged 6: n=7 (both persons anchored "on the left in <image1>"); n=13/14/15/21 (identical
  mirrored pose sentence for both persons, incl. an "arm extended outward to the side" clause
  neither tile shows); n=22 (Person 2's "arm extended backward and outward" contradicts tile 4,
  whose arms both project forward-left).

Words-vs-fed-skeleton mismatch (the historical bug class) — 1 case:
- n=6 `train_pair09_bend09_cam88_000101_000027`: q1 MATCHES_IMAGE4_instead, q1b MATCHES_IMAGE3_instead.
  Tile 3 = deep forward-folded crouch, tile 4 = vertical figure with an arm hanging down/out; the
  words give Person 1 the upright arm-out stance and Person 2 the forward-tilted torso. GT tile 2
  shows the camo man (Person 1) bent over and the blue-polo man (Person 2) upright with hands on his
  shoulders — so the fed skeleton is correct and the WORDS describe the wrong human; the same swap
  reverses the contact direction, hence q2 = wrong_interaction. No MATCHES_NEITHER case.

Contamination totals (q3):
- False colour words on the white isolated skeletons: 3 records / 6 strings — n=11, n=17, n=20
  ("red skeleton in <image3>", "blue skeleton in <image4>").
- Guide-colour leakage that is factually true but still scaffold: 1 record / 2 strings — n=21 ("white skeleton ...").
- Echoed instruction: 1 record / 1 string — n=16 ("without mentioning the target interaction").
- Pixel/distance numbers: 0. References to a target/5th photo: 0.

Bottom line: the fix is NOT fully verified — 1/24 records still has words on the wrong human's
skeleton, and 13/24 give pose text too generic or too mirror-symmetric to check at all (UNCLEAR).
