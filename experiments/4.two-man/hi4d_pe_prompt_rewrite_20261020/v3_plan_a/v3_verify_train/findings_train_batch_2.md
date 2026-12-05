# Train batch 2 — visual QC of 24 panels (all 24 opened, read-only)

Method: every panel was opened with an image reader, and each skeleton tile was re-rendered as a pixel map
(white = tile3/tile4, R/B = tile5) so limbs were attributed by which tile draws them, not by where they
overlay the bodies; JSON coordinates are panel pixels. `q1b` mirrors `q1`: `MATCHES_IMAGE4` = correct
binding, `MATCHES_IMAGE3_instead` = Person 2's words describe `<image3>`.

## Counts (24 records)

- q1 (Person 1 vs tile 3): MATCHES_IMAGE3 22 · MATCHES_IMAGE4_instead 1 · MATCHES_NEITHER 0 · UNCLEAR 1
- q1b (Person 2 vs tile 4): MATCHES_IMAGE4 22 · MATCHES_IMAGE3_instead 1 · MATCHES_NEITHER 0 · UNCLEAR 1
- q2 (interaction vs tile 2 GT): ok 24 · wrong_interaction 0 · copied_from_source 0
- q3 contamination total: **0 strings across all 24 prompts** — no colour words attached to `<image3>` or
  `<image4>`, no pixel/distance numbers, no target/5th-photo reference, no echoed instruction
- q4 (other binding defect): ok 18 · flagged 6 (n=11, 12, 16, 19, 23, 24)

## q1 = MATCHES_IMAGE4_instead / MATCHES_NEITHER

- **n=11 `train_pair09_bend09_cam88_000009_000130`** (left_actor=B, is_crossed=true) — the only swap.
  `<image3>` = pose_B draws both arms extended far left (y153 x705 → y178 x617), the standing man reaching
  onto the other's shoulder; tile4 is the forward-bent man with both arms hanging (y261/y263). The prompt
  gives Person 1 "arms lowered at his sides / slightly bent-forward" (= tile4) and Person 2 "one arm
  extended across to hold Person 1's shoulder" (= tile3); both clothing anchors inverted as well.

## Disagreement with the "fix verified" expectation

Partly earned, not fully. 22/24 bind the pose text to the correct fed skeleton, including the hardest frames
(n=14 crossed, n=17/n=19 tight clinch), but n=11 is a live words-vs-fed-skeleton swap and n=19/n=24 (both
`side_ambiguous=true`, both source frame 000080) carry swapped clothing anchors — residual defects concentrate
exactly in the ambiguous/crossed frames. n=3 (147 words) has no per-person pose text at all, so it is ungradeable.
