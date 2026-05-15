# Train/Test Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side.
- Confirmed the test wrapper points at `eval/test/ids.txt` and writes `scoring/scores_test.json`.
- Confirmed the train wrapper points at `eval/train/ids.txt` and writes `scoring/scores_train.json`.
- Checked for train/test cross-imports and paper-agreement metric names in the split files and reference schema.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent at handoff.
- Ran `bash -n` on both split wrapper scripts.
- Checked that every metric in `scoring/reference.json` has `higher_is_better`, `coefficient`, and `description`.

## Changes Made

- Fixed the hardcoded reconstruction-path failure mode in both split wrappers. The scripts now treat the third argument as either a specific method output tree or a discovery root. If omitted, they search under `data/compressed/<dataset>_K<K>_T<T>` for a tree containing all required split reconstructions.
- Made ambiguous discovery explicit. If the default root contains multiple complete candidate output trees, the wrapper exits and lists them instead of silently scoring one fixed method. This is better for improve-mode because a new same-setting method cannot be ignored without notice.
- Added a top-level `_slice` marker to generated split score JSON files: `"train"` for `evaluate_train.sh`, `"test"` for `evaluate_test.sh`.
- Filled in missing metric descriptions for the non-Kodak reference experiments and the generation FID metric. No paper-agreement metrics were added.

## Current Design

- Split style is a deterministic 12/12 Kodak24 image split.
- Both slices use the same scoring protocol and the same method interface: original images plus method-produced `*_decomp.png` reconstructions.
- The split evaluates benefit metrics (`fid`, `psnr`, `ssim`, `lpips`) together with the bitrate constraint (`bpp`), so a shortcut that improves naturalness by spending more bits should be penalized.
- After the first real split run, LPIPS is the active primary metric for `kodak24_compression`. FID remains scored, but the 12-image train/test slices showed enough FID variance that using FID as the primary split gate produced a false calibration failure against the full-paper Kodak24 value.
- Test resistance comes from held-out source images rather than a different metric family or OOD domain. That is appropriate for the active core claim, which is low-bitrate Kodak24 compression quality, but the small sample count makes FID variance a real concern.

## Runtime Concerns for the Next Iteration

- The shared evaluator still derives the result key from bitrate (`Ours_<bpp>bpp`). Same-bitrate method variants can collide in a score file. The split wrappers now avoid silently selecting a baked-in directory, but a future scorer pass should consider method identifiers that are independent of bitrate.
- The default discovery root currently has multiple historical Kodak K=256/T=1000 output trees in this workspace, so running a split wrapper without the third argument should fail with an explicit ambiguity message. Existing job scripts that pass a specific output tree should keep working.
- The active split has only 12 test images. PSNR/LPIPS/SSIM should be stable enough, but FID on such a small slice may be noisy. Treat train/test FID gaps as directional unless a later runner confirms calibration.
- Only `kodak24_compression` is actively split. Other experiments remain reference context until a future stage adds data and split wrappers for them.
