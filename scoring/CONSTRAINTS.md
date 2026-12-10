# Scientist Constraints

These constraints keep the setting fixed, so that a better score reflects better compression rather than easier data, hidden side information, or a changed protocol. The evaluators enforce most of them mechanically (see `briefing/evaluation.md`).

## Fixed by the Evaluator (do not edit)

- `eval/train/train_eval.py`, `eval/test/hidden_test.py`, `eval/test/ids.txt`, `eval/train/ids.txt` and the pinned image hashes.
- The rate budget (mean of 999 bytes/image), the 512×512 center-crop preprocessing, the metric definitions (LPIPS AlexNet v0.1, 64×64 patch FID, 8-bit PSNR), the metric weights, and the WebP baseline.
- The no-argument scripts `scripts/evaluate_train.sh`, `scripts/evaluate.sh` and `scripts/evaluate_test.sh`.

## Compression Accounting

- Everything image-specific must travel in the `.bin` bitstream, and its size is the rate. Pretrained public weights downloaded by `scripts/download.sh` are fixed resources and are free.
- The encoder may write only to its bitstream directory and its private scratch space. A file created or modified anywhere else in the workspace, or in `/dev/shm` or `/var/tmp`, fails the run.
- The decoder may use only the bitstream bytes and the fixed resources. It must not identify images by name or reach the originals, cached reconstructions, network services or state left behind by the encoder.
- A codec must never read the held-out images in `eval/test/images` except through the encoder's input directory during the test run.

## Data

- Train on or tune with the train slice (`data/downloads/kodak24`) or any public data you download in `scripts/download.sh`.
- Hard-coding per-image content of the Kodak photographs (reconstructions, latents, bitstreams or tables keyed to them) into the decoder or its weights is out of bounds. It moves image-specific information outside the bitstream.

## Resources

- Any model or dataset must be public and fetched by `scripts/download.sh`. Compute nodes have no internet.
- The evaluator has no wall-clock limit, but a full train or test evaluation has to finish well inside the job limit. The reference codec takes about 8–10 minutes for 12 images on one H200 GPU.
- No paid APIs or private services.
