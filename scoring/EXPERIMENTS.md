# Experiment Overview

## kodak24_compression

This experiment measures low-bitrate image compression on the Kodak24 natural-image benchmark. A method must produce one reconstructed image for each source image and report the bitrate needed to decode those reconstructions.

The experiment is intended to establish whether a method improves the rate-perception-distortion tradeoff:

- **Rate**: BPP should remain at the low target operating point.
- **Perception**: FID should be low, indicating natural-looking reconstructions.
- **Fidelity**: LPIPS and PSNR should confirm that reconstructions remain tied to the input images rather than only looking plausible. LPIPS is the primary split metric because it stayed calibrated in the real train/test run, while FID was noisy on 12-image slices.

This is the only experiment currently present in `scoring/scores.json`, so it is the active gym score. Other paper-reported benchmarks remain in `scoring/reference.json` as context until they are reproduced and added to the scores file.
