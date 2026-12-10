# Experiment Overview

## kodak24_compression

This experiment tests whether a codec can describe a natural photograph in about 1000 bytes (≈0.03 bits per pixel) and still decode an image that looks natural and stays recognizably the same picture.

Every codec gets the same per-image byte budget and the same 512×512 Kodak photographs. Development uses a public 12-image train slice; the held-out score uses the other 12 images. The experiment measures three sides of one trade-off at once:

- **Rate**: measured from the bitstream bytes and capped by the budget. Using fewer bytes is a small bonus; going over the budget fails the run.
- **Perception**: patch FID between reconstructions and originals. Realistic reconstructions score well; blurry or blocky ones score badly.
- **Fidelity**: LPIPS (primary) and PSNR between each reconstruction and its own source. They catch reconstructions that look realistic but show a different picture.

Each scores file also includes a classical-codec baseline (`WebP_0.030bpp`) at the same budget. The experiment establishes whether the submitted codec beats a conventional codec in perceptual quality at this extreme rate, and by how much it improves on the reference codec, beyond seed noise.

Other benchmarks from the paper (CLIC2020, DIV2K, ImageNet, generation quality) are kept under `_paper_reference_only` in `scoring/reference.json` as context. They are not scored.
