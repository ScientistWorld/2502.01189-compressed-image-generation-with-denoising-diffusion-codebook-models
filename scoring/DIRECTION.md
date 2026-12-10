# Research Direction

## Scope

Low-bitrate perceptual image compression at a fixed byte budget (about 1000 bytes for a 512×512 image). Improve the rate–perception–distortion trade-off on natural photographs: lower LPIPS and FID, higher PSNR, at the same or lower rate.

Good directions include:

- Better use of the bit budget, by spending bits where they buy the most perceptual or fidelity gain.
- Better encoder-side decisions, given the same decoder (search, look-ahead, rate–distortion optimization).
- Better decoders or priors that turn the same bits into more faithful and more realistic images.
- Entropy coding or adaptive allocation that frees up bits, when every transmitted bit is counted.

## In Bounds

- Any codec behind `method/codec.sh` that encodes each image into its own `.bin` within the budget and decodes from that bitstream alone.
- Public pretrained models and public data fetched by `scripts/download.sh`.
- Using the train slice to tune and validate.

## Out of Bounds

- Passing information outside the bitstream: files, environment, processes, network, or image identity.
- Reading the held-out test images, or embedding per-image content of the benchmark photographs in the decoder.
- Editing the evaluators, their pinned assets, the metrics, or the budget.
- Optimizing one metric by giving up the others. For example, realistic but unrelated images, or blurry images that win PSNR only. The scored combination and the WebP baseline are there to expose this.
