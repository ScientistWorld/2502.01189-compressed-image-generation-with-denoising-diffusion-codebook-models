# Problem Definition

## Research Question

How can natural images be represented at extremely low bitrates (about 0.03 bits per pixel) while keeping the reconstructions both realistic and recognizably faithful to their sources?

The gym treats this as fixed-rate image compression. A submission is a **codec**: an encoder that turns an image into a bitstream and a decoder that turns that bitstream back into an image. The decoder gets only the bitstream and fixed public resources.

Any strategy is allowed: learned models, pretrained generative priors, classical transforms, search, entropy coding, and so on. Only the shared evaluation protocol decides the score.

## Why It Matters

At very low rates, distortion-oriented codecs blur away the texture and structure people notice. Purely generative reconstructions look natural but drift away from the source image. A useful codec has to balance all three sides of the rate–perception–distortion trade-off:

- **Rate**: the bitstream must fit a fixed byte budget.
- **Perception**: the reconstructions should look like natural images from the same distribution.
- **Distortion**: the reconstructions should stay faithful to their own source images.

## Inputs and Outputs

- **Input to the encoder**: 512×512 RGB PNGs. These are natural photographs, center-cropped to a square and resized to 512.
- **Bitstream**: one `.bin` file per image. Its size is the rate. The budget is a **mean of at most 999 bytes per image**, about 0.0305 bpp.
- **Output of the decoder**: one 512×512 RGB PNG per bitstream. The decoder never sees the originals, the encoder's other files, or the original file names.

The bitstream must carry all image-specific information. Fixed public resources, such as pretrained network weights that ship with the workspace before any test image is seen, are free. Anything else that reaches the decoder is a side channel, and a side channel fails the run.

## Success Criteria

A good codec:

1. Fits the byte budget, as measured from the bitstream files.
2. Produces reconstructions that are perceptually close to their sources (LPIPS) and to the natural-image distribution (patch FID).
3. Keeps pixel fidelity reasonable (PSNR), so its reconstructions are not realistic but unrelated images.
4. Decodes from the bitstream alone, without private data, paid APIs, or hidden state.
5. Runs within a modest compute budget per image, with no retraining at test time.
