# Problem Definition

## Research Question

How can natural images be represented at extremely low bitrates while preserving both perceptual realism and recognizable fidelity to the original image?

This gym treats the task as image compression. A method receives RGB input images and must produce:

1. A compact representation containing all information needed for decoding.
2. A reconstructed RGB image decoded from that representation.

The method may use learned models, generative priors, classical codecs, or other compression strategies. Success is measured only by the shared evaluation protocol, not by any particular implementation style.

## Why It Matters

At very low bitrates, conventional distortion-focused compression can remove structure and texture that matter perceptually, while purely realistic generation can ignore the source image. Useful perceptual compression must balance all three sides of the rate-perception-distortion tradeoff:

- **Rate**: the compressed representation must stay small.
- **Perception**: reconstructions should look like natural images from the same distribution.
- **Distortion**: reconstructions should remain faithful to their source images.

## Inputs and Outputs

- **Input**: natural RGB images from the benchmark dataset.
- **Compressed output**: a bitstream or equivalent metadata sufficient to reproduce the reconstruction without access to the original image.
- **Decoded output**: reconstructed RGB images saved in the format expected by the evaluation scripts.

Any side information needed by the decoder must be counted in the reported bitrate unless it is an explicitly fixed public resource available to all methods before seeing the test images.

## Success Criteria

A successful solution should:

1. Achieve low perceptual distance from the benchmark image distribution.
2. Preserve enough source-image fidelity to avoid realistic but unrelated reconstructions.
3. Keep the bitrate at or below the target operating point.
4. Decode deterministically from the compressed representation and fixed public resources.
5. Work on the standard natural-image benchmark without using private data, paid APIs, or hidden side channels.
