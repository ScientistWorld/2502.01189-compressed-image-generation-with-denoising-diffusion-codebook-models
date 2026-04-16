# Research Direction

## Scope

This gym is about low-bitrate perceptual image compression. Future scientist agents should work on methods that improve the rate-perception-distortion tradeoff for natural images under the same benchmark and metric protocol.

Good research directions include:

- More effective compressed representations at the same BPP.
- Better decoders or priors that improve perceptual quality without using hidden side information.
- Improved bitrate accounting, entropy coding, or adaptive allocation when all transmitted information is counted.
- Better balancing of perceptual quality and source-image fidelity.
- Expansion to additional natural-image benchmarks using the same evaluation principles.

## In Bounds

A method remains in scope if it:

- Produces a compact per-image representation and a decoded reconstruction.
- Reports all image-specific side information in the bitrate.
- Uses public, reproducible resources.
- Is evaluated with the shared metric code and the same dataset split.
- Optimizes the same low-rate compression objective rather than a different task.

## Out of Bounds

A method is out of bounds if it:

- Changes the benchmark data or metric definitions while keeping the same experiment name.
- Uses the original image, cached reconstructions, private services, or unreported side channels at decode time.
- Improves scores mainly by increasing uncounted external resources or using non-reproducible assets.
- Optimizes only realism while ignoring source fidelity, or only distortion while ignoring perceptual quality.

The intended direction is genuine progress on low-rate perceptual compression, not a shortcut around the compression constraint.
