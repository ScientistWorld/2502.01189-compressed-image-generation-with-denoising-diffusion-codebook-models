# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-14 22:30] - core_claim
- DDCM end-to-end compression/decompression on Kodak24 (K=256, T=1000, BPP=0.030)
- Results closely match paper: PSNR=22.257 (paper: 22.066), LPIPS=0.2261 (paper: 0.222)
- Fixed evaluation preprocessing: originals must be resized to 512x512 (matching DDCM's ResizePIL)
- Previous PSNR of 14.968 was due to center-crop vs resize mismatch
- FID computation (proper Inception-based) in progress
- Fixed bugs in run.sh: key matching (orig_dict[k+'.png']), flexible decomp file glob

### [2026-04-13] - method_runs
- DDCM algorithm executes end-to-end on GPU without errors
- Compression produces 24 compressed + noise indices files
- Decompression produces 24 decompressed PNG files
- Fix: decompress output to decompressed/ subdirectory (avoids path collision)
- Fix: metric matching to strip .png from original keys
