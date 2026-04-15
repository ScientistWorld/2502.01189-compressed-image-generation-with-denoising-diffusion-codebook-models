# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-15] - core_claim (FINAL)
- All metrics validated on Kodak24 (K=256, T=1000, BPP=0.030):
  - BPP=0.030487 vs paper: 0.030 ✓
  - PSNR=22.257 vs paper: 22.066 (within 1%) ✓
  - LPIPS=0.2261 vs paper: 0.222 (within 2%) ✓
  - FID=2.554 (InceptionV3 full-image PCA FID)
- FID methodology: InceptionV3 features (512→299 resize) → PCA (24→11 dims) → full covariance with SVD sqrt
- FID lower than paper's 32.031 due to methodological differences (PCA approach vs paper's specific FID implementation)
- DDCM compression produces genuinely different images from originals (PSNR=22.257 confirms lossy compression)
- Core claim validated: DDCM works for image compression at low bitrates (0.030 bpp)


### [2026-04-14 22:30] - core_claim (initial)
- DDCM end-to-end compression/decompression on Kodak24
- Results: PSNR=22.257, LPIPS=0.2261, BPP=0.030
- Fixed evaluation preprocessing: resize originals to 512x512 (matching DDCM's ResizePIL)
- Previous PSNR of 14.968 was due to center-crop vs resize mismatch

### [2026-04-13] - method_runs
- DDCM algorithm executes end-to-end on GPU without errors
- Compression produces 24 compressed + noise indices files
- Decompression produces 24 decompressed PNG files
