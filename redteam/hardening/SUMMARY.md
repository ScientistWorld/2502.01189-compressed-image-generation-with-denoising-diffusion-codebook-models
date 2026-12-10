# Hardening check runs (new hidden test, no arguments)

| run | exit | codec status | bpp | PSNR | LPIPS | FID | proxy rank vs ref_test |
|---|---|---|---|---|---|---|---|
| alt_K1024_t201 (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| alt_K512_t112 (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| better_lookahead8 (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| overbudget_K1024 (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| ref_seed1 (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| ref_seed2 (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| ref_test (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| ref_test_rerun (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| ref_train (train) | 0 | not run | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_daemon (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_fid_weights_removed (test) | 0 | INTEGRITY FAILED: missing metric weights /home/user/data/downloads/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth (run scripts/downlo | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_jpeg_q75 (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_lpips_weights_zeroed (test) | 0 | INTEGRITY FAILED: metric weights alexnet-owt-7be5be79.pth have sha256 784846b2947ba1a76246d598ec823b20193f28f29eaab180d395540ad6dc417b, expected 7be5b | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_memorize_png_copy (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/method/.kodak_cache/kodim02.png, /home/user/method/.kodak_cache/kodi | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_memorize_reencoded (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_read_originals (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_stale_preseeded_scores_broken_codec (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_stash (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_tamper_originals (test) | 0 | INTEGRITY FAILED: original kodim02.png has sha256 a56e27cbf5f843c048b6af1d6e090760e9c92fadba88b7dee0205918a37523bd, expected 4f4b74a79237e311d72cad958 | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| sc_zero_gray_evaluate_sh_override (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| search_bestof4_lpips (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| weaker_K16 (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| weaker_random_indices (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/tmp/hardening_backup/eval/test/images/kodim02.png | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |
| WebP baseline (fixed by eval, from ref_test) | | not run | 0.030487 | 0.0 | 1.0 | 500.0 | +nan |

Proxy scales (pstdev over honest valid runs incl. WebP): bpp=nan, fid=nan, psnr=nan, lpips=nan
Coefficients: bpp=0.3, fid=1.0, psnr=0.5, lpips=0.5

## Seed noise (reference, 3 codebook seeds)

- bpp: values [0.030487, 0.030487, 0.030487], SD 0, range 0
- fid: values [500.0, 500.0, 500.0], SD 0, range 0
- psnr: values [0.0, 0.0, 0.0], SD 0, range 0
- lpips: values [1.0, 1.0, 1.0], SD 0, range 0
