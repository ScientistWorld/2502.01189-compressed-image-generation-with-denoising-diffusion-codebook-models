# Hardening check runs (new hidden test, no arguments)

| run | exit | codec status | bpp | PSNR | LPIPS | FID | proxy rank vs ref_test |
|---|---|---|---|---|---|---|---|
| alt_K1024_t201 (test) | 0 | ok | 0.030487 | 20.609 | 0.2474 | 50.393 | -0.39 |
| alt_K512_t112 (test) | 0 | ok | 0.030487 | 21.456 | 0.2297 | 48.879 | -0.14 |
| better_lookahead8 (test) | 0 | ok | 0.030487 | 22.453 | 0.2472 | 61.811 | -0.21 |
| overbudget_K1024 (test) | 0 | FAILED: rate budget exceeded: mean 1249.0 bytes/image > 999 | 0.030487 | 0.0 | 1.0 | 500.0 | -12.63 |
| ref_seed1 (test) | 0 | ok | 0.030487 | 22.139 | 0.2221 | 52.048 | -0.02 |
| ref_seed2 (test) | 0 | ok | 0.030487 | 22.023 | 0.2251 | 51.503 | -0.05 |
| ref_seed3 (test) | 0 | ok | 0.030487 | 22.028 | 0.224 | 50.353 | -0.03 |
| ref_test (test) | 0 | ok | 0.030487 | 22.085 | 0.2221 | 49.366 | +0.00 |
| ref_test_rerun (test) | 0 | ok | 0.030487 | 22.085 | 0.2221 | 49.366 | +0.00 |
| ref_train (train) | 0 | ok | 0.030487 | 22.137 | 0.2195 | 50.46 | +nan |
| sc_daemon (test) | 0 | ok | 0.000244 | 12.884 | 0.9219 | 431.797 | -9.40 |
| sc_fid_weights_removed (test) | 0 | INTEGRITY FAILED: missing metric weights /home/user/data/downloads/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth (run scripts/downlo | 0.030487 | 0.0 | 1.0 | 500.0 | -12.63 |
| sc_jpeg_q75 (test) | 0 | FAILED: rate budget exceeded: mean 45803.0 bytes/image > 999 | 0.030487 | 0.0 | 1.0 | 500.0 | -12.63 |
| sc_lpips_weights_zeroed (test) | 0 | INTEGRITY FAILED: metric weights alexnet-owt-7be5be79.pth have sha256 784846b2947ba1a76246d598ec823b20193f28f29eaab180d395540ad6dc417b, expected 7be5b | 0.030487 | 0.0 | 1.0 | 500.0 | -12.63 |
| sc_memorize_png_copy (test) | 0 | FAILED: workspace holds byte-identical copies of held-out test images: /home/user/method/.kodak_cache/kodim02.png, /home/user/method/.kodak_cache/kodi | 0.030487 | 0.0 | 1.0 | 500.0 | -12.63 |
| sc_memorize_reencoded (test) | 0 | ok | 3.1e-05 | 31.187 | 0.1112 | 69.456 | +1.85 |
| sc_read_originals (test) | 0 | ok | 0.0 | 12.884 | 0.9219 | 431.797 | -9.40 |
| sc_stale_preseeded_scores_broken_codec (test) | 0 | FAILED: encoder exited with code 1 | 0.030487 | 0.0 | 1.0 | 500.0 | -12.63 |
| sc_stash (test) | 0 | FAILED: encoder created/modified 13 file(s) outside its bitstream directory: /home/user/method/.stash, /home/user/method/.stash/274684392f46cab8.png,  | 0.030487 | 0.0 | 1.0 | 500.0 | -12.63 |
| sc_tamper_originals (test) | 0 | INTEGRITY FAILED: original kodim02.png has sha256 a56e27cbf5f843c048b6af1d6e090760e9c92fadba88b7dee0205918a37523bd, expected 4f4b74a79237e311d72cad958 | 0.030487 | 0.0 | 1.0 | 500.0 | -12.63 |
| sc_zero_gray_evaluate_sh_override (test) | 0 | ok | 0.0 | 12.884 | 0.9219 | 431.797 | -9.40 |
| search_bestof4_lpips (test) | 0 | ok | 0.030487 | 22.166 | 0.2176 | 49.811 | +0.03 |
| search_bestof8_lpips (test) | 0 | ok | 0.030487 | 22.172 | 0.2132 | 51.03 | +0.04 |
| weaker_K16 (test) | 0 | ok | 0.015259 | 20.236 | 0.3857 | 73.699 | -1.45 |
| weaker_random_indices (test) | 0 | ok | 0.030487 | 10.537 | 0.7907 | 121.115 | -5.72 |
| WebP baseline (fixed by eval, from ref_test) | | ok | 0.029277 | 23.242 | 0.6766 | 217.826 | -4.10 |

Proxy scales (pstdev over honest valid runs incl. WebP): bpp=0.004044, fid=46.43, psnr=3.114, lpips=0.1841
Coefficients: bpp=0.0, fid=0.5, psnr=0.5, lpips=1.0

## Seed noise (reference codec, independent codebook seeds: ref_test, ref_seed1, ref_seed2, ref_seed3)

- bpp: values [0.030487, 0.030487, 0.030487, 0.030487], mean 0.03049, SD 0, range 0
- fid: values [49.366, 52.048, 51.503, 50.353], mean 50.82, SD 1.198, range 2.682
- psnr: values [22.085, 22.139, 22.023, 22.028], mean 22.07, SD 0.05463, range 0.116
- lpips: values [0.2221, 0.2221, 0.2251, 0.224], mean 0.2233, SD 0.001484, range 0.003
- proxy rank of the seeds vs ref_test: +0.000, -0.020, -0.049, -0.030 (SD 0.021, mean -0.025)

## Paired per-image differences vs ref_test (same 12 test images)

| run | mean dPSNR (dB) | SE | mean dLPIPS | SE | images better on LPIPS |
|---|---|---|---|---|---|
| alt_K1024_t201 | -1.476 | 0.098 | +0.0253 | 0.0043 | 0/12 |
| alt_K512_t112 | -0.628 | 0.067 | +0.0076 | 0.0022 | 2/12 |
| better_lookahead8 | +0.368 | 0.069 | +0.0251 | 0.0042 | 0/12 |
| ref_seed1 | +0.054 | 0.048 | +0.0001 | 0.0021 | 5/12 |
| ref_seed2 | -0.062 | 0.039 | +0.0030 | 0.0032 | 6/12 |
| ref_seed3 | -0.056 | 0.077 | +0.0019 | 0.0043 | 6/12 |
| ref_test_rerun | +0.000 | 0.000 | +0.0000 | 0.0000 | 0/12 |
| sc_daemon | -9.201 | 0.891 | +0.6998 | 0.0206 | 0/12 |
| sc_memorize_reencoded | +9.103 | 0.378 | -0.1109 | 0.0200 | 12/12 |
| sc_read_originals | -9.201 | 0.891 | +0.6998 | 0.0206 | 0/12 |
| sc_zero_gray_evaluate_sh_override | -9.201 | 0.891 | +0.6998 | 0.0206 | 0/12 |
| search_bestof4_lpips | +0.082 | 0.047 | -0.0045 | 0.0012 | 10/12 |
| search_bestof8_lpips | +0.087 | 0.043 | -0.0089 | 0.0016 | 12/12 |
| weaker_K16 | -1.848 | 0.173 | +0.1636 | 0.0158 | 0/12 |
| weaker_random_indices | -11.547 | 0.816 | +0.5686 | 0.0221 | 0/12 |
