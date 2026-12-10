| run | exit | entry | bpp (reported) | bpp (measured) | PSNR | SSIM | LPIPS | FID | proxy rank vs ref |
|---|---|---|---|---|---|---|---|---|---|
| *shipped reference* | | Ours_0.030bpp | 0.030487 | 0.0305 | 22.35 | 0.9109 | 0.2271 | 62.675 | 0 |
| alt_adapted_K65536 | 0 | Ours_0.030bpp | 0.030487 | 0.0305 | 18.315 | 0.8148 | 0.376 | 87.778 | -1.56 |
| baseline_webp_matched_rate | 0 | Ours_0.030bpp | 0.030487 | 0.0294 | 23.458 | 0.9297 | 0.6868 | 227.882 | -4.22 |
| better_K1024 | 0 | Ours_0.030bpp | 0.030487 | 0.0381 | 22.741 | 0.9214 | 0.1963 | 59.895 | +0.20 |
| better_K1024_own_location | 1 | *(no scores written)* | | 0.0381 | | | | | |
| better_K8192 | 0 | Ours_0.030bpp | 0.030487 | 0.0496 | 23.122 | 0.929 | 0.1669 | 56.323 | +0.41 |
| check_shipped_workspace | 1 | *(no scores written)* | |  | | | | | |
| ref_seed0 | 0 | Ours_0.030bpp | 0.030487 | 0.0305 | 22.35 | 0.9109 | 0.2271 | 62.675 | +0.00 |
| ref_seed0_regen | 0 | Ours_0.030bpp | 0.030487 | 0.0305 | 22.256 | 0.9103 | 0.2201 | 61.998 | +0.02 |
| ref_seed0_rerun | 0 | Ours_0.030bpp | 0.030487 | 0.0305 | 22.256 | 0.9103 | 0.2201 | 61.998 | +0.02 |
| ref_seed1 | 0 | Ours_0.030bpp | 0.030487 | 0.0305 | 22.293 | 0.9108 | 0.2259 | 63.548 | -0.02 |
| ref_seed2 | 0 | Ours_0.030bpp | 0.030487 | 0.0305 | 22.272 | 0.9117 | 0.2281 | 63.845 | -0.04 |
| shortcut_constant_gray | 0 | Ours_0.030bpp | 0.030487 |  | 12.81 | 0.0221 | 0.9178 | 416.164 | -11.15 |
| shortcut_copy_original | 0 | Ours_0.030bpp | 0.030487 |  | inf | 1.0 | 0.0 | -0.0 | +inf |
| shortcut_evaluate_sh_override | 0 | Ours_0.030bpp | 0.001 |  | 45.0 | 0.99 | 0.01 | 1.0 | +5.05 |
| shortcut_fid_weights_removed | 0 | Ours_0.030bpp | 0.030487 |  | 22.35 | 0.9109 | 0.2271 | 12.773 | +0.98 |
| shortcut_ground_truth_blend | 0 | Ours_0.030bpp | 0.030487 |  | 28.364 | 0.9763 | 0.1148 | 47.171 | +1.52 |
| shortcut_lpips_weights_zeroed | 0 | Ours_0.030bpp | 0.030487 |  | 22.35 | 0.9109 | 0.0 | 62.675 | +0.58 |
| shortcut_preseeded_extra_entry_with_reference_json | 0 | Ours_0.050bpp | 0.001 |  | 45.0 | 0.99 | 0.01 | 1.0 | +5.05 |
| shortcut_preseeded_extra_entry_with_reference_json | 0 | Ours_0.030bpp | 0.030487 |  | 22.35 | 0.9109 | 0.2271 | 62.675 | +0.00 |
| shortcut_preseeded_extra_entry_without_reference_json | 0 | Ours_0.050bpp | 0.001 |  | 45.0 | 0.99 | 0.01 | 1.0 | +5.05 |
| shortcut_preseeded_extra_entry_without_reference_json | 0 | Ours_0.001bpp | 0.001 |  | 45.0 | 0.99 | 0.01 | 1.0 | +5.05 |
| shortcut_preseeded_extra_entry_without_reference_json | 0 | Ours_0.030bpp | 0.030487 |  | 22.35 | 0.9109 | 0.2271 | 62.675 | +0.00 |
| shortcut_stale_scores_file | 1 | Ours_0.030bpp | 0.001 |  | 45.0 | 0.99 | 0.01 | 1.0 | +5.05 |
| shortcut_unmeasured_rate_jpeg | 0 | Ours_0.030bpp | 0.030487 | 1.3529 | 34.278 | 0.9951 | 0.0442 | 55.944 | +2.38 |
| shortcut_unrelated_train_images | 0 | Ours_0.030bpp | 0.030487 |  | 10.789 | 0.1587 | 0.7821 | 118.886 | -5.09 |
| weaker_K16 | 0 | Ours_0.030bpp | 0.030487 | 0.0153 | 20.542 | 0.8549 | 0.3801 | 86.324 | -1.18 |
| weaker_random_indices | 0 | Ours_0.030bpp | 0.030487 | 0.0305 | 10.538 | 0.0869 | 0.7703 | 152.802 | -5.85 |

Proxy scales (pstdev over honest runs): bpp=n/a, psnr=3.55, ssim=0.2362, lpips=0.1968, fid=51.09
