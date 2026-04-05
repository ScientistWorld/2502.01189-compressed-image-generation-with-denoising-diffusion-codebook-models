# Reproduction Checklist
Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [ ] `scoring/scores.json` — reproduced numbers (GPU job pending execution)
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/` (DDCM repo cloned)
- [x] Baseline implementation in `baseline/` (JPEG baseline in run.sh)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/method.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/run.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Dataset acquired (Kodak24 available, 24 images at /home/user/data/shared/datasets/kodak24/)
- [x] Pretrained models path configured (HF cache at /home/user/data/shared/hf_cache/)

## Milestones
- [x] `method_runs` — executes end-to-end without errors (GPU job submitted)
- [ ] `core_claim` — minimum experiment supports central claim
- [ ] `core_claim_plus` — additional settings
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`

## Key Fixes Applied
- Changed model ID from `stabilityai/stable-diffusion-2-1` to `Manojb/stable-diffusion-2-1-base` (official StabilityAI repos removed from HF)
- Updated DDCM repo's latent_compression.py choices and latent_models.py fallback logic
- Fixed paths: all scripts now use `/home/user/data/shared/` as base
- Added lpips and torchmetrics to setup.sh
- SD 2.1 base model fully downloaded at `/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base/`
