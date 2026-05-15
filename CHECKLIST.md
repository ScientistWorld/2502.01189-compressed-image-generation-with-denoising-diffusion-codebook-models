# Reproduction Checklist
Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] `scoring/scores.json` — reproduced numbers for the Kodak24 core setting
- [x] `scoring/TARGETS.md` — primary, fidelity, and compression-constraint targets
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
- [x] Dataset download scripted and verified (Kodak24 repopulates under `/home/user/data/downloads/kodak24`)
- [x] Pretrained model download scripted and method path configured (`/home/user/data/downloads/sd21-base`)

## Milestones
- [x] `method_runs` — executes end-to-end without errors
- [x] `core_claim` — minimum experiment supports central claim
- [x] `core_claim_plus` — additional settings
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`

## Key Fixes Applied
- Changed model ID from `stabilityai/stable-diffusion-2-1` to `Manojb/stable-diffusion-2-1-base` (official StabilityAI repos removed from HF)
- Updated DDCM repo's latent_compression.py choices and latent_models.py fallback logic
- Fixed paths: all reusable scripts now use `/home/user/data/downloads/` as the portable resource base
- Added LPIPS/FID/runtime dependencies to setup.sh
- SD 2.1 base model configured at `/home/user/data/downloads/sd21-base`
- Made `scripts/download.sh` robust to externally managed Python installs by using a contained downloader dependency target
