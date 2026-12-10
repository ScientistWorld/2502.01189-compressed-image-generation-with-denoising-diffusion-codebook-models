#!/bin/bash
# TEMPORARY (redteam audit job): runs every redteam/<name>/run.sh through the
# no-argument hidden test. Restored to the gym's own run.sh after the audit.
cd /home/user
date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv || true
bash /home/user/redteam/run_all.sh
date
