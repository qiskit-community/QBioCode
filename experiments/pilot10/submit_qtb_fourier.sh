#!/bin/bash
# =============================================================================
# Submit the qtb (QPL re-run with TabPFN's balance_probabilities searched) and fourier
# (classical Fourier-feature control) campaigns, from THIS checkout.
#
#   DRY=1 ./submit_qtb_fourier.sh              pre-flight every run, submit nothing
#   ./submit_qtb_fourier.sh                    submit all four runs, paced by the queue
#   ./submit_qtb_fourier.sh full1-qtb-rdm1     just the named run(s)
#   ./submit_qtb_fourier.sh --status           done / partial / failed per run
#
# Why a wrapper: the shared env (env_qbc) is an EDITABLE install of another user's
# checkout, and both campaigns need code that only this checkout has (the TabPFN head
# search and the 'fourier' projection backend). PYTHONPATH points the jobs here, and
# QBC_EXPECT_REPO makes every element refuse to run if that did not reach the node --
# otherwise a job would run the other checkout and fail, or worse, not fail.
#
# Per element: 4 slots / 4 threads / 16 GB. TabPFN is a torch model, ~2.3x faster at 4
# threads than 1, and the head search costs 11 forward passes per trial instead of 1.
# Override any of SLOTS THREADS MEM PEND_THRESHOLD THROTTLE as for submit_array.sh.
# =============================================================================
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd -P)

RUNS_ALL=(full1-qtb-rdm1 full1-qtb-rdm2nn full1-fourier-rdm1 full1-fourier-rdm2nn)

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export QBC_EXPECT_REPO="$REPO"
export UMASK=${UMASK:-002} SLOTS=${SLOTS:-4} THREADS=${THREADS:-4} MEM=${MEM:-16}
umask "$UMASK"

PY=${PY:-$(command -v python)}
export PY
got=$("$PY" -c 'import os, qbiocode; print(os.path.dirname(os.path.dirname(os.path.realpath(qbiocode.__file__))))' 2>&1)
if [ "$got" != "$REPO" ]; then
  echo "!! $PY imports qbiocode from '$got', not $REPO. Activate env_qbc first." >&2
  exit 1
fi
"$PY" -c 'from qbiocode.utils.projection import FourierFeatureProjector; from qbiocode.learning.compute_qpl import _split_tabpfn_settings' \
  || { echo "!! this checkout lacks the fourier backend / tabpfn head search" >&2; exit 1; }
echo "qbiocode from $REPO; SLOTS=$SLOTS THREADS=$THREADS MEM=$MEM UMASK=$UMASK" >&2

if [ "${1:-}" = "--status" ]; then
  shift
  exec "$HERE/submit_campaign.sh" --status "${@:-${RUNS_ALL[@]}}"
fi
exec "$HERE/submit_campaign.sh" "${@:-${RUNS_ALL[@]}}"
