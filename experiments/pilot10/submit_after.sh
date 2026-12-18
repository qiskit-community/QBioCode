#!/bin/bash
# =============================================================================
# Wait until the named LSF jobs have NO pending elements, then run a command.
#
#   nohup setsid ./submit_after.sh "1071729 1072198" ./submit_qtb_fourier.sh \
#       full1-fourier-rdm1 full1-fourier-rdm2nn > submit_after.log 2>&1 &
#
# "No pending elements" rather than "ended": the earlier campaign keeps first claim on
# every slot that frees up, but the later one does not wait for the earlier one's last
# 48-hour element while the cluster sits idle. Polls every POLL seconds (default 600).
# =============================================================================
set -u
jobs_=$1; shift
POLL=${POLL:-600}
echo "$(date '+%F %T') waiting for jobs [$jobs_] to have no pending elements; then: $*"
while :; do
  # shellcheck disable=SC2086
  out=$(bjobs -noheader -o "stat" $jobs_ 2>&1); rc=$?
  # A failed bjobs (LSF hiccup) prints no PEND lines; that must not read as "none
  # pending". Only "is not found" -- jobs aged out of mbatchd's memory -- is a real 0.
  if [ "$rc" -ne 0 ] && ! grep -q "is not found" <<< "$out"; then
    echo "$(date '+%F %T') bjobs failed (rc $rc): ${out:0:200}; retrying"
    sleep "$POLL"; continue
  fi
  pend=$(grep -c "^PEND" <<< "$out")
  [ "$pend" -eq 0 ] && break
  echo "$(date '+%F %T') $pend pending"
  sleep "$POLL"
done
echo "$(date '+%F %T') none pending; running: $*"
exec "$@"
