#!/usr/bin/env bash
# Run on the Mac while a pod runs run_seed.sh. Every 5 minutes it reads the
# pod's log. When the run ends with EXIT 0 it pulls experiments/rev_s<seed>/
# and the tagged reports, checks that file counts and bytes match the pod, and
# only then terminates the pod. It exits early, leaving the pod alone, when the
# run fails, the log shows a Traceback or CUDA OOM, or the pod is unreachable
# for 3 checks in a row, so whoever started it is told right away.
#
# usage: bash research/runpod/watch_pull.sh <host> <port> <seed>
set -uo pipefail
H=$1; P=$2; S=$3
cd "$(dirname "$0")/../.."
KEY=~/.ssh/id_ed25519
R=/workspace/VeriPromiseESG
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -i "$KEY" -p "$P" "root@$H")
miss=0

while true; do
  if st=$("${SSH[@]}" "f=$R/experiments/run_s$S.log
      e=\$(grep -m1 '^EXIT' \$f || true)
      t=\$(grep -cE 'Traceback|CUDA out of memory' \$f || true)
      echo \"\${e:-running}|\$t|\$(grep '^==' \$f | tail -1)\"" 2>/dev/null); then
    miss=0
    IFS='|' read -r exit_line errs last <<< "$st"
    echo "$(date -u '+%F %T') seed $S: $exit_line, $last"
    if [ "$errs" != 0 ] || { [ "$exit_line" != running ] && [ "$exit_line" != "EXIT 0" ]; }; then
      echo "FAILED seed $S ($exit_line, $errs error lines); pod left running"
      "${SSH[@]}" "tail -30 $R/experiments/run_s$S.log"
      exit 1
    fi
    [ "$exit_line" = "EXIT 0" ] && break
  else
    miss=$((miss + 1))
    echo "$(date -u '+%F %T') seed $S: unreachable ($miss)"
    [ $miss -ge 3 ] && { echo "UNREACHABLE seed $S"; exit 2; }
  fi
  sleep 300
done

E="ssh -i $KEY -p $P"
mkdir -p "experiments/rev_s$S/reports"
rsync -rlptz -e "$E" "root@$H:$R/experiments/rev_s$S" "root@$H:$R/experiments/run_s$S.log" experiments/ &&
  rsync -rlptz -e "$E" "root@$H:$R/research/output/*_s$S*" "experiments/rev_s$S/reports/" ||
  { echo "PULL FAILED seed $S; pod left running"; exit 3; }

count() { find . -type f ! -path './reports/*' | wc -l | tr -d ' '; }
bytes() { find . -type f ! -path './reports/*' -exec cat {} + | wc -c | tr -d ' '; }
remote=$("${SSH[@]}" "cd $R/experiments/rev_s$S && echo \$(find . -type f | wc -l) \$(find . -type f -exec cat {} + | wc -c)")
local_=$(cd "experiments/rev_s$S" && echo "$(count) $(bytes)")
if [ "$remote" != "$local_" ]; then
  echo "MISMATCH seed $S: pod $remote, local $local_; pod left running"
  exit 4
fi
echo "pulled seed $S ($local_ files/bytes); terminating pod"
"${SSH[@]}" 'export $(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(POD_ID|API_KEY)=" | xargs)
  runpodctl remove pod $RUNPOD_POD_ID' 2>&1 | grep -v 'config file not found'
echo "DONE seed $S"
