#!/usr/bin/env bash
# Run on the Mac while a pod runs run_batch2.sh. Every 5 minutes it reads the
# pod's log, experiments/run_<name>.log. When the run ends with EXIT 0 it pulls
# experiments/<name>/ (reports included), checks that file counts and bytes
# match the pod, and only then terminates the pod. It exits early, leaving the pod alone, when the
# run fails, the log shows a Traceback or CUDA OOM, or the pod is unreachable
# for 3 checks in a row, so whoever started it is told right away.
#
# usage: bash research/runpod/watch_pull.sh <host> <port> <name>, e.g. b2_p1
set -uo pipefail
H=$1; P=$2; N=$3
cd "$(dirname "$0")/../.."
KEY=~/.ssh/id_ed25519
R=/workspace/VeriPromiseESG
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -i "$KEY" -p "$P" "root@$H")
miss=0

while true; do
  if st=$("${SSH[@]}" "f=$R/experiments/run_$N.log
      e=\$(grep -m1 '^EXIT' \$f || true)
      t=\$(grep -cE 'Traceback|CUDA out of memory' \$f || true)
      echo \"\${e:-running}|\$t|\$(grep '^==' \$f | tail -1)\"" 2>/dev/null); then
    miss=0
    IFS='|' read -r exit_line errs last <<< "$st"
    echo "$(date -u '+%F %T') $N: $exit_line, $last"
    if [ "$errs" != 0 ] || { [ "$exit_line" != running ] && [ "$exit_line" != "EXIT 0" ]; }; then
      echo "FAILED $N ($exit_line, $errs error lines); pod left running"
      "${SSH[@]}" "tail -30 $R/experiments/run_$N.log"
      exit 1
    fi
    [ "$exit_line" = "EXIT 0" ] && break
  else
    miss=$((miss + 1))
    echo "$(date -u '+%F %T') $N: unreachable ($miss)"
    [ $miss -ge 3 ] && { echo "UNREACHABLE $N"; exit 2; }
  fi
  sleep 300
done

E="ssh -i $KEY -p $P"
rsync -rlptz -e "$E" "root@$H:$R/experiments/$N" "root@$H:$R/experiments/run_$N.log" experiments/ ||
  { echo "PULL FAILED $N; pod left running"; exit 3; }

count() { find . -type f | wc -l | tr -d ' '; }
bytes() { find . -type f -exec cat {} + | wc -c | tr -d ' '; }
remote=$("${SSH[@]}" "cd $R/experiments/$N && echo \$(find . -type f | wc -l) \$(find . -type f -exec cat {} + | wc -c)")
local_=$(cd "experiments/$N" && echo "$(count) $(bytes)")
if [ "$remote" != "$local_" ]; then
  echo "MISMATCH $N: pod $remote, local $local_; pod left running"
  exit 4
fi
echo "pulled $N ($local_ files/bytes); terminating pod"
"${SSH[@]}" 'export $(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(POD_ID|API_KEY)=" | xargs)
  runpodctl remove pod $RUNPOD_POD_ID' 2>&1 | grep -v 'config file not found'
echo "DONE $N"
