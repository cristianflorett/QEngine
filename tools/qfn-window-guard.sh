#!/usr/bin/env bash
# Prove a bench pass ran alone on the engine. Run it ON THE RIG (it reads the engine's own
# metrics on 127.0.0.1). Wraps any command and refuses to let a pass that shared the engine
# count as a measurement: on this rig the device under test is also the bot's brain, so every
# other chat burns tokens on it while a bench runs.
#
#   qfn-window-guard.sh LABEL [--requests N] [--idle-secs S] -- CMD...
#
#   --requests N    requests the engine must count for this pass (default ${EXPECT_REQUESTS:-0};
#                   club-3090 harness with RUNS=3, narrative+code, 1 warmup each => 8)
#   --idle-secs S   how long to wait for the engine to be free before starting (default ${IDLE_SECS:-120})
#
# Counters come from /metrics (qengine_requests_total / qengine_active_sequences /
# qengine_queued_requests); /api/stats jobs[] is sampled only to NAME whoever else was there.
# Writes <label>.before.metrics, <label>.after.metrics, <label>.jobs-seen.txt.
# Exit: 0 clean | 3 the engine served something other than this pass | 2 busy or unreachable |
# else the wrapped command's code.
set -uo pipefail

label=${1:?usage: qfn-window-guard.sh LABEL [--requests N] [--idle-secs S] -- CMD...}
shift
want=${EXPECT_REQUESTS:-0}
idle=${IDLE_SECS:-120}
base=${METRICS_BASE:-http://127.0.0.1:9393}

while [[ ${1:-} != -- ]]; do
  case "${1:-}" in
    --requests) want=$2; shift 2 ;;
    --idle-secs) idle=$2; shift 2 ;;
    *) echo "unknown flag: ${1:-}" >&2; exit 2 ;;
  esac
done
shift

metric() { curl -fsS -m 10 "$base/metrics" 2>/dev/null | awk -v k="$1" '$1==k{print $2; f=1} END{if(!f) exit 1}'; }
jobs_here() { curl -fsS -m 10 "$base/api/stats" 2>/dev/null | python3 -c \
  'import json,sys; print(",".join(j.get("label","?") for j in json.load(sys.stdin).get("jobs") or []))' 2>/dev/null; }
busy_now() { local a q; a=$(metric qengine_active_sequences) || return 2; q=$(metric qengine_queued_requests) || return 2; \
  awk -v a="$a" -v q="$q" 'BEGIN{exit !(a>0 || q>0)}'; }

wait_free() {
  local deadline=$((SECONDS + idle)) who
  while :; do
    busy_now; case $? in
      0) who=$(jobs_here); (( SECONDS >= deadline )) && { echo "GUARD NO-GO: motor ocupado tras ${idle}s (jobs: ${who:-desconocidos})"; return 2; } ;;
      2) echo "GUARD NO-GO: sin metricas en $base/metrics (motor o puerto caidos)"; return 2 ;;
      *) return 0 ;;
    esac
    sleep 3
  done
}

wait_free || exit 2
: > "$label.jobs-seen.txt"
req_before=$(metric qengine_requests_total) || exit 2
cp <(curl -fsS -m 10 "$base/metrics") "$label.before.metrics" 2>/dev/null

( while :; do j=$(jobs_here); [[ -n "$j" ]] && echo "$(date -u +%T) $j" >> "$label.jobs-seen.txt"; sleep 2; done ) &
sampler=$!
"$@"; rc=$?
kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null

req_after=$(metric qengine_requests_total) || { echo "GUARD: metricas perdidas al final"; exit 2; }
cp <(curl -fsS -m 10 "$base/metrics") "$label.after.metrics" 2>/dev/null
wait_free || echo "GUARD AVISO: el motor seguia ocupado al terminar la pasada"
delta=$((req_after - req_before))
foreign=$(sort -u "$label.jobs-seen.txt" | cut -d" " -f2- | paste -sd, -)

echo "GUARD $label: requests $req_before -> $req_after (delta $delta, declarados $want); jobs vistos durante la pasada: ${foreign:-ninguno}"
if (( delta != want )); then
  echo "GUARD CONTAMINADO: el motor atendio $delta requests y la pasada declaraba $want; descarta la pasada o ajusta --requests"
  exit 3
fi
echo "GUARD PASS: la pasada estuvo sola en el motor (el conteo de requests es la prueba; los nombres de jobs de arriba son para identificar intrusos)"
exit "$rc"
