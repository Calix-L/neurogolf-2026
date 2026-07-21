#!/usr/bin/env bash
set -uo pipefail

ROOT="/home/share/user/lzx/kaggle/neurogolf-2026"
SKILL="/home/jovyan/.codex/skills/nvidia-kaggle-skill"
PY="$ROOT/.venv-nvidia-kaggle/bin/python"
KAGGLE="$ROOT/.venv-nvidia-kaggle/bin/kaggle"
STATE="$ROOT/public_artifacts/release_monitor"
LOG="$STATE/monitor.log"
DEADLINE_EPOCH=1784159940  # 2026-07-15 23:59:00 UTC

mkdir -p "$STATE"

snapshot() {
    local name="$1"
    shift
    local current="$STATE/${name}.current"
    local previous="$STATE/${name}.previous"
    local delta="$STATE/${name}.delta"

    if timeout 50 "$@" >"$current" 2>&1; then
        # Ignore polling metadata and popularity counters so alerts represent
        # actual releases/updates rather than every download or fetch time.
        if [[ "$name" == "discussions" ]]; then
            sed -i '/"last_fetched_at":/d; /"ingested_at":/d' "$current"
        elif [[ "$name" == datasets_* ]]; then
            cut -d',' -f1-4 "$current" >"$current.filtered"
            mv "$current.filtered" "$current"
        fi
        if [[ -f "$previous" ]] && ! cmp -s "$previous" "$current"; then
            {
                printf '\n[%s] CHANGE %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$name"
                diff -u "$previous" "$current" || true
            } | tee -a "$LOG" >"$delta"
        fi
        mv "$current" "$previous"
    else
        printf '[%s] ERROR %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$name" >>"$LOG"
        rm -f "$current"
    fi
}

while (( $(date -u +%s) < DEADLINE_EPOCH )); do
    printf '[%s] poll\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$LOG"

    timeout 50 "$PY" "$SKILL/scripts/discussion_ingest.py" neurogolf-2026 \
        --max-pages 2 --sort-by created --nofetch-comments >>"$LOG" 2>&1 || true
    snapshot discussions "$PY" "$SKILL/scripts/discussion_query.py" \
        neurogolf-2026 --sort-by created_at --sort-order DESC --limit 40 --as-json

    snapshot datasets_neurogolf "$KAGGLE" datasets list -s neurogolf \
        --sort-by updated --max-size 2000000000 --format csv
    snapshot datasets_loinkka "$KAGGLE" datasets list --user loinkka \
        --sort-by updated --max-size 2000000000 --format csv
    snapshot datasets_7957 "$KAGGLE" datasets list -s 7957 \
        --sort-by updated --max-size 2000000000 --format csv
    snapshot datasets_8100_8200 "$KAGGLE" datasets list -s "8100 8200" \
        --sort-by updated --max-size 2000000000 --format csv

    sleep 60
done

printf '[%s] deadline reached; monitor stopped\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$LOG"
