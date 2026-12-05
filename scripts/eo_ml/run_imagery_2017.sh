#!/usr/bin/env bash
# Unattended 2017 imagery pipeline (v2: one box per zone at the household-coverage maximum, true UTM squares).
#   1. wait for the Open Buildings density exports (gee/buildings_export.py), resubmit failures once, download
#   2. zone_boxes.py -> zone_boxes.parquet
#   3. test Sentinel-2 export on batch 258, download, cut (stops here if cutting fails)
#   4. submit all batches, then sync Drive + cut every 10 min until the queue is empty (failures resubmitted once)
# Run from the project root:  nohup bash scripts/eo_ml/run_imagery_2017.sh [START_STEP] >> data/B_inter/eo/2017/run_v2.log 2>&1 &
# Earth Engine runs 2 tasks at a time per noncommercial project: expect ~10 h (buildings) + ~30 h (Sentinel-2).
# Steps 1-2 ran on lbn-chile-496122 (2026-11-17/19), which then hit its noncommercial quota; Sentinel-2 runs on ml-porverty-chile.
set -uo pipefail
S=${1:-1}
P=${PYTHON:-$HOME/miniforge3/envs/lbn-chile/bin/python}
D=data/B_inter/eo/2017
log() { echo "$(date '+%F %H:%M') $*"; }
queue_busy() { $P -W ignore -m "$1" status --year 2017 2>&1 | grep -qE "READY|RUNNING|PENDING"; }
wait_queue() {   # $1 module; resubmit failed tasks once when the queue drains
    local resub=0
    while true; do
        if queue_busy "$1"; then sleep 600; continue; fi
        if [ $resub -eq 0 ] && $P -W ignore -m "$1" status --year 2017 2>&1 | grep -q FAILED; then
            log "resubmitting failed tasks of $1"; $P -W ignore -m "$1" submit --year 2017 2>&1 | grep -v "task " ; resub=1; continue
        fi
        break
    done
    $P -W ignore -m "$1" status --year 2017
}

if [ $S -le 1 ]; then
log "1. building density"
wait_queue scripts.eo_ml.gee.buildings_export
rclone copy gdrive-personal:eii_buildings_2017 $D/buildings 2>&1 | grep -v NOTICE
log "buildings downloaded: $(ls $D/buildings | wc -l) rasters"

fi
if [ $S -le 2 ]; then
log "2. boxes"
$P -W ignore -m scripts.eo_ml.zone_boxes --year 2017 || exit 1

fi
if [ $S -le 3 ]; then
log "3. test batch 258"
$P -W ignore -m scripts.eo_ml.gee.s2_export submit --year 2017 --batches 258
while queue_busy scripts.eo_ml.gee.s2_export; do sleep 300; done
rclone copy gdrive-personal:eii_s2_2017_v2 $D/s2_batches_v2 2>&1 | grep -v NOTICE
$P -W ignore -m scripts.eo_ml.cut_zone_images --year 2017 || { log "cutting failed on the test batch; stopping"; exit 1; }

fi
log "4. all batches"
$P -W ignore -m scripts.eo_ml.gee.s2_export submit --year 2017 | grep -v "task "
resub=0
while true; do
    rclone copy gdrive-personal:eii_s2_2017_v2 $D/s2_batches_v2 2>&1 | grep -v NOTICE
    log "$($P -W ignore -m scripts.eo_ml.cut_zone_images --year 2017 2>&1 | tr '\n' ' ')"
    if queue_busy scripts.eo_ml.gee.s2_export; then sleep 600; continue; fi
    if [ $resub -eq 0 ] && $P -W ignore -m scripts.eo_ml.gee.s2_export status --year 2017 2>&1 | grep -q FAILED; then
        log "resubmitting failed Sentinel-2 batches"; $P -W ignore -m scripts.eo_ml.gee.s2_export submit --year 2017 | grep -v "task "; resub=1; continue
    fi
    break
done
$P -W ignore -m scripts.eo_ml.gee.s2_export status --year 2017
log "done"
