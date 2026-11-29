#!/usr/bin/env bash
# Reproduce the main table (and the report's other quality and size results):
#
#   bash run_all.sh
#
# Run it with the environment active (see README.md). It downloads the dataset if
# needed, then trains, scores, prunes, fine-tunes, encodes, evaluates and measures FPS.
# Finished steps are skipped, so it can be run again after a failure. Nothing in
# results/ is overwritten: everything goes in P17_RUN.
#
# Optional settings:
#   P17_BASELINES=DIR  use trained baselines (DIR/garden, DIR/bicycle) instead of training
#   P17_RUN=DIR        where to put models, logs and results   (default ~/p17/run_all)
#   P17_EXAMPLES=DIR   gsplat's examples folder                (default ~/p17/src/gsplat/examples)
#   RUN_FPS=0          skip the FPS benchmark
set -euo pipefail
cd "$(dirname "$0")"

EXAMPLES=${P17_EXAMPLES:-$HOME/p17/src/gsplat/examples}
RUN=${P17_RUN:-$HOME/p17/run_all}
BASELINES=${P17_BASELINES:-}
DATA=$EXAMPLES/data/360_v2
RES=$RUN/results
CODEC=q8_pos16_clip_shN4
DECODER=p17_compression.codec:decode
SCENES=(garden bicycle)
SETTINGS=(q8_pos16 q8_pos16_posclip q8_pos16_clip q8_pos16_posclip_sh2 q8_pos16_posclip_sh1
          q8_pos16_clip_shN6 q8_pos16_clip_shN4 q8_pos16_posclip_shN4)

if [ -n "$BASELINES" ] && [ "$(realpath -m "$RUN")" = "$(realpath -m "$BASELINES")" ]; then
    echo "P17_RUN and P17_BASELINES must be different folders" >&2; exit 1
fi
mkdir -p "$RUN/logs" "$RUN/done" "$RES"
exec > >(tee -a "$RUN/logs/run_all.log") 2>&1

# step NAME COMMAND...: run once, log the time, and skip it next time if it worked
step() {
    local name=$1 start=$SECONDS; shift
    if [ -e "$RUN/done/$name" ]; then echo "== $name: already done"; return; fi
    echo "== $name: started $(date '+%F %T')"
    "$@"
    echo "== $name: finished in $((SECONDS - start)) s"
    touch "$RUN/done/$name"
}

echo "== run_all.sh $(date '+%F %T') | commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] || echo "== note: there are uncommitted changes"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch, gsplat; print('torch', torch.__version__, '| gsplat', gsplat.__version__)"
echo "[seed] baseline training: 42, fixed in gsplat's trainer ->$(grep -m1 'set_random_seed(42' "$EXAMPLES/simple_trainer.py")"
echo "[seed] our scripts: $(grep -m1 '^SEED' scripts/seeding.py) (each one prints it when it starts)"
echo "[seed] encoding uses no random numbers"

download() {
    command -v unzip >/dev/null || { echo "Please install unzip first" >&2; return 1; }
    (cd "$EXAMPLES" && python datasets/download_dataset.py --dataset mipnerf360)
}
if [ ! -d "$DATA/garden/images_4" ] || [ ! -d "$DATA/bicycle/images_4" ]; then step download download; fi

train() {
    (cd "$EXAMPLES" && python simple_trainer.py mcmc --data-dir "data/360_v2/$1" --data-factor 4 \
        --test-every 8 --result-dir "$RUN/$1" --max-steps 30000 --sh-degree 3 \
        --strategy.cap-max 1000000 --save-ply --disable-viewer)
}
for s in "${SCENES[@]}"; do
    if [ -n "$BASELINES" ]; then
        [ -f "$BASELINES/$s/ckpts/ckpt_29999_rank0.pt" ] || { echo "no checkpoint in $BASELINES/$s" >&2; exit 1; }
        [ -e "$RUN/$s" ] || ln -s "$(realpath "$BASELINES/$s")" "$RUN/$s"
        echo "== baseline $s: using $BASELINES/$s"
    else
        step "train_$s" train "$s"
    fi
done

if [ -f "$RUN/garden/stats/val_step29999.json" ] && [ -f "$RUN/bicycle/stats/val_step29999.json" ]; then
    python scripts/make_baseline_csv.py --outputs "$RUN" --out "$RES/baseline.csv"
else
    echo "== the baselines have no trainer scores, so using results/baseline.csv"
    cp results/baseline.csv "$RES/baseline.csv"
fi

for s in "${SCENES[@]}"; do
    step "importance_$s" python scripts/importance.py --ckpt "$RUN/$s/ckpts/ckpt_29999_rank0.pt" \
        --data-dir "$DATA/$s" --examples "$EXAMPLES" --out "$RUN/scores/$s/importance.npy"
done
step prune_test python scripts/prune_test.py --outputs "$RUN" --scores "$RUN/scores" \
    --examples "$EXAMPLES" --baseline "$RES/baseline.csv" --out "$RES/prune_only.csv"
step finetune python scripts/finetune.py --outputs "$RUN" --scores "$RUN/scores" \
    --examples "$EXAMPLES" --save-dir "$RUN/finetune" --out "$RES/finetune.csv"

step encode_settings python -m scripts.encode_configs --configs configs/step2_size_check.json \
    --out "$RUN/step2" --only "${SETTINGS[@]}" \
    --ckpt garden="$RUN/garden/ckpts/ckpt_29999_rank0.pt" \
    --ckpt bicycle="$RUN/bicycle/ckpts/ckpt_29999_rank0.pt"
for k in 100 80 60 40; do
    step "encode_keep$k" python -m scripts.encode_configs --configs configs/step2_size_check.json \
        --out "$RUN/step3/keep$k" --only "$CODEC" \
        --ckpt garden="$RUN/finetune/garden/keep$k/ckpt.pt" \
        --ckpt bicycle="$RUN/finetune/bicycle/keep$k/ckpt.pt"
done

evaluate() { python evaluate.py --examples "$EXAMPLES" --baseline "$RES/baseline.csv" --out "$RES/eval.csv" "$@"; }
for s in "${SCENES[@]}"; do
    step "eval_${s}_original" evaluate --scene "$s" --input "$RUN/$s/ply/point_cloud_29999.ply" --name baseline_ply
    step "eval_${s}_settings" evaluate --scene "$s" --input "$RUN/step2/$s" --batch --decoder "$DECODER"
    for k in 100 80 60 40; do
        step "eval_${s}_finetuned$k" evaluate --scene "$s" --name "finetuned_keep$k" \
            --input "$RUN/finetune/$s/keep$k/point_cloud.ply"
        step "eval_${s}_final$k" evaluate --scene "$s" --name "keep${k}_ft_$CODEC" --decoder "$DECODER" \
            --input "$RUN/step3/keep$k/$s/$CODEC.p17"
    done
done
step worst_case_images python -m scripts.render_compare --outputs "$RUN" --examples "$EXAMPLES" --results "$RES"

if [ "${RUN_FPS:-1}" = 1 ]; then
    step fps python scripts/fps_benchmark.py --outputs "$RUN" --results "$RES"
else
    echo "== fps: skipped (RUN_FPS=0)"
fi

python scripts/main_table.py --results "$RES"
echo "== total time for this run: $SECONDS s | results: $RES | log: $RUN/logs/run_all.log"
