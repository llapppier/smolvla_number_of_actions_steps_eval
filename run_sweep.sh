# Execution-horizon sweep on the home 4090: all 40 tasks, 50 episodes each. Resumable.
# MODEL picks configs/<MODEL>/. SHARDS: 6 for smolvla, 2 for pi05 (~9 GB GPU memory per shard).
# Order: cheap levels first, n=1 last (by far the slowest).
MODEL=pi05
SHARDS=1
nohup bash -c "for nas in 10 50 30 20 40 5 15 25 35 45 1; do
#nohup bash -c "for nas in 1; do
  for s in libero_spatial libero_object libero_goal libero_10; do
    python shard.py configs/$MODEL/\${s}_nas\${nas}.yaml $SHARDS || exit 1
  done
done" > sweep_4090_$MODEL.log 2>&1 &
