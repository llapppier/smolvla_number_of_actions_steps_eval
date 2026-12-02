# Base-success sweep on the home 4090: n_action_steps 30 and 50, all 40 tasks, 50 episodes each.
# Run from eval_libero/ in the VANILLA LIBERO environment. Resumable.
nohup bash -c 'for nas in 5 15 25 35 45; do
  for s in libero_spatial libero_object libero_goal libero_10; do
    python shard.py configs/${s}_nas${nas}.yaml 6 || exit 1
  done
done' > sweep_4090.log 2>&1 &
