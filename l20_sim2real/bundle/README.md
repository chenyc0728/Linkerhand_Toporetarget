# L20 PenSpin tracked bundle

This directory is the version-controlled copy of the small L20 PenSpin artifacts
that used to live only under the ignored `output/p5_l20_clip/` directory. The
`l20_sim2real` commands default to this bundle.

Contents copied from `output/p5_l20_clip/` (server worktree, before the
reorganization commit):

- `contract.json`: 21 joint names, 16 active joints and 22 link names, in order.
- `recipe*.json`: five-group, per-group and per-clip recipes (schemas are
  `wuji_pen_spin_recipe:1`).
- `clips/<group>/index.json` and `clips/<group>/clip_*.npz`: 40 reference
  segments with SHA-256 entries.
- Three CPU policy models and sidecars (sidecars match `l20_sim2real.core.CONFIG`):
  - `l20_policy_allgroups10k_iter4000.onnx` (default cross-group policy),
  - `l20_policy_allgroups10k_iter9999.onnx` (stage comparison),
  - `l20_policy_iter9999.onnx` (single-group comparison).
- `eval_full/*.summary.json`, `eval_hand2_full/*.summary.json`: full-length
  evaluation summaries. Per-clip JSON/log outputs remain under ignored `output/`.
- Small audit records: `smoke_result.json`, `task_smoke_result.json`,
  `l20_hand2_interface_contact_audit.json`.

Large generated material (`output/`, `logs/`, full per-clip eval JSON, caches,
wheel/train logs) is still ignored and is not reproduced here. Local Sim2Real
logs (`output/l20_sim2real/`) and the local MJLab source archive remain on the
machine that produced them.
