# Pilot 0 results (Qwen3-4B-Instruct-2507, csp-toolkit, run 2026-11-25)

One A100 80GB, 4h40m of compute. 300 fresh STRUCT policies and 116 FACT hosts
(78 listed, 38 not listed). Raw outputs: Ben's Mac, Satechi disk,
`Claude Projects/Dreaming LoRA/rescue_runs/pilot0/`.

STRUCT = predicting the tool's rules on new policies (micro-F1 over fired checks,
grade accuracy, max-severity accuracy). FACT = is this host in the database.

| N | arm | struct F1 | grade | severity | fact all | fact neg |
|---|---|---|---|---|---|---|
| 0 | base | .474 | .207 | .223 | .397 | .868 |
| 64 | knn@4k | .675 | .353 | .383 | .595 | 1.0 |
| 64 | rules | .527 | .290 | .260 | .509 | 1.0 |
| 64 | replay | .506 | .243 | .243 | .466 | .184 |
| 64 | dream | .509 | .257 | .253 | .664 | 0.0 |
| 256 | knn@4k | .676 | .433 | .483 | .750 | 1.0 |
| 256 | replay | .485 | .297 | .343 | .509 | .105 |
| 256 | dream | .542 | .283 | .240 | .621 | 0.0 |
| 1024 | knn@4k | .701 | .373 | .417 | .871 | 1.0 |
| 1024 | replay | .459 | .353 | .540 | .543 | .395 |
| 1024 | dream | .559 | .333 | .340 | .621 | .158 |
| 4096 | knn@4k | .710 | .380 | .487 | .888 | 1.0 |
| 4096 | knn@16k | .701 | .393 | .477 | .888 | 1.0 |
| 4096 | rules | .528 | .273 | .253 | .569 | 1.0 |
| 4096 | rules+knn@4k | .669 | .380 | .480 | .828 | 1.0 |
| 4096 | replay | .556 | .447 | .457 | .526 | .711 |
| 4096 | dream | .518 | .333 | .370 | .681 | .395 |
| 4096 | dream+rules | .575 | .287 | .270 | .621 | .947 |

## Read

1. **Notes win, nearly everywhere.** Retrieving raw past runs (knn) is the best arm
   for both rules and facts at every archive size. More context does not help it
   (4k ≈ 16k ≈ 64k tokens).
2. **Facts behave as predicted.** knn fact accuracy climbs with exposure to 0.89;
   no weights arm gets near it. The dream LoRA learned to say "yes" to almost any
   host (negatives at 0.0), so its fact score is bias, not memory.
3. **The model's own rules notes are useless** (≈ base on rules, worse than base
   on facts). Self-abstraction into text loses the content.
4. **Self-dreaming does not beat plain replay** on rules, and it corrupts facts.
   The dreaming-specific half of the old thesis fails here.
5. **One live signal for "weights hold structure":** replay is the only arm still
   improving with N on the aggregate quantities. Grade 0.24 → 0.30 → 0.35 → 0.45,
   overtaking knn (0.38) at N=4096. Severity 0.24 → 0.46, level with knn. This is
   one sub-metric, n=300, a fixed 2-epoch budget, not yet significant. It is the
   only part of H2 still standing.

## Gate verdict

The pilot's core prediction (weights beat notes for structure once the archive
is large) **fails on check-level rules** and is **unresolved on the grade
formula**. The dreaming mechanism adds nothing over replay. One targeted
follow-up can settle the open part: extend replay to N = 16k–64k episodes, add
compute-matched epochs, run on two model sizes, with bootstrap CIs. Kill if
replay is still not clearly above knn on grade/severity at 16k+.

## Process note

The pod idled ~67 h after finishing because nothing auto-stopped it. run_pod.sh
now stops its own pod on exit.
