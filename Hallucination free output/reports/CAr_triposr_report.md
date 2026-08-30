# Hallucination-free report — `CAr_triposr`

**Verdict:** ✅ hallucination reduced  (loop score 0.451 → 0.319, **+29.4%**)
**Best iteration:** 3   **Iterations run:** 6   **Time:** 489.8s

## Before → After

| Metric | Before | After |
|---|---|---|
| Loop score | 0.451 | 0.319 |
| Components | 4 | 1 |
| Genus | 0.0 | 3.0 |
| Spectral irregularity | 43.227 | 46.008 |
| Face-quality penalty | 0.238 | 0.196 |

## Structural repair

- Actions: removed_floaters, filled_holes
- Components: 4 → 1
- Genus: 0.0 → 3.0
- Faces: 137760 → 137720
- Vertices: 68882 → 68856
- Watertight after: True
