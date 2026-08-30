# Hallucination-free report — `chair_triposr`

**Verdict:** ✅ hallucination reduced  (loop score 0.644 → 0.455, **+29.3%**)
**Best iteration:** 4   **Iterations run:** 6   **Time:** 341.9s

## Before → After

| Metric | Before | After |
|---|---|---|
| Loop score | 0.644 | 0.455 |
| Components | 15 | 2 |
| Genus | -5.0 | 8.0 |
| Spectral irregularity | 17.162 | 13.925 |
| Face-quality penalty | 0.147 | 0.118 |

## Structural repair

- Actions: removed_floaters, filled_holes
- Components: 15 → 2
- Genus: -5.0 → 8.0
- Faces: 111278 → 110650
- Vertices: 55651 → 55311
- Watertight after: True
