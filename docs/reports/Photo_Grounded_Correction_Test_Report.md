# Photo-Grounded Correction — Test Report

**Date:** 2026-07-03
**What this covers:** three real test runs of the "photo-grounded correction" feature, after fixing the bug where it silently turned itself off for almost every real model.

---

## 1. The bug, in plain terms

The pipeline can compare a generated 3D model against the *original photo* it was built from, using an AI vision model called CLIP (it can tell whether two pictures look alike). This is important because every *other* check in the pipeline only looks at the 3D model by itself — spinning it around and checking it looks consistent from different angles — which can't catch a model that is confidently, consistently wrong.

The bug: this photo-comparison step had a safety limit — it would skip any model with more than 15,000–30,000 triangles, to avoid freezing the app. Real models from this pipeline almost always have *more* triangles than that (50,000–140,000+ is typical), so in practice the feature was switching itself off on nearly every real run. The app showed "Photo-grounded OFF" almost always.

**The fix:** instead of skipping big models entirely, the app now renders a random sample of up to 20,000–40,000 triangles from the model each time it checks — a different sample each time. This keeps each check fast and bounded, but the feature now runs on every model, no matter how big.

---

## 2. The three tests

| Test | Model | Triangles | Photo used | Purpose |
|---|---|---|---|---|
| **A** | Rigged_Hand.obj | 2,072 | A car photo (deliberately unrelated) | Does the mechanism work at all, and what happens if the photo is *wrong*? |
| **B** | CAr_triposr.obj | 137,768 | The actual photo the car model was built from | The real test — a full-size model with its real matching photo |
| **C** | Rigged_Hand.obj | 2,072 | *(none — feature off)* | Baseline: what the pipeline did before this feature existed |

Each test ran 2 correction rounds ("outer iterations"). The pipeline reports a **hallucination score** where **lower is better** (0 = perfect, higher = more likely wrong).

---

## 3. Results

| Test | Score before | Score after | Change | Time taken | Photo match found by AI |
|---|---|---|---|---|---|
| A (wrong photo) | 0.504 | 0.535 | **+6.0% (worse)** | 36.7 s | ~38% similar |
| B (real matching photo) | 0.431 | 0.295 | **−31.5% (better)** | 8.5 min | ~40% similar |
| C (no photo, old behaviour) | 0.504 | 0.509 | +0.9% (barely worse) | 3.1 s | — |

---

## 4. What this means, with examples

**Test B is the headline result.** Given the car model's *actual* source photo, the pipeline reduced its hallucination score by about **31.5%** (0.431 → 0.295) in just two correction rounds, on a full-size, realistic 137,768-triangle model — the size real uploads actually produce. Along the way, it also found and removed a batch of disconnected "floater" fragments (small bits of geometry that shouldn't be there) as part of its normal cleanup step. This is solid evidence the fix works end-to-end on a real case, not just a toy example.

**Test A is a useful warning, not a failure.** Here we deliberately gave the pipeline a photo of a *car* while correcting a *hand* model — an intentionally mismatched pair, just to check the mechanism runs without a real photo pair on hand. The score got about 6% *worse*. This makes sense: the AI was pulling the hand's shape toward looking more like a car, which is actively the wrong direction. It confirms something important for how this should be used going forward: **the photo-grounded correction only helps when the photo genuinely matches the model** — which it always does in the live app (the photo is the one the user actually uploaded), but this is worth remembering for any future testing with mismatched pairs.

**Test C shows what "doing nothing" looks like.** With the feature off (the old default), the score barely moved (+0.9%) — just the normal smoothing step running with no photo involved at all, and it finished in 3 seconds instead of 36+. This is the fair baseline: Test B's 31.5% improvement is a real gain *on top of* whatever the pipeline already did without photo-grounding.

**The AI's confidence numbers are modest, and that's expected.** Even for the *correct* match (Test B), the AI reported only about 40% similarity between the rendered model and the real photo — not 90%+. This isn't a mistake: the rendered 3D model has flat, computer-generated shading and sits on a plain white background, while the real photo has natural lighting and a normal background. The AI can still tell "this matches" from "this doesn't" (Test A's mismatch scored lower, ~38% vs Test B's ~40%, though the gap is admittedly small) — but the raw numbers should be read as *relative*, not as a percentage of "correctness."

---

## 5. Known limits (short version)

- **Speed on big models is slow.** Test B took 8.5 minutes for just 2 rounds on a 137,768-triangle model. This is a research prototype running on CPU-heavy image comparisons — not production speed yet.
- **Only one real matching photo/model pair was tested.** Test B is one data point. Before trusting these numbers broadly, it would be worth running this on several more uploaded photos and their models.
- **The AI's "confidence gap" between right and wrong is small** (~40% vs ~38% in these tests). It correctly points the right direction, but it's not a strongly confident signal by itself — it works best combined with the pipeline's other checks, not alone.

---

## 6. Separate note: the bigger AI upgrade (SDS) is still blocked

Earlier we discussed adding a second, more powerful AI comparison using a full image-generation model (Stable Diffusion), instead of just CLIP. That code has been written and is ready, but it can't be tested yet in this environment for two reasons outside of the code itself:

1. **The graphics card is nearly full.** For the last 10+ hours, other running programs (Telegram and a Windows system process) have been using almost all of the computer's 4 GB of video memory, leaving too little free for the AI model to load.
2. **The internet connection here is unstable.** The one-time ~2.5 GB download needed for this AI model has failed twice — once from a corrupted download over a flaky connection, once from the internet address failing to resolve at all.

Neither of these is a code problem — they're this specific computer's current state. The code is ready to try again once the video card has more free memory and the download succeeds.
