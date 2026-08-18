> Public snapshot. Personal recordings are referred to generically; the
> unredacted copy lives in the working folder.

# Resume here — state as of 2026-08-17, 14:30

Supersedes `HANDOFF.md`, whose numbers describe a head that no longer exists.

---

## 1. How to run it

Desktop shortcut **"YouTube Timeline & Channel Tools"** → runs from source
(`pythonw app.py`, workdir = this folder), so code edits are live with no rebuild.
Never point it at `youtubespritedownloader/dist/` — that build goes stale silently
and cost a whole scan with the wrong head.

**Settings that work:**

| Control | Value |
|---|---|
| Task | Local Video Detection |
| Detection model | **v3** (`models/cleavage_head_v3.json`) |
| Max results (frames) | **60** (10-20 for a short clip) — means *frames returned*, not scenes |
| Vision LLM | **off** |
| Run natively without Docker | **on** |
| Minimum Detection Score | ignored whenever Max results > 0 — see §3 |
| Extraction FPS | **1.0–2.0**. Never 25 — that decoded 56,500 frames for a 19-min video and took 12:54 |

4K source? Transcode to a 1080p proxy first — it took one scan from 1.5x to 4.2x
realtime:

```
ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i "IN.mkv" \
  -vf scale_cuda=1920:-2 -c:v h264_nvenc -preset p4 -cq 23 -an "OUT.mp4"
```

---

## 2. Where things got to

The head shipped at the start was fitted on **16 positive crops** from 3 videos. It
fired on ~0.1% of frames — on `Baadshah (1999)` it scored a frame the user flagged as
an obvious positive at **0.0024**, and found ~5 real scenes in a 167-minute film.

After retraining on user labels:

| | old head | now |
|---|---|---|
| AUC on the original 20 Baadshah test frames | 0.214 | **0.845** |
| That `85:50` frame | 0.0024 | **0.989** |
| Real scenes found in Baadshah | ~5 | **21** |
| Sunny Sanskari (2025, unseen film) | — | 40 real scenes, precision 0.604 |

**Corpus:** 13 videos, ~2,600 crops, ~258 yes / ~94 marginal / ~1,850 no.
Lives in `<Downloads>/YouTube Timeline Thumbnails/dataset_v2/`.

---

## 3. The thing to understand before changing anything

**The score is not comparable between videos.** Same head, threshold 0.55:

```
reels_vertical   precision 1.00, recall 0.17
haldi_transf     precision 1.00, recall 0.15
biggboss         precision 0.00, recall 0.00
sunny_sanskari   (0.90 worked here: precision 0.60, 40 scenes)
```

Perfect precision, almost nothing found — three times. Every threshold recommended
during the session turned out wrong for the next video (0.35 too low, 0.90 far too
high). The head **ranks** well (AUC 0.72–0.84) and **calibrates** badly.

Hence **Max scenes**: ask for the best N moments, which the model can answer, instead
of a threshold, which it can't. `--top-scenes N` groups matches into scenes (>10s gap)
and spends a budget of `N x --per-scene` frames across however many exist — so a
46-minute continuous livestream yields ~180 frames rather than 2,225, and a
scene-heavy film still yields ~180.

**When `--top-scenes` is set the threshold is ignored entirely** (collection floor
drops to 0.01) and the log says so. This matters: it previously acted as a gate
*before* ranking, so a real moment scoring 0.15 was discarded before top-scenes ever
saw it — which is why early runs on `home_video_1` could not find a known positive at
any setting.

### Gallery quirks fixed 2026-08-17

- **"Max scenes" was a scene count**, so asking for 20 returned 53 frames and looked
  inert. Renamed **Max results (frames)** and now means frames returned.
- **Visibility / Shot Scale dropdowns were dead** — those fields are only populated by
  the Vision LLM head, so with the trained head every card is `unknown` and any choice
  but "Any" hid everything. They are now omitted unless the LLM actually ran. The
  prominence slider is unaffected and still works.

---

## 4. Do not repeat these — all measured, all negative

| Hypothesis | Result |
|---|---|
| More data from the same film (Baadshah 2fps, +153) | **−0.124** AP on naagan |
| More videos (sunny_sanskari, +139) | flat to negative |
| Drop holi from training | +0.012 — noise |
| Model-blind sampling (fixed-interval harvest, +690) | **−0.011** |

Vertical 9:16 was tested separately (`harvest5/reels_vertical`, 217 cards → 23 yes,
21 marginal). **No blind spot**: v3 AUC **0.835** there vs the LLM's 0.724, and all 4
frames it fired on were correct. ROI area runs 2–3x larger than landscape (median 9.6%
vs 3.6–6.4%), so `chest_area_fraction` does shift — but ranking survives it. Vertical
needs no fix; it needs a lower operating point, like everything else.

**Learning curve — the reason all four failed:**

```
training videos    2      4      7      9
mean AP        0.708  0.732  0.733  0.732
```

**Flat past 4 videos.** ~1,500 of the ~2,000 cards labelled bought nothing. Data is
not the constraint and has not been for a long time. Check the learning curve before
asking for more labels.

---

## 4b. Open thread: personal footage (`home_video_1`) — v3 does not transfer

User will supply more videos of this kind. Nothing to do until then.

Also seen on a second home video: scores span 0.014-0.997 yet most returned
frames have no visible cleavage — confident scores on the wrong things. **Home video is
effectively unsupported.** The corpus is entirely commercial: films, music videos,
reality TV, wedding coverage. Max results controls how many frames come back, not how
good they are; a shorter list of a wrong ranking is still wrong.

`home_video_1` (18.8 min, 1080p, **50 fps**, personal/non-commercial). One qualifying
moment, **15:21–15:28**, confirmed by the user.

Traced at 2s granularity:

```
   time  proposals  v3 score    LLM
  15:20          1    0.0035    0.2
  15:22          1    0.1581    0.8
  15:24          1    0.0517    0.7
  15:28          1    0.0439    0.8
```

**Stage 1 produced a crop every time; the head returned ~0.05.** Not a proposal bug,
not a threshold bug — the head is blind to this content. Same shape as the original
v1 failure on Baadshah.

On a 3-minute clip (14:00–17:00) with `--top-scenes 10`, the moment **is** found, but
**7 false positives outrank its best frame** (0.146, rank 8 of 46), most of them from
one stretch at 02:29–02:56. Whole score range compressed to 0.011–0.373; on commercial
video v3 produces 0.9+. Usable on a 3-minute clip, would not scale to a long video.

Harvested and labelled: `harvest6/home_video_1/`, 128 cards → **2 yes, 126 no** (4s sampling,
so the 2 are samples of the one event, not its full extent). The 126 negatives are
useful — a new domain, and 02:29–02:56 is exactly the confusion to train against.

**Do not conclude the plateau applies here.** The learning curve was measured entirely
on commercial video. This is domain shift, the same open question as vertical Reels.
Three or four videos of this kind with distinct events would settle whether it is
learnable; one video with one event cannot.

Stage 1 also proposes on only **45%** of frames here — lowest in the corpus — and gave
nothing at all at 15:14–15:18. Worth checking if more of this footage arrives.

---

## 5. Open work, ranked — none of it needs more labelling

**a. ~~Gradient boosting~~ — DEAD, do not attempt (measured 2026-08-17 14:00)**

After the label re-review, the gap to the current head collapsed:

```
model                                mean AP   exportable
logistic C=0.01  (v3, current)         0.807         yes
HistGradientBoosting maxleaf=15        0.820          NO   <- skl2onnx cannot convert it
GradientBoosting n=500 lr=0.05         0.808         yes
GradientBoosting n=300                 0.803         yes
RandomForest n=400 balanced            0.791         yes
```

**Best exportable model = +0.001 over what already ships.** Not worth a new
serialisation path, an ONNX export step and a parity pass.

Earlier in the session this looked like +0.078 (logistic 0.732 vs HistGB 0.810). Same
folds, same code — the *corpus* changed in between (251 legacy positives re-reviewed,
Marginal tier added, 128 hard negatives from home_video_1). The head gained +0.031 and the trees
+0.010. **Most of what boosting bought was the ability to fit around label noise**, and
the re-review removed it. Cleaning labels beat changing models.

`skl2onnx` 1.20 also cannot convert `HistGradientBoostingClassifier` under sklearn 1.8
("Expected an int, got a boolean" in the tree exporter), so the only model that beats
the head materially is undeployable anyway. `GradientBoostingClassifier` and
`RandomForestClassifier` do convert cleanly (max diff ~1e-7) if this is ever revisited.

**b. Faster frame extraction — `cap.grab()` DONE 2026-08-17, the rest still open.**

`cap.read()` is `grab()` + `retrieve()`, and `retrieve()` (BGR conversion + ~6 MB copy
into Python) is the expensive half. At 1 fps from 24 fps we paid it for 23 frames in 24
and discarded them. Now `grab()` skips, `read()` only on frames we score:

```
decode alone   249 fps -> 1732 fps   (6.95x)
```

Verified **bit-identical** on a 3-minute clip: same 46 matches, same timestamps, max
score difference 0.00e+00. Decode was 83% of runtime, so total scan time should be
roughly a third of what it was. Also removed a now-redundant `frame.copy()`.

Remaining decode options, only if scans still feel slow:

| | gain | effort |
|---|---|---|
| ~~`cap.grab()` for skipped frames~~ | **done, 6.95x** | — |
| ffmpeg + NVDEC with `-vf fps=N` | 3–5x | moderate |
| Parallel chunk decoding | ~linear in cores | moderate |
| Keyframe-only first pass, dense pass around hits | 10–20x | changes semantics |

Verify any decode change match-for-match against the current path — scores shifted
0.058 between ONNX Runtime versions, enough to flip matches near a threshold.

**c. `LLMCleavageHead` is unsafe for long scans.** In `person_extractor/cleavage.py`
it turns any failure into `0.0` — indistinguishable from "no cleavage" — and has none
of the poison-crop recovery in `tools/llm_rescore.py`. The GUI checkbox is off by
default and greys out the model dropdown, but the code path is still a trap.

---

## 6. What the LLM is and isn't for

Qwen2.5-VL-3B via LM Studio. It answers *"is cleavage technically visible"*; the label
rule is *"is it worth putting in output"*. It cannot tell **Marginal** from **Yes** —
on haldi_surprise, mean score 0.80 vs 0.82. So precision at >=0.8 swings 0.75 → 0.04
by content, and the trained head out-ranks it on **most videos tested**.

Use it to **order a review queue**, never to score output.

---

## 7. Label rule (agreed with the user)

| | |
|---|---|
| **Yes** (`1`) | clearly visible cleavage, *any* size in frame |
| **Marginal** (`2`) | technically visible but not worth outputting — "half a cm" |
| **No** (`0`) | not visible |
| **Skip** (`-1`) | genuinely can't tell (blur, motion, angle) |

Small-in-frame is **prominence**, measured separately and filtered downstream — it is
*not* a reason to mark No. Marginal trains as a negative (measured a wash vs excluding
it, and it matches the intent). `train_head.py` keeps only `{0,1}`.

Label quality is good: 1.1% self-contradiction on near-identical crops (cosine >=0.98).

---

## 8. Tools written this session

| File | Purpose |
|---|---|
| `tools/funnel_probe.py` | fixed-interval sampling; reports where candidates die in the cascade |
| `tools/llm_rescore.py` | LLM scoring + review-page generator; auto-recovers from poison crops |
| `tools/build_dataset.py` | labels → `manifest.json` + `embeddings.npz` for `train_head.py` |
| `tools/review_page.py` | turns scan output into a labellable page (the gallery is read-only) |
| `tools/extract_rois.py` | regenerate ROI crops from saved frames, no Docker |

Harvest loop: `funnel_probe` → `llm_rescore` → review in browser → `build_dataset
--append` → `train_head.py`.

---

## 9. Gotchas that cost time tonight

- **Paths pasted with quotes.** Windows "Copy as path" adds `"`, which is not an
  absolute path, so it resolved against the cwd and the video was never opened — while
  the run reported *"Found 0 matches"* and exited 0. Both now stripped, and a run where
  no video opens exits 1.
- **Docker is ~2x slower and numerically different.** Container ships onnxruntime
  1.24.1, host has 1.28.0 — 187 vs 183 matches on the same film. All features behind
  the heads were extracted natively. Run natively.
- **One bad crop wedges LM Studio permanently** — it emits `?` forever until the model
  is reloaded. `llm_rescore.py` detects it, reloads via `lms`, retries once, quarantines
  the crop. Took a 416-crop run from 48 cascading losses to one named casualty.
  Use `--workers 1` so reloads stay exclusive.
- **LM Studio context is divided by parallel slots.** 8192 with Parallel 4 gives each
  request 2048 and throws "Context size has been exceeded" on large crops.
- **Structured output is broken** in LM Studio 0.4.20 for this model
  ("Unexpected empty grammar stack"). `--structured` is opt-in and off.
- **Cancel/close now stops the Docker container.** It previously killed only the pwsh
  wrapper, leaving containers running — three ended up competing for the GPU.
- **Review pages must not pre-seed** when they will also be used to measure. Seeding
  every card to 0 made an early recall figure circular (reported 1.000; meaningless).

---

## 10. Reference

- Corpus: `<Downloads>/YouTube Timeline Thumbnails/dataset_v2/`
  (`manifest.json`, `labels.json`, `embeddings.npz`, `crops/`;
  `labels_pre_rereview.json` is the pre-re-review backup)
- Harvests: `harvest2/` … `harvest5/`, `badshah/funnel/`, `dataset_mv/`
- Heads: `models/cleavage_head_v3.json` (current), `_v2` (previous), `.json` (original, 16 positives)
- LM Studio: load `qwen2.5-vl-3b-instruct` with `lms load ... -c 8192 --parallel 1`

---

## 11. Next session — start here

**Nothing is blocked on the user except more personal-footage videos (§4b).**

Highest value, in order:

1. **`cap.grab()` for skipped frames** (§5b) — ~3 lines, 1.3–2x faster scans. The only
   cheap certain win left.
2. When 3–4 more personal-footage videos arrive: harvest at 2–4s, label, retrain,
   and test whether that domain is learnable (§4b). Do **not** densely sample one
   event — correlated positives from few moments measured **−0.124** (§4).

Do not ask for more labels on commercial video for *accuracy* — the learning curve (§4)
is flat. But note the re-review showed **label quality still mattered** (+0.031 to the
head) long after label *quantity* stopped. Cleaning beats collecting.

Gradient boosting is dead (§5a). Do not re-derive it.

**Last verified working:** GUI on a 3-min clip, v3 + Max scenes 10 + native, found a
known positive that no threshold setting could previously reach.
