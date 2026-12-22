# Changes

## 2027.8.0 (2026-12-22)

The closing sentence of Lab 1.3 follows the result. No slide, data, figure, checkpoint key or practice-question key changed.

- Lab 1.3: the diagnosis said "input-bound" and named the cost of decoding images whatever phase came first. It says so now only when loading is the largest phase; otherwise it names the phase that is, with its share and the share of loading. The "Carry forward" line no longer says that loading is the largest phase in every run. The first question of "Check yourself" now speaks of the course's own run too.

## 2027.7.0 (2026-12-20)

The course promises only what it holds. No lab, data, checkpoint key or practice-question key changed.

- Assessment: the supervised entry quiz and exit check are no longer promised, because the course holds no paper for them. Their 20% is shared among the other parts: the capstone repository is now 75% of the grade (it was 60%) and the live defence 25% (it was 20%). Passing is 70% overall, with at least 60% on the capstone rubric. The notes of the Day 1 title and the capstone `rubric` say so.
- Outcome 1: the slide `analytical-model` names the four pre-work estimates as the evidence, in place of the check. The evidence in `course.json` does not change.
- Pre-work: the reading and the four estimates stay, as a self-check without marks, with the first attempt AI-off.
- README: the sentence about exam items kept elsewhere is gone.

## 2027.6.0 (2026-12-20)

- Fixed (reasons): the leaf classifier is not limited by memory bandwidth at batch 1 (`batch-sweep` notes, Lab 3.1): a larger batch helps because it gives idle cores work and spreads the fixed cost of each call. Batch norm is folded by the export, not by the runtime (`graph-levels`, `fold-batch-norm` notes, Labs 2.4 and 4.1). The runtime optimises the graph each time it loads the file, not once ahead of time (`why-export`, `checkpoint-4` of day 2). A bootstrap interval covers another sample in the same machine state, not a re-run (`bootstrap-interval`). Checkpointing in PyTorch recomputes every segment but the last (`activation-checkpointing`, Lab 2.3).
- Fixed (figures): prompts of 134 and 326 tokens (`lm-measured`) and a cache of 474 tokens, 2,912.3 kB (`kv-cache`); a training peak about 250 times the fixed part (`review-day-2`), which is about 5 MB (`checkpoint-1` of day 2); a bandwidth copy of 268 MB (`this-laptop`, `caches-and-reuse`, Lab 1.1); the accuracy lost before fine-tuning, about 91 points (Lab 3.4); the 4-bit file, about a sixth of the 32-bit one (Lab 3.3).
- Fixed: day 2 tries three ways to train and compiles for inference (`tomorrow-memory`, the day 2 title notes); py-spy needs no sudo on Linux when it starts the program itself (`flame-graphs` notes, Lab 1.3); batch 32 serves more leaves per second than batch 1, not several times more (Lab 3.1).
- Fixed (practice questions): the layer size and intensity in `q-lo1-batching-intensity` and the two separate intervals in `q-lo5-paired`. No answer key, lab computation or data changed.

## 2027.5.0 (2026-12-20)

- Changed (speaker notes only): six questions whose answer was already on screen or on the slide before now ask for something the room has not seen. `background-load` (day 1) asks how far the 99th percentile moves; `four-parts-of-memory` (day 2) asks for the bytes per parameter and why layer outputs are kept; `effective-batch` asks how many leaves fit under 400 MB; `why-fusion` asks where the data would have to stay; `lm-measured` (day 3) asks how many times longer the first token takes; `paired-comparison` (day 4) asks for the formula. No slide text, lab, data, answer key or practice question changed.

## 2027.4.0 (2026-12-16)

- Changed (pacing): every deck now reveals lists, cards, flows and result cells one press at a time, in speaking order; the speaker notes say what each press shows and what to ask before it.
- Added: `course-map` (the engine course map) after the Day 1 agenda, and `course-assumes` after the Day 1 Session 1 slide, a refresher of what the course assumes (batch and epoch, the forward and backward pass, inference, float32). Removed the four day cards from `four-days-one-machine` (the course map shows the days).
- Changed: each term is defined with `<dfn>` where the room first meets it, and course.json lists the terms the build checks. Recap callouts on `latency-distribution` (percentile), `meet-questions-model` (token, transformer), `kv-cache` (attention keys and values) and `route-by-classification` (classification levels). FLOPs, TTFT and ONNX are spelled out.
- Changed: `number-formats` no longer calls itself a recap of AE-202: float16 and bfloat16 are taught here.
- Changed: headings of result slides are neutral and the result is the last press (for example `precision-result`, `fit-table`, `compile-result`, `batch-sweep`, `classifier-int8`, `pruning-results`, `benchmark-report`, `quality-by-crop`, `stage-table`, `path-after`, `results-table`); kickers name the idea, and lab numbers moved to the notes.
- Changed: Day 1 Session 3 order: `profiler-table` now follows `step-ranking` and `amdahl-ceiling`, so the timers answer the prediction before the profiler is read.
- Added: `grad-scaler` (Day 2, Session 2), the gradient scaler's code and rules, split from `loss-scaling`.
- Changed: the verdict rule of the quality check is on `quality-by-crop`; pointers to other courses moved to small text or the notes.

## 2027.3.0 (2026-12-14)

- Changed: day 4, session 4 "Budgets and trade-offs" is now "From photo to answer: the request path": the field app's request broken into stages from a trace of 400 requests, the largest stage fixed first by resizing photos on the phone to the model's 64 pixels (with a parity check on the resizing filter), the audit copy moved off the path through an outbox, and the model variant checked against an end-to-end budget. New slides `request-path`, `stage-table`, `resize-on-phone`, `same-filter`, `writes-off-path`, `path-after`; `case-budget`, `results-table`, `order-by-impact`, `capstone-brief` and `checkpoint-4` rewritten; `energy-estimate` removed (energy is now the lab's stretch).
- Changed: Lab 4.4 is now "The request path against its budget" (`D4_4_request_path.ipynb`), replacing `D4_4_budget_choice.ipynb`. New supplied data `data/supplied/request_trace.csv` (synthetic, from `labs/_tools/make_request_trace.py`) and an end-to-end line in `budget.json`.
- Changed: day 3, session 1 is now "Latency, throughput and dynamic batching": `goodput` replaced by `dynamic-batcher` and `dynamic-batcher-sim`; `checkpoint-1` asks for a dynamic batcher's settings at a regional peak. Lab 3.1 writes the batcher's rule and chooses its maximum batch and maximum wait for a quiet office and a busy peak (helpers `arrivals_ms` and `dynamic_batching` in `advisory.py`).
- Changed: day 3, session 2 is now "A small language model on the device": new slides `output-cost` and `output-cap` (the answer time grows with output tokens; cap the output) and `on-device-offline` (offline offices, no round trip). Lab 3.2 measures the answer time under three output caps and routes questions by data classification and then by network.
- Changed: LO7 names the request path from the input on the device to the reply.
- Added: 22 exam-style practice questions, one or more per session; 20 short practice questions lengthened with figures and context; `q-lo7-energy` removed with its slide.
- Added: NVIDIA Triton Inference Server (dynamic batcher) and TorchServe (batch inference) to the sources.
- Changed: the case is described, not named. The case organisation is "a private farm-advisory company" ("the advisory company"); its two models are "the leaf classifier" (and "the small classifier") and "the questions model"; the farmer questions name Region A to D instead of real regions. The helper module is now `labs/advisory.py`, the slow training script `labs/retrain_classifier.py`, the model files `data/models/classifier*` and `lm_*.pt`, the quick-mode variable `AE206_QUICK`; slide ids `case-study`, `meet-questions-model`, `lm-measured`, `classifier-int8`, `lm-quantised`, `case-budget`. The questions model was retrained on the relabelled questions with the same seed and recipe; the float16 figures of day 2 come from the retrained model.
- Fixed (review): the README's outcome LO7 follows course.json (the request path).

## 2027.2.0 (2026-11-24)

- Added: `fp16-underflow-signs` and `loss-scaling` (day 2, session 2): reading float16 gradient underflow from a measured table and fixing it with a loss scale, with the figures computed by `labs/_tools/fp16_underflow.py`.
- Added: a stretch in Lab 2.2 that measures the gradients float16 loses on the leaf classifier and picks a loss scale, on any machine.
- Added: a practice question on float16 underflow (day 2, session 2).
- Added: the PyTorch AMP examples page to the sources.
- Tightened: `hardware-support` and the notes of `claims-and-hardware` (day 2).
