# Changes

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
