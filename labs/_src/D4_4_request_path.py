# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9", "psutil>=6.0", "torch>=2.6", "pillow>=11.0", "onnxruntime>=1.21"]
# ///
# %% [markdown]
# # Lab 4.4 · The request path against its budget
#
# Day 4 · Session 4 (From photo to answer: the request path) · 25 min.
#
# A farm agent does not wait for the leaf classifier alone. The field app scales the photo, sends it over the
# phone's link to the farm-office laptop, the laptop decodes and resizes it, the leaf classifier answers, the
# laptop writes the farm record and sends an audit copy to head office, then the reply goes back.
# The field app traced 400 requests of one day (`data/supplied/request_trace.csv`, synthetic).
# You break the wait into stages, fix the largest stage first, move a write the reply does not
# need off the path, and check the result against the end-to-end budget of the advisory company (the case organisation, a private farm-advisory company). Then you choose your
# capstone model and budget.
#
# **Tasks**
# - [ ] Break each request into stages · 4 min
# - [ ] Resize on the phone, and prove the model sees the same input · 7 min
# - [ ] Move the audit copy off the request path · 5 min
# - [ ] The end-to-end budget and the order of the changes · 5 min
# - [ ] Capstone model and budget · 4 min
# - [ ] ✱ Stretch · Energy per 1,000 predictions, with its assumption
#
# AI policy for this lab: AI-tutor for the code; the choice of changes and their order is yours.

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/ae-206.git"
    if not Path("/content/ae-206").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/ae-206"], check=True)
    os.chdir("/content/ae-206/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("_tools").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import csv
import io
import json
import queue
import threading
import time
import numpy as np
from PIL import Image
import advisory as U

BUDGET = json.loads((U.SUPPLIED / "budget.json").read_text(encoding="utf-8"))
trace = U.request_trace()
print(f"{len(trace)} traced requests; end-to-end budget: {BUDGET['e2e_p95_ms_max']} ms at the 95th percentile, "
      f"from the photo to the answer on the phone")

# %% [markdown]
# ## 1 · Break each request into stages
#
# Each row holds the time of every stage but one. The upload is computed: the photo's bytes,
# times 8 bits, divided by the phone's link speed in kilobits per second, gives milliseconds.
#
# ✏️ **Exercise** · Return a dictionary of the seven stages of one request, in milliseconds:
# `phone`, `round trip`, `upload`, `decode and resize`, `model`, `record write`, `audit copy`.

# %%
STAGES = ("phone", "round trip", "upload", "decode and resize", "model", "record write", "audit copy")


def stage_ms(r):
    # BEGIN SOLUTION
    return {"phone": r["phone_ms"], "round trip": r["round_trip_ms"],
            "upload": r["photo_bytes"] * 8 / r["link_kbps"], "decode and resize": r["decode_resize_ms"],
            "model": r["model_ms"], "record write": r["record_write_ms"], "audit copy": r["audit_sync_ms"]}
    # END SOLUTION

# %%
# Check, with a safety net: the cells below still run when the exercise is not done yet
def _stage_ms(r):
    return {"phone": r["phone_ms"], "round trip": r["round_trip_ms"],
            "upload": r["photo_bytes"] * 8 / r["link_kbps"], "decode and resize": r["decode_resize_ms"],
            "model": r["model_ms"], "record write": r["record_write_ms"], "audit copy": r["audit_sync_ms"]}

try:
    stages = [stage_ms(r) for r in trace]
except NotImplementedError:
    stages = [_stage_ms(r) for r in trace]
assert all(abs(a[k] - b[k]) < 1e-9 for a, b in zip(stages, map(_stage_ms, trace)) for k in STAGES)
total = np.array([sum(s.values()) for s in stages])
mean_total = total.mean()
print(f"{'stage':18s} {'median ms':>10s} {'p95 ms':>8s} {'share of the wait':>18s}")
for k in STAGES:
    v = np.array([s[k] for s in stages])
    print(f"{k:18s} {np.median(v):10.1f} {np.percentile(v, 95):8.1f} {v.mean() / mean_total:18.1%}")
print(f"{'whole request':18s} {np.median(total):10.1f} {np.percentile(total, 95):8.1f}")
largest = max(STAGES, key=lambda k: np.mean([s[k] for s in stages]))
print("largest stage:", largest)

# %% [markdown]
# **Look at** the model's share. The leaf classifier is the part the week made faster, and it is about a
# thousandth of the wait. Making it free would not move the total: as on Day 1, removing one
# stage can never save more than that stage's own time.

# %% [markdown]
# ## 2 · Resize on the phone, and prove the model sees the same input
#
# The leaf classifier keeps 64 pixels; the laptop throws the rest away after the upload. If the phone resizes
# to 64 pixels before it sends, the photo is much smaller. The model's input must not change: the
# phone must use the **same** resizing filter as the laptop (bilinear), or the classes can move.
#
# ✏️ **Exercise** · Return the PNG bytes the phone sends if it resizes the photo to 64 by 64
# pixels with `Image.BILINEAR` first (use `U.png_bytes`).

# %%
def phone_resize(photo):
    # BEGIN SOLUTION
    return U.png_bytes(photo.resize((64, 64), Image.BILINEAR))
    # END SOLUTION

# %%
def laptop_input(png):
    """What the laptop gives the leaf classifier: decode, convert to RGB, resize to 64 if larger."""
    img = Image.open(io.BytesIO(png)).convert("RGB")
    if img.size != (64, 64):
        img = img.resize((64, 64), Image.BILINEAR)
    return np.array(img)


try:
    phone_resize(U.field_photo(18_000))
    resize = phone_resize
except NotImplementedError:
    resize = lambda photo: U.png_bytes(photo.resize((64, 64), Image.BILINEAR))

sess = U.onnx_session(U.MODELS / "classifier_int8.onnx")
K = U.pick(40, 12)
rows = []
for r in trace[:K]:
    photo = U.field_photo(r["leaf"])
    big, small = U.png_bytes(photo), resize(photo)
    t0 = time.perf_counter(); a = laptop_input(big); t_big = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter(); b = laptop_input(small); t_small = (time.perf_counter() - t0) * 1000
    wrong = np.array(Image.open(io.BytesIO(U.png_bytes(photo.resize((64, 64), Image.NEAREST)))))
    cls = U.onnx_predict(sess, np.stack([a, b, wrong]))
    rows.append({"bytes_224": len(big), "bytes_64": len(small), "decode_224_ms": t_big, "decode_64_ms": t_small,
                 "max_pixel_diff": int(np.abs(a.astype(int) - b.astype(int)).max()),
                 "same_class": bool(cls[0] == cls[1]), "nearest_same_class": bool(cls[0] == cls[2]),
                 "nearest_pixel_diff": int(np.abs(a.astype(int) - wrong.astype(int)).max())})
ratio = np.median([x["bytes_64"] for x in rows]) / np.median([x["bytes_224"] for x in rows])
dec_ratio = np.median([x["decode_64_ms"] for x in rows]) / np.median([x["decode_224_ms"] for x in rows])
print(f"photo: median {np.median([x['bytes_224'] for x in rows]) / 1000:.1f} kB at 224 px, "
      f"{np.median([x['bytes_64'] for x in rows]) / 1000:.1f} kB at 64 px ({1 / ratio:.0f} times smaller)")
print(f"laptop decode: {np.median([x['decode_224_ms'] for x in rows]):.1f} ms at 224 px, "
      f"{np.median([x['decode_64_ms'] for x in rows]):.1f} ms at 64 px on this machine")
print(f"same filter on the phone: largest pixel difference {max(x['max_pixel_diff'] for x in rows)}, "
      f"same class on {sum(x['same_class'] for x in rows)} of {K} leaves")
print(f"nearest-neighbour on the phone: largest pixel difference {max(x['nearest_pixel_diff'] for x in rows)}, "
      f"same class on {sum(x['nearest_same_class'] for x in rows)} of {K} leaves")
assert all(x["max_pixel_diff"] == 0 and x["same_class"] for x in rows)

# %% [markdown]
# Now apply the change to every traced request: the upload carries the smaller photo, and the
# laptop's decode shrinks by the ratio you measured.

# %%
def after_resize(s):
    s = dict(s)
    s["upload"] *= ratio
    s["decode and resize"] *= dec_ratio
    return s

resized = [after_resize(s) for s in stages]
total_resized = np.array([sum(s.values()) for s in resized])
print(f"p95 of the whole request: {np.percentile(total, 95):.0f} ms before, {np.percentile(total_resized, 95):.0f} ms "
      f"after resizing on the phone (budget {BUDGET['e2e_p95_ms_max']} ms)")
largest = max(STAGES, key=lambda k: np.mean([s[k] for s in resized]))
print("largest stage now:", largest)

# %% [markdown]
# ## 3 · Move the audit copy off the request path
#
# The farm record must be written before the agent leaves the farm: it stays on the path. The
# audit copy for head office is needed, but not by the agent who is waiting. So the request puts
# it in an **outbox** and replies at once; a worker sends the outbox to head office in the
# background. Nothing is lost as long as the outbox keeps every item until it is sent. Here the
# outbox is a queue in memory; in production it is a table in the same local database, written
# in the same transaction as the record, so a restart loses nothing.
#
# ✏️ **Exercise** · Write `handle`: append the record to `records`, put the audit copy (the row)
# in `outbox`, and return the reply `"answer for " + row["request"]`. Do not call `send_audit`.

# %%
records, sent = [], []


def send_audit(row):
    """The synchronous call to head office: its traced time, 100 times faster for this demo."""
    time.sleep(row["audit_sync_ms"] / 1000 / 100)
    sent.append(row["request"])


def handle(row, outbox):
    # BEGIN SOLUTION
    records.append(row["request"])
    outbox.put(row)
    return "answer for " + row["request"]
    # END SOLUTION

# %%
def worker(outbox):
    while True:
        item = outbox.get()
        if item is None:
            break
        send_audit(item)
        outbox.task_done()


outbox = queue.Queue()
threading.Thread(target=worker, args=(outbox,), daemon=True).start()
try:
    handle(trace[0], outbox)
    use = handle
except NotImplementedError:
    def use(row, outbox):
        records.append(row["request"])
        outbox.put(row)
        return "answer for " + row["request"]
    use(trace[0], outbox)
waits = []
for row in trace[1:K]:
    t0 = time.perf_counter()
    use(row, outbox)
    waits.append((time.perf_counter() - t0) * 1000)
outbox.join()
outbox.put(None)
print(f"handle() returned in a median of {np.median(waits):.3f} ms; the outbox sent {len(sent)} audit copies "
      f"for {len(records)} records")
assert len(sent) == len(records) == K

moved = [dict(s, **{"audit copy": 0.0}) for s in resized]
total_both = np.array([sum(s.values()) for s in moved])
print(f"p95 of the whole request after both changes: {np.percentile(total_both, 95):.0f} ms "
      f"(budget {BUDGET['e2e_p95_ms_max']} ms)")

# %% [markdown]
# ## 4 · The end-to-end budget and the order of the changes
#
# The optimisation log lists changes by measured impact, largest first. The model change of the
# week belongs in it too: the 8-bit file against the 32-bit file in ONNX Runtime, from the
# supplied results table (`data/supplied/results_table.csv`, 95th-percentile milliseconds per
# leaf).
#
# ✏️ **Exercise** · Return the list of `(change, p95 saved in ms)` sorted by the saving, largest
# first.

# %%
with open(U.SUPPLIED / "results_table.csv", encoding="utf-8") as f:
    table = {(r["variant"], r["runtime"]): r for r in csv.DictReader(f)}
model_saving = float(table[("Classifier 32-bit", "ONNX Runtime")]["p95_ms"]) - float(table[("Classifier 8-bit", "ONNX Runtime")]["p95_ms"])
p95 = lambda t: float(np.percentile(t, 95))
changes = [("8-bit model file", model_saving),
           ("audit copy off the path", p95(total_resized) - p95(total_both)),
           ("resize on the phone", p95(total) - p95(total_resized))]


def by_impact(changes):
    # BEGIN SOLUTION
    return sorted(changes, key=lambda c: c[1], reverse=True)
    # END SOLUTION

# %%
try:
    log = by_impact(changes)
except NotImplementedError:
    log = sorted(changes, key=lambda c: c[1], reverse=True)
for i, (name, saved) in enumerate(log, 1):
    print(f"{i}. {name:26s} p95 saved: {saved:7.1f} ms")
meets = p95(total_both) <= BUDGET["e2e_p95_ms_max"]
print(f"end-to-end p95 {p95(total_both):.0f} ms against {BUDGET['e2e_p95_ms_max']} ms: {'meets' if meets else 'misses'} the budget")
assert log[0][0] == "resize on the phone"
U.save_reference("d4_4_path", {"p95_before": p95(total), "p95_resized": p95(total_resized), "p95_both": p95(total_both),
                               "median_before": float(np.median(total)), "median_both": float(np.median(total_both)),
                               "bytes_ratio": float(ratio), "log": log, "meets": bool(meets)})

# %% [markdown]
# **Look at** the third line. The 8-bit file is still the right file (it meets every line of
# the model's own budget, Session 3), but on the agent's wait its effect is a rounding error.
# Measure the whole path before choosing what to optimise.

# %% [markdown]
# ## 5 · Capstone model and budget
#
# Your capstone is an optimisation study on a model of your choice: the leaf classifier, the questions model, or a model
# of your own that runs on a laptop processor or a free notebook GPU. Fill in the plan; it is
# saved to `artifacts/capstone_plan.md` and is the first file of your capstone repository
# (the template is `capstone/README_template.md`). Name the whole path the user waits for, not
# only the model.

# %%
PLAN = {
    "model": "Questions model (a small language model), 32-bit file",
    "target device": "my laptop: " + U.machine()["cpu"],
    "request path": "prompt built from the farm notes, prefill, decode up to an output cap, answer shown",
    "latency budget": "time to first token at most 50 ms and the whole answer within 1 s at a 256-character context",
    "memory budget": "peak at most 200 MB above the Python process at rest",
    "quality floor": "right answers within 2 points of the 32-bit model overall and in every language variety",
    "first measurement": "baseline profile of prefill and decode with torch.profiler and timers",
}
text = "# Capstone plan\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in PLAN.items()) + "\n"
(U.ARTIFACTS / "capstone_plan.md").write_text(text, encoding="utf-8")
print(text)

# %% [markdown]
# ## ✱ Stretch · Energy per 1,000 predictions
#
# No laptop in the room has a power meter, so energy is an **estimate**: the time a prediction
# keeps the processor busy, times an assumed power draw, written next to the number. The course
# assumes 15 W for a thin laptop's processor under load:
# `U.energy_per_1000(ms_per_prediction, watts)` returns watt-hours per 1,000 predictions. Compute
# it for the 32-bit and the 8-bit file from the results table, and say which assumption the
# figure rests on.

# %% [markdown]
# ## Check yourself
#
# 1. The model is a thousandth of the wait. Why was it still worth making it smaller this week?
# 2. Why must the phone use the same resizing filter as the laptop?
# 3. Which writes may leave the request path, and what must be true of the outbox?
#
# <details><summary>Answers</summary>
#
# 1. The model's own budget lines (file size, memory, latency on the laptop) still hold, and on
#    the night archive the model is most of the work. On the agent's wait it is not.
# 2. A different filter gives the model a different input; classes can change although the
#    model is the same file. Parity covers the preprocessing too (Session 1).
# 3. Writes the reply does not need, such as the audit copy or analytics. The outbox must keep
#    every item until it is sent, across a restart, or the move loses data.
# </details>
#
# ## Carry forward
#
# The stage table and the optimisation log are LO7's evidence on the request path
# (`artifacts/d4_4_path.json`); the capstone repeats the loop on the model and path you chose.
