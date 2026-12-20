# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9", "psutil>=6.0", "torch>=2.6", "pillow>=11.0"]
# ///
# %% [markdown]
# # Lab 3.1 · Batch size against latency
#
# Day 3 · Session 1 (Latency, throughput and dynamic batching) · 25 min.
#
# The leaf classifier serves two kinds of work at the advisory company (the case organisation, a private farm-advisory company). In a farm office an agent photographs one leaf at a
# time and waits for the answer: **latency**. In the spraying season the regional office answers
# every agent of the region on one machine, about 150 leaves per second at the peak:
# **throughput**, under a latency budget. You time the leaf classifier at batch sizes from 1 to 64, add the
# time a request waits for its batch, then put a dynamic batcher in front of the model and choose
# its two settings: the maximum batch size and the maximum wait.
#
# **Tasks**
# - [ ] Time batch sizes from 1 to 64 · 6 min
# - [ ] Throughput per batch size, and the plot · 4 min
# - [ ] Add the wait for a fixed batch to fill · 5 min
# - [ ] A dynamic batcher: maximum batch and maximum wait · 6 min
# - [ ] Settings for the office and for the regional peak · 4 min
# - [ ] ✱ Stretch · Double the regional peak: which setting still meets the budget?
#
# AI policy for this lab: AI-tutor.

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

import numpy as np
import torch
import matplotlib.pyplot as plt
import advisory as U

model = U.load_model("classifier")
x_test, _, _ = U.leaves("test", 64)
SIZES = (1, 2, 4, 8, 16, 32, 64)
BUDGET_P95_MS = 15          # the advisory company's latency budget for one leaf in a farm office
REGION_BUDGET_P95_MS = 60   # the regional office's budget for one leaf at the seasonal peak
N = U.pick(60, 20)
print(f"mode {U.MODE}: {U.THREADS} threads, budget {BUDGET_P95_MS} ms at the 95th percentile")

# %% [markdown]
# ## 1 · Time batch sizes from 1 to 64
#
# ✏️ **Exercise** · For one batch size `b`, return the list of milliseconds of `N` calls of
# the leaf classifier on the first `b` leaves, after a warm-up (use `U.time_ms` and `torch.no_grad()`).

# %%
def time_batch(b):
    # BEGIN SOLUTION
    xb = U.to_input(x_test[:b])
    with torch.no_grad():
        return U.time_ms(lambda: model(xb), n=N, warmup=3)
    # END SOLUTION

# %%
# Check, with a safety net: the cells below still run when the exercise is not done yet
def _time_batch(b):
    xb = U.to_input(x_test[:b])
    with torch.no_grad():
        return U.time_ms(lambda: model(xb), n=N, warmup=3)

try:
    lat = {b: time_batch(b) for b in SIZES}
except NotImplementedError:
    lat = {b: _time_batch(b) for b in SIZES}
for b in SIZES:
    s = U.summarise(lat[b])
    print(f"batch {b:3d}: median {s['median']:7.2f} ms   p95 {s['p95']:7.2f} ms")

# %% [markdown]
# ## 2 · Throughput per batch size, and the plot
#
# ✏️ **Exercise** · Return leaves per second for a batch of `b` that takes `median_ms`.

# %%
def throughput(b, median_ms):
    # BEGIN SOLUTION
    return b / median_ms * 1000
    # END SOLUTION

# %%
try:
    thr = {b: throughput(b, np.median(lat[b])) for b in SIZES}
except NotImplementedError:
    thr = {b: b / np.median(lat[b]) * 1000 for b in SIZES}
for b in SIZES:
    print(f"batch {b:3d}: {thr[b]:7.0f} leaves per second, {np.median(lat[b]) / b:6.2f} ms per leaf")

# %% [markdown]
# **Look at** where throughput stops growing. Batching helps while a single leaf leaves the
# processor's cores or vector units idle, and it spreads the fixed cost of each call over more
# leaves; once the cores are busy, a larger batch only takes longer. On a graphics processor the
# idle share at batch 1 is far larger, so batching buys even more there.

# %%
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot([thr[b] for b in SIZES], [np.median(lat[b]) for b in SIZES], "o-", color="#1f4e79")
for b in SIZES:
    ax.annotate(str(b), (thr[b], np.median(lat[b])), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax.axhline(BUDGET_P95_MS, ls="--", color="#e76f51", label="latency budget")
ax.set_xlabel("throughput (leaves per second)")
ax.set_ylabel("median latency of a batch (ms)")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3 · Add the wait for a fixed batch to fill
#
# A batch of b does not exist until b requests have arrived. If leaves arrive one by one at
# `rate` per second, the first leaf of a batch waits for b - 1 more, on average
# (b - 1) / rate seconds, and the average leaf about half of that. Its latency is that wait plus
# the batch's own time.
#
# ✏️ **Exercise** · Return the average end-to-end milliseconds of a leaf in a batch of `b`
# at `rate` leaves per second, given the batch's median time.

# %%
def end_to_end_ms(b, rate, batch_ms):
    # BEGIN SOLUTION
    return (b - 1) / (2 * rate) * 1000 + batch_ms
    # END SOLUTION

# %%
try:
    assert abs(end_to_end_ms(1, 10, 5.0) - 5.0) < 1e-9
except NotImplementedError:
    def end_to_end_ms(b, rate, batch_ms):
        return (b - 1) / (2 * rate) * 1000 + batch_ms

table = []
for rate in (2, 200):           # a farm office in the day; the archive re-scoring at night
    for b in SIZES:
        e2e = end_to_end_ms(b, rate, np.median(lat[b]))
        ok = e2e + (np.percentile(lat[b], 95) - np.median(lat[b])) <= BUDGET_P95_MS
        table.append({"rate": rate, "batch": b, "e2e_ms": e2e, "throughput": thr[b], "meets_budget": bool(ok)})
print(f"{'rate/s':>7s} {'batch':>6s} {'avg e2e ms':>11s} {'max leaves/s':>13s} {'budget':>7s}")
for r in table:
    print(f"{r['rate']:7d} {r['batch']:6d} {r['e2e_ms']:11.1f} {r['throughput']:13.0f} {'ok' if r['meets_budget'] else '-':>7s}")
U.save_reference("d3_1_batching", {"latency": {b: U.summarise(lat[b]) for b in SIZES}, "throughput": thr, "table": table})

# %% [markdown]
# **Look at** the two arrival rates. At 2 leaves per second a batch of 8 makes the first leaf
# wait almost two seconds: a fixed batch is useless when requests are rare. At 200 per second
# the wait is short, and batching is how the processor keeps up.

# %% [markdown]
# ## 4 · A dynamic batcher: maximum batch and maximum wait
#
# A fixed batch size waits for its last request however long that takes. Serving systems batch
# the requests already **in flight** instead: a batch starts when `max_batch` requests are
# queued **or** when the oldest has waited `max_wait_ms`, whichever comes first, and never
# before the worker is free. `U.dynamic_batching` simulates one worker with that rule, using
# your measured batch times; `U.arrivals_ms(rate, n)` gives random arrival times.
#
# ✏️ **Exercise** · Write the rule. Return the time (ms) at which the batch that begins with
# queued request `i` starts: not before `free_at`, and at the earlier of the arrival of request
# `i + max_batch - 1` (if it exists) and `arrivals[i] + max_wait_ms`.

# %%
def batch_start(arrivals, i, free_at, max_batch, max_wait_ms):
    # BEGIN SOLUTION
    last = i + max_batch - 1
    full = arrivals[last] if last < len(arrivals) else float("inf")
    return max(free_at, min(full, arrivals[i] + max_wait_ms))
    # END SOLUTION

# %%
# Check, with a safety net: the cells below still run when the exercise is not done yet
try:
    assert batch_start([0.0, 1.0, 2.0], 0, 0.0, 2, 5.0) == 1.0          # the batch fills first
    assert batch_start([0.0, 9.0, 20.0], 0, 0.0, 2, 5.0) == 5.0         # the wait runs out first
    assert batch_start([0.0, 1.0, 2.0], 0, 7.0, 2, 5.0) == 7.0          # the worker is still busy
    rule = batch_start
except NotImplementedError:
    rule = U.batch_start
batch_ms = {b: float(np.median(lat[b])) for b in SIZES}
REGION_RATE = 150
arr = U.arrivals_ms(REGION_RATE, U.pick(6000, 2000))
rows = []
for max_batch in (1, 8, 16):
    for max_wait in (0, 2, 5, 10):
        if max_batch == 1 and max_wait:
            continue
        e2e, batches = U.dynamic_batching(arr, batch_ms, max_batch, max_wait, start=rule)
        rows.append({"max_batch": max_batch, "max_wait_ms": max_wait, "median_ms": float(np.median(e2e)),
                     "p95_ms": float(np.percentile(e2e, 95)), "mean_batch": float(np.mean(batches))})
print(f"regional peak, {REGION_RATE} leaves per second, budget {REGION_BUDGET_P95_MS} ms at p95")
print(f"{'max batch':>9s} {'max wait':>9s} {'median ms':>10s} {'p95 ms':>9s} {'mean batch':>11s}")
for r in rows:
    print(f"{r['max_batch']:9d} {r['max_wait_ms']:9d} {r['median_ms']:10.1f} {r['p95_ms']:9.1f} {r['mean_batch']:11.1f}")
e2e_ref, _ = U.dynamic_batching(arr, batch_ms, 8, 5)
e2e_you, _ = U.dynamic_batching(arr, batch_ms, 8, 5, start=rule)
assert np.allclose(e2e_ref, e2e_you)

# %% [markdown]
# **Look at** the first row. At 150 leaves per second, batch 1 needs more than the worker has:
# each leaf takes about 8 ms, so the worker can finish about 125 a second, the queue grows for
# as long as the peak lasts, and the tail runs into seconds. The dynamic batcher serves the
# same arrivals in batches of a few leaves, so each leaf costs less and the queue stays short.
# The batches stay far below `max_batch`: the batcher takes what is in flight, it does not wait
# for a full batch.

# %% [markdown]
# ## 5 · Settings for the office and for the regional peak
#
# ✏️ **Exercise** · Return the row with the lowest p95 among `rows` that meet `budget_ms` at
# the 95th percentile, or `None` when no row does. Then run the same grid at the office's rate
# of 2 leaves per second.

# %%
def choose_setting(rows, budget_ms):
    # BEGIN SOLUTION
    ok = [r for r in rows if r["p95_ms"] <= budget_ms]
    return min(ok, key=lambda r: r["p95_ms"]) if ok else None
    # END SOLUTION

# %%
try:
    region = choose_setting(rows, REGION_BUDGET_P95_MS)
except NotImplementedError:
    def choose_setting(rows, budget_ms):
        ok = [r for r in rows if r["p95_ms"] <= budget_ms]
        return min(ok, key=lambda r: r["p95_ms"]) if ok else None
    region = choose_setting(rows, REGION_BUDGET_P95_MS)
office_arr = U.arrivals_ms(2, U.pick(2000, 600), seed=1)
office_rows = []
for max_batch, max_wait in ((1, 0), (8, 2), (8, 5), (8, 10)):
    e2e, batches = U.dynamic_batching(office_arr, batch_ms, max_batch, max_wait, start=rule)
    office_rows.append({"max_batch": max_batch, "max_wait_ms": max_wait, "median_ms": float(np.median(e2e)),
                        "p95_ms": float(np.percentile(e2e, 95)), "mean_batch": float(np.mean(batches))})
for r in office_rows:
    print(f"office, 2 leaves/s: max batch {r['max_batch']:2d}, max wait {r['max_wait_ms']:2d} ms -> "
          f"median {r['median_ms']:6.1f} ms, p95 {r['p95_ms']:6.1f} ms, mean batch {r['mean_batch']:.2f}")
office = choose_setting(office_rows, BUDGET_P95_MS)
say = lambda r: (f"max batch {r['max_batch']}, max wait {r['max_wait_ms']} ms (p95 {r['p95_ms']:.1f} ms)"
                 if r else "no setting meets the budget on this machine now")
print(f"regional peak: {say(region)}")
print(f"farm office:   {say(office)}")
if office is None or region is None:
    print("A setting misses its budget here: write down what else was running and the thread count, "
          "then re-run on a quiet machine before you conclude (Lab 1.2's rule).")
U.save_reference("d3_1_batching", {"latency": {b: U.summarise(lat[b]) for b in SIZES}, "throughput": thr,
                                   "fixed_batch": table, "dynamic_region": rows, "dynamic_office": office_rows})

# %% [markdown]
# **Look at** the office rows. At 2 leaves per second a request almost never finds another in
# flight, so the batcher's only effect is the wait: every leaf pays `max_wait_ms` for nothing.
# A dynamic batcher earns its wait only where requests overlap.

# %% [markdown]
# ## ✱ Stretch · A busier season
#
# Run the regional grid again at 300 leaves per second. Which settings still meet the budget,
# and what happens to the mean batch size?

# %% [markdown]
# ## Check yourself
#
# 1. Batch 32 serves more leaves per second than batch 1. Why not use it in the
#    office?
# 2. Why does throughput stop growing after some batch size?
# 3. Why does a dynamic batcher help at the regional peak and only cost time in the office?
#
# <details><summary>Answers</summary>
#
# 1. Leaves arrive one at a time; the first would wait for 31 more, far beyond the budget.
# 2. Once the cores and vector units are busy, more work per call only takes longer.
# 3. At the peak, requests overlap, so a batch of a few leaves forms within the maximum wait and
#    each leaf costs less compute. In the office a leaf rarely finds another in flight, so it
#    only waits for the timer.
# </details>
#
# ## Carry forward
#
# The latency per batch size and both batching tables are in `artifacts/d3_1_batching.json`.
# Lab 4.2 benchmarks batch 1, the office's case.
