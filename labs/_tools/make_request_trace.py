"""Write data/supplied/request_trace.csv, the field app's per-stage trace that Lab 4.4 starts from.

    cd labs && uv run python _tools/make_request_trace.py

400 synthetic requests of one day: an agent photographs a leaf, the field app sends it to the
farm-office laptop, the leaf classifier answers, the laptop writes the record and syncs an audit copy to
head office, then replies. Every value is drawn from a fixed seed (206, 4400); the photo sizes
are the real PNG bytes of held-out leaves 18,000 to 18,399 drawn at 224 pixels, the size the
field app sends today. Stage times in milliseconds; the link speed in kilobits per second.
No real person, farm, network or company is described.
"""
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

import prepare_data as P

N = 400
rng = np.random.default_rng([P.SEED, 4400])


def lognormal(median, sigma, n):
    return median * np.exp(rng.normal(0, sigma, n))


link_kbps = np.clip(lognormal(1600, 0.55, N), 250, 12000)   # the phone's uplink in the field
rtt_ms = lognormal(110, 0.35, N)                              # one network round trip
phone_ms = lognormal(70, 0.20, N)                             # camera photo scaled to 224 px and encoded on the phone
decode_ms = lognormal(9.3, 0.15, N)                           # laptop: decode the 224-px PNG and resize to 64
model_ms = lognormal(1.2, 0.20, N)                            # Classifier 8-bit in ONNX Runtime, batch 1
record_ms = lognormal(5.0, 0.40, N)                           # the farm record in the office database
audit_ms = lognormal(280, 0.60, N)                            # synchronous audit copy to head office

rows = []
for k in range(N):
    leaf = 18_000 + k
    buf = io.BytesIO()
    Image.fromarray(P.render(leaf, 224)).save(buf, format="PNG", compress_level=6)
    rows.append({"request": f"R-{k + 1:04d}", "leaf": leaf, "photo_bytes": len(buf.getvalue()),
                 "link_kbps": round(float(link_kbps[k]), 1), "round_trip_ms": round(float(rtt_ms[k]), 1),
                 "phone_ms": round(float(phone_ms[k]), 1), "decode_resize_ms": round(float(decode_ms[k]), 2),
                 "model_ms": round(float(model_ms[k]), 2), "record_write_ms": round(float(record_ms[k]), 2),
                 "audit_sync_ms": round(float(audit_ms[k]), 1)})

out = Path(__file__).resolve().parents[1] / "data" / "supplied" / "request_trace.csv"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} requests to {out.name}")
