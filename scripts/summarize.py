"""Collect results/*/summary.json into one table (markdown + csv)."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
rows = []
for f in sorted(root.glob("*/summary.json")):
    s = json.loads(f.read_text())
    o = s["overall"]
    rows.append([f.parent.name, s["type"], len(s["episodes"]), o["success"], o["crushed"], o["dropped"],
                 o["missed"], o["peak_grip_N"], o["jerk"], o["infer_ms"]])
hdr = ["run", "policy", "n", "success", "crushed", "dropped", "missed", "peak_N", "jerk", "infer_ms"]
lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for r in rows:
    lines.append("| " + " | ".join([r[0], r[1], str(r[2])] + [f"{r[3]:.0%}", f"{r[4]:.0%}", f"{r[5]:.0%}", f"{r[6]:.0%}",
                                                            f"{r[7]:.2f}", f"{r[8]:.0f}", f"{r[9]:.1f}"]) + " |")
md = "\n".join(lines)
print(md)
(root / "summary.md").write_text(md + "\n")
(root / "summary.csv").write_text("\n".join(",".join(map(str, [*hdr])) for _ in [0]) + "\n" +
                                  "\n".join(",".join(map(str, r)) for r in rows) + "\n")
