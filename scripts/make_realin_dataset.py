"""Copy a D dataset with the real arm's inputs: pad compression 0 (no pad sensor), sushi width 25 mm.
Rewrites observation.state in data/*.parquet; meta (incl. stats.json) is copied unchanged so the
normalisation stays the base model's; videos are symlinked, not copied.
  python scripts/make_realin_dataset.py data/r3_082_D data/r3_082_D_realin
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
shutil.copytree(src / "meta", dst / "meta")
(dst / "videos").symlink_to((src / "videos").resolve())
for f in sorted((src / "data").rglob("*.parquet")):
    t = pq.read_table(f)
    st = np.stack(t.column("observation.state").to_pylist()).astype(np.float32)
    assert st.shape[1] == 30, st.shape          # 7 joints, 8 tracker, 5 opening, 5 pad, 5 width (mm)
    st[:, 20:25], st[:, 25:30] = 0.0, 25.0
    i = t.schema.get_field_index("observation.state")
    col = pa.array(list(st), type=t.schema.field(i).type)
    out = dst / f.relative_to(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t.set_column(i, t.schema.field(i), col), out)
    print(f"{out}: {len(st)} frames")
