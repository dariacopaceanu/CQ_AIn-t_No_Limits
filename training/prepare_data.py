
import argparse
import json
from pathlib import Path

import pandas as pd

from common import parse_instruction

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True, help="folderul '3×3 grid selection'")
p.add_argument("--out_dir", default=".")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--val", type=float, default=0.1)
p.add_argument("--test", type=float, default=0.1)
args = p.parse_args()

rows, skipped = [], 0
for ins in sorted(Path(args.data_dir).rglob("instruction.txt")):
    img = ins.parent / "collage.jpg"
    parsed = parse_instruction(ins.read_text(encoding="utf-8", errors="ignore"))
    if parsed is None or not img.exists():
        skipped += 1
        continue
    obj, pos = parsed
    rows.append({"grid_id": ins.parent.name, "path": str(img), "obiect": obj,
                 "positives": " ".join(map(str, pos)), "n_pos": len(pos)})

df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("Nu am gasit nicio grila. Verifica --data_dir.")

df["split"] = "train"
for obj, g in df.groupby("obiect"):
    g = g.sample(frac=1.0, random_state=args.seed)
    n_test, n_val = int(len(g) * args.test), int(len(g) * args.val)
    df.loc[g.index[:n_test], "split"] = "test"
    df.loc[g.index[n_test:n_test + n_val], "split"] = "val"

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "splits.csv", index=False)
classes = sorted(df["obiect"].unique())
(out / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1), encoding="utf-8")

print(f"Grile: {len(df)} (sarite: {skipped})")
print("\nObiecte:\n", df["obiect"].value_counts().to_string())
print("\nNumar de patrate pozitive per grila (daca e mereu 3, top-3 e alegerea corecta):\n",
      df["n_pos"].value_counts().to_string())
print("\nSplit:\n", df["split"].value_counts().to_string())
