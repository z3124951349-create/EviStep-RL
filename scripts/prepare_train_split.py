"""Create deterministic medium+hard multi-hop training split (excluding trivial 1-hop 'easy' rows)."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    src = Path("data/raw_ms/hotpotqa/train.parquet")
    dst = Path("data/train_multihop.parquet")
    table = pq.read_table(src)
    infos = table["extra_info"].to_pylist()
    keep = [i for i, info in enumerate(infos) if (info or {}).get("level") in {"medium", "hard"}]
    rng = random.Random(2026)
    rng.shuffle(keep)
    sub = table.take(pa.array(keep, type=pa.int64()))
    pq.write_table(sub, dst)
    manifest = {
        "source": str(src),
        "source_rows": table.num_rows,
        "source_sha256": sha256_file(src),
        "multihop_rows": sub.num_rows,
        "multihop_sha256": sha256_file(dst),
        "filter": "level in {'medium', 'hard'}, shuffled with seed=2026",
    }
    Path("data/split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[prepare_train_split]", json.dumps(manifest))


if __name__ == "__main__":
    main()
