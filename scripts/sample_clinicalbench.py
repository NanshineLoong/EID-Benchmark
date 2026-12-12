#!/usr/bin/env python3
"""Rebuild the 200-entry ClinicalBench subset of EviMed-1K.

Reads the English ClinicalBench file (``data_en.json``, obtained from
https://github.com/WeixiangYAN/ClinicalLab) and writes the sampled cases as JSONL.
This is the sampling procedure used for the paper (seed 2025):

* cases are grouped by ``principal_diagnosis`` and the diagnoses are bucketed by
  frequency (1, 2-9, >=10 cases);
* one case is drawn for each sampled diagnosis, which covers all 151 diagnoses;
* the remaining slots are filled from the >=10 bucket, drawing with replacement.

Because of the last step, 8 cases appear twice: the subset has 200 entries but
192 unique cases. The paper results are computed over all 200 entries.
``data/clinicalbench_case_ids.csv`` lists the expected output; ClinicalBench copies
are watermarked per recipient, so selecting by ``clinical_case_uid`` is the most
robust way to rebuild the subset.

Next step (atomic evidence), as in the paper:
    eid-segment --dataset data/clinicalbench_sampled.jsonl \\
        --fields clinical_case_summary --model gpt-5-mini --max-items 200 \\
        --out data/clinicalbench_segmented.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

SEED = 2025
TARGET_TOTAL = 200


def load_clinicalbench(path: Path) -> list[dict[str, Any]]:
    """Load data_en.json, tolerating the invalid ``\\%`` / ``\\#`` escapes it contains."""
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(re.sub(r"\\([%#])", r"\1", text))


def sample(data: list[dict[str, Any]], target_total: int = TARGET_TOTAL) -> list[dict[str, Any]]:
    """Frequency-stratified sampling by principal_diagnosis (seeded, deterministic)."""
    random.seed(SEED)

    diag_to_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in data:
        diag = item.get("principal_diagnosis")
        if diag:
            diag_to_items[diag].append(item)

    freq_to_diags: dict[int, list[str]] = defaultdict(list)
    for diag, items in diag_to_items.items():
        freq_to_diags[len(items)].append(diag)

    freq_1 = freq_to_diags.get(1, [])
    freq_2_9 = [d for f in range(2, 10) for d in freq_to_diags.get(f, [])]
    freq_10plus = [d for f in sorted(freq_to_diags) if f >= 10 for d in freq_to_diags[f]]

    total = len(freq_1) + len(freq_2_9) + len(freq_10plus)
    if total == 0:
        return []
    count_1 = min(len(freq_1), max(1, int(target_total * len(freq_1) / total))) if freq_1 else 0
    count_2_9 = (
        min(len(freq_2_9), max(1, int(target_total * len(freq_2_9) / total))) if freq_2_9 else 0
    )
    count_10plus = target_total - count_1 - count_2_9

    sampled: list[dict[str, Any]] = []
    if count_1 > 0 and freq_1:
        for diag in random.sample(freq_1, min(count_1, len(freq_1))):
            sampled.append(diag_to_items[diag][0])
    if count_2_9 > 0 and freq_2_9:
        for diag in random.sample(freq_2_9, min(count_2_9, len(freq_2_9))):
            sampled.append(random.choice(diag_to_items[diag]))
    if count_10plus > 0 and freq_10plus:
        if count_10plus > len(freq_10plus):
            for diag in freq_10plus:
                sampled.append(random.choice(diag_to_items[diag]))
            for _ in range(count_10plus - len(freq_10plus)):
                diag = random.choice(freq_10plus)
                sampled.append(random.choice(diag_to_items[diag]))
        else:
            for diag in random.sample(freq_10plus, count_10plus):
                sampled.append(random.choice(diag_to_items[diag]))
    return sampled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/ClinicalBench/data_en.json", help="Path to data_en.json")
    ap.add_argument("--output", default="data/clinicalbench_sampled.jsonl", help="Output JSONL path")
    args = ap.parse_args()

    data = load_clinicalbench(Path(args.input))
    sampled = sample(data)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for item in sampled:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    uids = [item.get("clinical_case_uid") for item in sampled]
    print(
        f"Loaded {len(data)} cases; wrote {len(sampled)} entries "
        f"({len(set(uids))} unique cases, "
        f"{len({i.get('principal_diagnosis') for i in sampled})} diagnoses) to {out}"
    )


if __name__ == "__main__":
    main()
