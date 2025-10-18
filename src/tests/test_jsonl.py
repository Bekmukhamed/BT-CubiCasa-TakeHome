

"""
Example usage:
    pytest -q src/tests --jsonl train.jsonl -k jsonl -s
"""


import os
import sys
import json
import pathlib
import pytest
from json.decoder import JSONDecodeError
from tqdm import tqdm


from .val_jsonschema import jsonschema_validate_sample
from .val_sample import validate_sample


@pytest.mark.jsonl
def test_jsonl_file(jsonl_path, max_errors):
    if not jsonl_path:
        pytest.skip("no --jsonl provided (use: pytest -q src/tests --jsonl out.jsonl -k jsonl)")

    p = pathlib.Path(jsonl_path)
    assert p.exists(), f"File not found: {p}"

    errors = []
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(
            tqdm(f, dynamic_ncols=True, colour="blue", desc="Grading samples"),
            start=1
        ):
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except JSONDecodeError as e:
                # include a short snippet of the failing line
                snippet = (line[:200] + "…") if len(line) > 200 else line
                errors.append((i, [f"JSON decode error at line {i}: {e} | snippet={snippet!r}"]))
            else:
                errs = jsonschema_validate_sample(sample, True) + validate_sample(sample, True)
                if errs:
                    errors.append((i, errs))
            
            if max_errors and len(errors) >= max_errors:
                break

    # Show up to 5 examples in assertion; still print total count
    head = errors[:5]
    msg = f"Found {len(errors)} failing lines"
    if head:
        msg += f"; first examples: {head}"
    assert not errors, msg
    



#