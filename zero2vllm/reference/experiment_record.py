"""Small reproducibility exercise: save observations and replay fixed inputs."""
import hashlib
import json
from pathlib import Path
import platform

from zero2vllm.reference.attention import TinyAttentionLM, generate

SOURCE = Path(__file__).with_name("attention.py")
NOTES = """# 复现实验笔记

- 要验证的问题与对照组
- 仓库提交和工作区差异
- 外部源码版本、文件、函数和分支条件
- 前向输入、第一处出现差异的位置
- 保留的原始记录、解释和下一步反例
"""


def observe(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must fit a non-negative 32-bit integer")
    inputs = {"prompt": [1, 2, 3], "seed": seed, "max_tokens": 4}
    model = TinyAttentionLM(seed=seed)
    rows = []
    for use_cache in (False, True):
        out = generate(model, inputs["prompt"], inputs["max_tokens"], use_cache=use_cache)
        rows.append({"cache": use_cache, "tokens": out.token_ids,
                     "positions": out.work.projected_token_positions,
                     "pairs": out.work.attention_score_pairs})
    return inputs, rows


def snapshot(inputs, rows):
    return {"input.json": json.dumps(inputs, sort_keys=True) + "\n",
            "observations.jsonl": "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)}


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def capture(folder, inputs, rows):
    files = snapshot(inputs, rows)
    manifest = {"python": platform.python_version(), "entry": "zero2vllm.reference.attention.generate",
                "source_sha256": fingerprint(SOURCE.read_text("utf-8")),
                "sha256": {key: fingerprint(text) for key, text in files.items()}}
    folder.mkdir(parents=True, exist_ok=False)
    for name, text in {**files, "notes.md": NOTES,
                       "manifest.json": json.dumps(manifest, indent=2) + "\n"}.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")


def audit(folder):
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sha256"), dict):
        raise ValueError("bad manifest")
    raw = {key: (folder / key).read_text("utf-8") for key in ("input.json", "observations.jsonl")}
    data = json.loads(raw["input.json"])
    if not isinstance(data, dict):
        raise ValueError("bad inputs")
    replay = snapshot(*observe(data.get("seed")))
    return {"python_equal": manifest.get("python") == platform.python_version(),
            "source_equal": manifest.get("source_sha256") == fingerprint(SOURCE.read_text("utf-8")),
            "edited": [k for k, v in raw.items() if manifest["sha256"].get(k) != fingerprint(v)],
            "replay_diff": [k for k, v in raw.items() if v != replay[k]]}


def run_lab(seed=7, create=None, check=None):
    if check:
        return audit(check)
    inputs, rows = observe(seed)
    if create:
        capture(create, inputs, rows)
    return {"input": inputs, "rows": rows, "same_tokens": rows[0]["tokens"] == rows[1]["tokens"],
            "saved_positions": rows[0]["positions"] - rows[1]["positions"]}
