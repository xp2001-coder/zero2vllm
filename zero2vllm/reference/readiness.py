"""Course entry check. Only label code paths actually exercised."""
from pathlib import Path

from zero2vllm.environment import collect_environment
from zero2vllm.profiles import inspect_profile
from zero2vllm.reference.attention import TinyAttentionLM, generate

PROFILES = {"cuda": "cuda/a100.toml", "maca": "maca/c500.toml"}


def run_lab(route="cpu", tokens=3, inventory=False):
    if route not in ("cpu", *PROFILES):
        raise ValueError("unknown study route")
    if type(tokens) is not int or not 1 <= tokens <= 12:
        raise ValueError("use 1 to 12 output tokens")
    prompt = [1, 2, 3]
    model = TinyAttentionLM()
    full = generate(model, prompt, tokens, use_cache=False)
    cached = generate(model, prompt, tokens, use_cache=True)
    seen = len(prompt) + tokens - 1
    if (full.token_ids != cached.token_ids
            or full.work.projected_token_positions != tokens * len(prompt) + tokens * (tokens-1)//2
            or cached.work.projected_token_positions != seen):
        raise ValueError("inconsistent CPU reference")
    result = {"study_route": route, "cpu": {
        "status": "passed", "model": "TinyAttentionLM(seed=7)", "prompt": prompt,
        "output": cached.token_ids, "full_positions": full.work.projected_token_positions,
        "cached_positions": seen}, "gpu": {"cuda": "not_run", "maca": "not_run"}}
    if route != "cpu":
        path = Path(__file__).resolve().parents[2] / "configs/platforms" / PROFILES[route]
        config = inspect_profile(path)
        result["template"] = {"target": config["target_gpu"],
                              "missing": config["missing_or_unlocked"]}
    if inventory:
        result["environment"] = collect_environment()
    return result
