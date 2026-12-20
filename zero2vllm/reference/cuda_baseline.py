"""A100 baseline: check the declared target separately from the measured path."""
from zero2vllm.profiles import inspect_profile
from zero2vllm.reference.single_device import collect


def run_lab(profile=None, mode="plan", tokens=8, requests=4, concurrency=1, fault="none"):
    if profile:
        name = inspect_profile(profile)["target_gpu"].upper()
        if "A100" not in name or "MIG" in name:
            raise ValueError("expected the full A100 profile")
    return collect("cuda", profile, mode, tokens, requests, concurrency, fault)
