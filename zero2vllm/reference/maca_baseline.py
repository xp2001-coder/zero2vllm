"""C500 baseline. A documented pairing is a cross-check, not a device pass."""
import re
import tomllib

from zero2vllm.profiles import inspect_profile
from zero2vllm.reference.single_device import ROOT, collect


def pairing(runtime):
    """Check only the selected v0.22.0 release row, not later deliveries."""
    values = {key: runtime.get(key, "").strip() for key in ("vllm", "vllm_metax", "mcoplib", "maca")}
    result = {"reference": "MetaX v0.22.0", "missing": [k for k, v in values.items() if not v]}
    if result["missing"]:
        return {**result, "decision": "incomplete"}
    if values["vllm"] != values["vllm_metax"]:
        return {**result, "decision": "plugin_mismatch"}
    if values["vllm"] != "0.22.0":
        return {**result, "decision": "review_other_release"}
    if values["mcoplib"] != "0.4.7" or not re.fullmatch(r"(?:maca)?3\.8\.0\.\d+", values["maca"]):
        return {**result, "decision": "check_release_row"}
    return {**result, "decision": "matches_release_row"}


def run_lab(profile=None, mode="plan", tokens=8, requests=4, concurrency=1, fault="none"):
    profile = profile or ROOT / "configs/platforms/maca/c500.toml"
    info = inspect_profile(profile)
    if info["backend"] != "maca" or "C500" not in info["target_gpu"].upper():
        raise ValueError("expected C500 profile")
    review = pairing(tomllib.loads(profile.read_text("utf-8"))["runtime"])
    if mode != "plan" and review["decision"] == "check_release_row":
        raise ValueError("check the selected MetaX release pairing before running")
    report = collect("maca", profile, mode, tokens, requests, concurrency, fault)
    report["release_check"] = review
    if mode == "plan":
        example = {"vllm": "0.22.0", "vllm_metax": "0.22.0",
                   "maca": "3.8.0.1", "mcoplib": "0.4.7"}
        report["pairing_cases"] = {name: pairing({**example, **change})["decision"]
                                   for name, change in {
                                       "example": {}, "wrong_library": {"mcoplib": "0.4.6"},
                                       "different_release": {"vllm": "0.21.0", "vllm_metax": "0.21.0"},
                                       "unknown_patch": {"maca": "3.8.0.x"},
                                   }.items()}
    return report
