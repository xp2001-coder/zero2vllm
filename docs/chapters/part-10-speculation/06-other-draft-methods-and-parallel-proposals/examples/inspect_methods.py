"""Compare three vLLM registries without importing vLLM or executing its source."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
CONFIG = "vllm/config/speculative.py"
RUNNER = "vllm/v1/worker/gpu/spec_decode/speculator_config.py"
CONVERTERS = "vllm/transformers_utils/configs/speculators/algos.py"


def method_names(module):
    """Expand the nested typing.Literal aliases used by SpeculativeMethod."""
    aliases = {}
    for item in module.body:
        if (isinstance(item, ast.Assign) and len(item.targets) == 1
                and isinstance(item.targets[0], ast.Name)
                and isinstance(item.value, ast.Subscript)
                and isinstance(item.value.value, ast.Name)
                and item.value.value.id == "Literal"):
            name = item.targets[0].id
            args = item.value.slice
            aliases[name] = args.elts if isinstance(args, ast.Tuple) else [args]

    def expand(name, parents):
        if name not in aliases or name in parents:
            raise ValueError(f"missing or recursive Literal alias: {name}")
        for node in aliases[name]:
            if isinstance(node, ast.Name):
                yield from expand(node.id, parents | {name})
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield node.value
            else:
                raise ValueError(f"unexpected Literal entry at line {node.lineno}")

    return sorted(set(expand("SpeculativeMethod", set())))


def runner_configs(module):
    for item in module.body:
        if (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                and item.target.id == "_CONFIG_BY_METHOD" and isinstance(item.value, ast.Dict)):
            configs = {}
            for key, call in zip(item.value.keys, item.value.values, strict=True):
                if not (isinstance(key, ast.Constant) and isinstance(key.value, str)
                        and isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == "_builtin" and len(call.args) == 2
                        and all(isinstance(a, ast.Constant) and isinstance(a.value, str)
                                for a in call.args)):
                    raise ValueError("unexpected entry in _CONFIG_BY_METHOD")
                configs[key.value] = ".".join(arg.value for arg in call.args)
            return configs
    raise ValueError("expected the GPU runner's annotated _CONFIG_BY_METHOD")


def converter_names(module):
    names = []
    for item in module.body:
        if not isinstance(item, ast.FunctionDef):
            continue
        for decorator in item.decorator_list:
            if (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name)
                    and decorator.func.id == "register_speculator"):
                if (len(decorator.args) != 1 or not isinstance(decorator.args[0], ast.Constant)
                        or not isinstance(decorator.args[0].value, str)):
                    raise ValueError("expected a literal checkpoint type")
                names.append(decorator.args[0].value)
    if not names:
        raise ValueError("no speculators checkpoint converters found")
    return sorted(names)


def inspect_sources(source_root=None):
    result = {"sha256_lf": {}}
    if source_root is None:
        result["revision"] = REVISION
    for path, field, inspect in (
        (CONFIG, "method_literals", method_names),
        (RUNNER, "runner_configs", runner_configs),
        (CONVERTERS, "checkpoint_converters", converter_names),
    ):
        if source_root is None:
            url = f"https://raw.githubusercontent.com/vllm-project/vllm/{REVISION}/{path}"
            with urlopen(url, timeout=30) as response:
                data = response.read()
        else:
            data = (source_root / path).read_bytes()
        data = data.replace(b"\r\n", b"\n")
        result["sha256_lf"][path] = hashlib.sha256(data).hexdigest()
        result[field] = inspect(ast.parse(data, filename=path))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fetch", action="store_true", help="read three files at vLLM v0.34.0")
    inputs.add_argument("--source-root", type=Path, help="offline checkout containing vllm/")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect_sources(args.source_root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8", newline="\n")
    columns = ("method_literals", "runner_configs", "checkpoint_converters")
    names = ("mlp_speculator", "medusa", "pard", "draft_model", "eagle3", "dflash",
             "dspark", "speculators", "peagle", "dflash2", "custom_proposer")
    print(f"{'name':18} Literal  runner  converter")
    for name in names:
        marks = ["yes" if name in report[column] else "-" for column in columns]
        print(f"{name:18} {marks[0]:8} {marks[1]:7} {marks[2]}")


if __name__ == "__main__":
    main()
