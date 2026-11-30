"""Audit P/D measurement contracts and replay a client concurrency gate."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from scripts.common import ROOT
from zero2vllm.reference.benchmark_protocol import audit_phase, replay_client

LESSON = ROOT / 'docs/chapters/part-13-disaggregation/02-isolated-measurement-and-workload-protocol'
DEFAULT_INPUT = LESSON / 'data/phase-protocol.json'
DEFAULT_OUTPUT = ROOT / '.local/runs/part-13-disaggregation/02-phase-protocol/report.json'


def teaching_cases(base):
    """Mutations are explicit counterexamples, never inferred GPU behavior."""
    cases = {'decode_fake_valid': copy.deepcopy(base)}
    p = copy.deepcopy(base)
    p['phase'] = 'prefill_first_token'
    for r in p['requests']:
        r['requested_output_tokens'] = 1
        r['token_times_ms'] = [r['end_ms']]
        r.pop('decode_evidence')
    cases['prefill_output_one'] = p
    short = copy.deepcopy(base)
    short['requests'][0]['decode_evidence'].update(cached_tokens=16, query_position=16, attention_tokens=17)
    cases['short_context'] = short
    slots = copy.deepcopy(base)
    slots['requests'][0]['decode_evidence']['allocated_slots'] = 1024
    cases['missing_query_slot'] = slots
    tokens = copy.deepcopy(base)
    tokens['requests'][0]['decode_evidence']['new_decode_tokens'] = 4
    cases['double_count_first_token'] = tokens
    eos = copy.deepcopy(base)
    eos['requests'][0]['actual_input_tokens'] = 1023
    cases['tokenizer_length_drift'] = eos
    incomplete = copy.deepcopy(base)
    incomplete['requests'][-1].update(status='incomplete',end_ms=1000,token_times_ms=[750])
    cases['incomplete_retained'] = incomplete
    cache = copy.deepcopy(base)
    cache['identity']['prefix_cache'] = 'enabled'
    cases['warm_cache_in_cold_baseline'] = cache
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='Audit a single protocol JSON instead of the teaching cases')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = args.input or DEFAULT_INPUT
    try:
        if source.resolve() == args.output.resolve():
            raise ValueError('input and output must differ')
        raw = source.read_bytes()
        base = json.loads(raw)
        cases = {'custom': base} if args.input else teaching_cases(base)
        results = {name: audit_phase(run) for name, run in cases.items()}
        report = dict(schema_version=1, input_sha256=hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest(),
            input_sha256_recipe='Input bytes with CRLF normalized to LF.',
            scope='Offline protocol checks; synthetic examples are not measurements or GPU simulations.', results=results)
        if not args.input:
            report['client_replays'] = {str(c): replay_client([300]*5,10,c) for c in (1,2,5)}
            report['saturation_replay'] = replay_client([300]*5,None,2)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    except (ValueError,KeyError,TypeError,OSError) as exc:
        parser.exit(2,f'Invalid protocol: {exc}\n')
    for name, result in results.items():
        codes = [x['code'] for x in result['findings']]
        print(f"{name}: contract_valid={result['contract_valid']}; findings={codes}")
    print(f'Report: {args.output}')
    # Counterexamples are expected in the built-in lesson. Custom input fails
    # automation if the structurally valid log violates its phase contract.
    return 1 if args.input and not results['custom']['contract_valid'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
