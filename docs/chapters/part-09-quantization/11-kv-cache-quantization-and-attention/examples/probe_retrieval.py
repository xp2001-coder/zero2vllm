"""Prepare fixed token IDs, then replay a small retrieval check on local vLLM."""

import argparse
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import math
from pathlib import Path
from random import Random


HEADER = 'Read the archive and find the single lighthouse access code.\n'
FILLER = 'The orchard receipt lists blue notebooks, pencils, and an empty envelope.\n'
QUESTION = '\nQuestion: What is the lighthouse access code? Reply with only its six digits.\nAnswer:'
STOP = ['\n']


def _post(port, path, body):
    connection = HTTPConnection('127.0.0.1', port, timeout=120)
    try:
        connection.request('POST', path, body=json.dumps(body),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f'{path}: HTTP {response.status}')
        payload = json.load(response)
        if not isinstance(payload, dict):
            raise ValueError(f'{path}: expected a JSON object')
        return payload
    except (HTTPException, OSError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    finally:
        connection.close()


def _token_ids(value, label, *, allow_empty=False):
    if (not isinstance(value, list) or (not value and not allow_empty)
            or any(type(token) is not int or token < 0 for token in value)):
        raise ValueError(f'{label}: expected a list of nonnegative token IDs')
    return value


def _repeat_tokens(filler, length):
    repeats, tail = divmod(length, len(filler))
    return filler * repeats + filler[:tail]


def build_cases(tokenize, lengths, depths, trials, seed):
    """Splice tokenizer-derived segments and keep their exact concatenated IDs."""
    header = _token_ids(tokenize(HEADER), 'header')
    filler = _token_ids(tokenize(FILLER), 'filler')
    question = _token_ids(tokenize(QUESTION), 'question')
    answers = [str(key) for key in Random(seed).sample(range(100000, 1000000), trials)]
    anchors = [_token_ids(tokenize(f'\nThe lighthouse access code is {answer}.\n'), 'anchor')
               for answer in answers]
    cases = []
    for length in lengths:
        for depth_index, depth in enumerate(depths):
            for trial, (answer, anchor) in enumerate(zip(answers, anchors), 1):
                remaining = length - len(header) - len(anchor) - len(question)
                if remaining < 0:
                    raise ValueError(f'Length {length} cannot hold header, anchor and question')
                left = int(depth * remaining)
                tokens = (header + _repeat_tokens(filler, left) + anchor
                          + _repeat_tokens(filler, remaining - left) + question)
                cases.append({
                    'case_id': f'L{length}-d{depth_index + 1}-t{trial}',
                    'length': length,
                    'filler_depth': depth,
                    'anchor_start_token': len(header) + left,
                    'answer': answer,
                    'prompt_ids': tokens,
                })
    return cases


def replay_case(post, model, case, max_tokens, seed, logprobs):
    tokens = _token_ids(case['prompt_ids'], 'fixture prompt')
    if len(tokens) != case['length']:
        raise ValueError('Fixture length and prompt IDs disagree')
    request = {'model': model, 'prompt': tokens, 'max_tokens': max_tokens,
               'temperature': 0, 'seed': seed, 'stop': STOP, 'stream': False,
               'add_special_tokens': False, 'return_token_ids': True}
    if logprobs:
        request['logprobs'] = 1
    result = post('/v1/completions', request)
    choice = result['choices'][0]
    if choice.get('prompt_token_ids') != tokens or result['usage']['prompt_tokens'] != len(tokens):
        raise ValueError('Server did not echo the exact fixture prompt and token count')
    generated = _token_ids(choice.get('token_ids'), 'generated IDs', allow_empty=True)
    answer = choice['text'].strip()
    row = {
        'response_text': choice['text'],
        'completion_tokens': len(generated),
        'first_generated_id': generated[0] if generated else None,
        'exact_match': answer == case['answer'],
        'finish_reason': choice.get('finish_reason'),
    }
    if logprobs:
        values = (choice.get('logprobs') or {}).get('token_logprobs') or []
        first = values[0] if values else None
        row['first_token_logprob'] = (
            first if type(first) in (int, float) and math.isfinite(first) else None
        )
    return row


def _compare(rows, baseline_rows):
    baseline = {row['case_id']: row for row in baseline_rows}
    paired = [(row, baseline[row['case_id']]) for row in rows
              if row['case_id'] in baseline and 'exact_match' in row
              and 'exact_match' in baseline[row['case_id']]]
    first_ids = [(row, other) for row, other in paired
                 if row['first_generated_id'] is not None and other['first_generated_id'] is not None]
    same_first = [(row, other) for row, other in first_ids
                  if row['first_generated_id'] == other['first_generated_id']]
    logprobs = [abs(row['first_token_logprob'] - other['first_token_logprob'])
                for row, other in same_first
                if row.get('first_token_logprob') is not None
                and other.get('first_token_logprob') is not None]
    return {
        'paired_successes': len(paired),
        'baseline_correct': sum(other['exact_match'] for _, other in paired),
        'candidate_correct': sum(row['exact_match'] for row, _ in paired),
        'correct_to_incorrect': sum(other['exact_match'] and not row['exact_match']
                                    for row, other in paired),
        'comparable_first_tokens': len(first_ids),
        'matching_first_tokens': len(same_first),
        'same_first_token_logprob_pairs': len(logprobs),
        'same_first_token_mean_absolute_logprob_delta': (
            math.fsum(logprobs) / len(logprobs) if logprobs else None
        ),
    }


def _write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')
    print(path)


def _prepare(args):
    def tokenize(prompt):
        result = _post(args.port, '/tokenize', {
            'model': args.model, 'prompt': prompt, 'add_special_tokens': False,
        })
        return result.get('tokens')

    cases = build_cases(tokenize, args.lengths, args.depths, args.trials, args.seed)
    _write(args.output, {'schema_version': 1, 'tokenizer_model': args.model,
                         'seed': args.seed, 'cases': cases})
    return 0


def _run(args):
    input_paths = {args.fixture.resolve()}
    if args.baseline is not None:
        input_paths.add(args.baseline.resolve())
    if args.output.resolve() in input_paths:
        raise ValueError('Output must be separate from the fixture and baseline files')
    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    if fixture.get('schema_version') != 1 or not fixture.get('cases'):
        raise ValueError('Expected a version-1 fixture from prepare')
    fixture_sha = sha256(raw).hexdigest()
    settings = {'seed': args.seed, 'max_tokens': args.max_tokens, 'temperature': 0, 'stop': STOP}
    baseline = json.loads(args.baseline.read_text(encoding='utf-8')) if args.baseline else None
    if baseline is not None and (baseline.get('fixture_sha256') != fixture_sha
                                 or baseline.get('generation') != settings):
        raise ValueError('Baseline must use the same fixture, seed and generation length')

    def post(path, body):
        return _post(args.port, path, body)

    rows = []
    for case in fixture['cases']:
        row = {key: case[key] for key in
               ('case_id', 'length', 'filler_depth', 'anchor_start_token', 'answer')}
        try:
            row.update(replay_case(post, args.model, case, args.max_tokens, args.seed, args.logprobs))
        except (ValueError, IndexError, KeyError, TypeError, AttributeError) as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
        rows.append(row)
    successful = [row for row in rows if 'exact_match' in row]
    report = {
        'schema_version': 1,
        'fixture_sha256': fixture_sha,
        'model': args.model,
        'generation': settings,
        'cases': rows,
        'counts': {'planned': len(rows), 'completed': len(successful),
                   'failed': len(rows) - len(successful),
                   'exact_matches': sum(row['exact_match'] for row in successful)},
    }
    if baseline is not None:
        report['paired_comparison'] = _compare(rows, baseline['cases'])
    _write(args.output, report)
    return int(len(successful) != len(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    prepare = actions.add_parser('prepare', help='build a fixture using a local tokenizer endpoint')
    run = actions.add_parser('run', help='replay stored prompt IDs against local vLLM')
    for action in (prepare, run):
        action.add_argument('--port', type=int, default=8000)
        action.add_argument('--model', required=True)
        action.add_argument('--seed', type=int, default=2026)
        action.add_argument('--output', required=True, type=Path)
    prepare.add_argument('--lengths', type=int, nargs='+', default=[1024, 4096])
    prepare.add_argument('--depths', type=float, nargs='+', default=[0.1, 0.5, 0.9])
    prepare.add_argument('--trials', type=int, default=3)
    run.add_argument('--fixture', required=True, type=Path)
    run.add_argument('--max-tokens', type=int, default=16)
    run.add_argument('--logprobs', action='store_true')
    run.add_argument('--baseline', type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 0 <= args.seed < 1 << 63:
        parser.error('Port must be in [1,65535] and seed in [0,2**63)')
    try:
        if args.action == 'prepare':
            if (not 1 <= args.trials <= 900000 or min(args.lengths) <= 0
                    or len(set(args.lengths)) != len(args.lengths)
                    or any(not 0 <= depth <= 1 for depth in args.depths)):
                raise ValueError('Use positive distinct lengths, depths in [0,1], and a positive trial count')
            return _prepare(args)
        if args.max_tokens <= 0:
            raise ValueError('Generation length must be positive')
        return _run(args)
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
