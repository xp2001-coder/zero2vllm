"""Offline phase-benchmark protocol auditing and deterministic client replay.

This module neither runs a model nor simulates GPU scheduling. Context/KV fields
are supplied evidence claims: internal consistency is not proof of execution.
"""
import heapq

from zero2vllm.reference.disaggregation import number, positive_int, require, percentiles


def replay_client(service_ms, rate_rps, max_concurrency):
    """FIFO client gate with fixed inter-arrival gaps and supplied service times.

    None means saturation: all requests become eligible at time zero. A service
    time covers dispatch to terminal response, not an individual GPU iteration.
    """
    positive_int(max_concurrency, 'max_concurrency')
    require(isinstance(service_ms, list) and bool(service_ms), 'nonempty service times required')
    if rate_rps is not None:
        number(rate_rps, 'rate_rps')
        require(rate_rps > 0, 'rate_rps must be positive or null for saturation')
    slots = [0.0] * max_concurrency
    rows = []
    for i, duration in enumerate(service_ms):
        number(duration, 'service_ms')
        require(duration > 0, 'service_ms must be positive')
        planned = 0.0 if rate_rps is None else i * 1000 / rate_rps
        sent = max(planned, heapq.heappop(slots))
        end = sent + duration
        heapq.heappush(slots, end)
        rows.append(dict(id=f'r{i+1}', planned_ms=planned, sent_ms=sent,
                         end_ms=end, client_wait_ms=sent-planned))
    return rows


def audit_phase(run):
    """Audit one finite arrival cohort, retaining failures and unsent records.

    Structurally impossible logs raise ValueError. Scientifically mismatched
    context, token accounting, or baseline configuration produce findings, not
    silently filtered rows. All supplied records belong to the planned window.
    """
    require(run.get('schema_version') == 1, 'unsupported schema')
    require(run.get('source_kind') in ('synthetic', 'measured'), 'invalid source_kind')
    require(run.get('clock') == 'client_monotonic_ms', 'single client clock required')
    require(bool(run.get('provenance')), 'provenance required')
    phase = run['phase']
    require(phase in ('prefill_first_token', 'decode_fake', 'decode_real'), 'unknown phase')
    identity = run['identity']
    for key in ('model_revision', 'tokenizer_revision', 'runtime_revision', 'gpu', 'driver',
                'precision', 'parallel_layout', 'graph_mode', 'prefix_cache', 'kv_dtype', 'attention_backend',
                'generation_config', 'dataset_revision'):
        require(key in identity and identity[key] not in ('', None), f'missing identity.{key}')
    config = run['load']
    count = positive_int(config['request_count'], 'request_count')
    concurrency = positive_int(config['max_concurrency'], 'max_concurrency')
    rate = config['request_rate_rps']
    if rate is not None:
        number(rate, 'request_rate_rps')
        require(rate > 0, 'finite request rate must be positive')
    start = number(run['window']['start_ms'], 'start_ms')
    end = number(run['window']['end_ms'], 'end_ms')
    stop = number(run['window']['observation_end_ms'], 'observation_end_ms')
    require(start < end <= stop, 'invalid arrival/observation windows')
    rows = run['requests']
    require(len(rows) == count, 'request count mismatch: keep all offered records')
    ids, events, findings, lags, dispatched_ttft, scheduled_ttft = set(), [], [], [], [], []
    sent_count = completed_window = completed_observation = returned = d_tokens = 0
    d_decode_intervals = 0
    input_work = 0
    statuses = {}

    def issue(code, rid=None):
        findings.append(dict(code=code, request=rid))

    # The supplied examples intentionally target a cold, uncached baseline.
    if identity['prefix_cache'] != 'disabled':
        issue('baseline_prefix_cache_not_disabled')
    for r in rows:
        rid = r['id']
        require(isinstance(rid, str) and rid and rid not in ids, 'duplicate/invalid request id')
        ids.add(rid)
        planned = number(r['planned_ms'], 'planned_ms')
        require(start <= planned < end, f'{rid}: plan outside arrival window')
        positive_int(r['input_tokens'], 'input_tokens')
        positive_int(r['requested_output_tokens'], 'requested_output_tokens')
        status = r['status']
        require(status in ('completed', 'timeout', 'error', 'cancelled', 'rejected', 'incomplete', 'not_sent'),
                'unknown request status')
        statuses[status] = statuses.get(status, 0) + 1
        times = r['token_times_ms']
        require(isinstance(times, list), 'token_times_ms must be a list')
        finish = number(r['end_ms'], 'end_ms')
        require(planned <= finish <= stop, 'end outside observation')
        if r['sent_ms'] is None:
            require(status == 'not_sent' and not times and finish == stop, 'invalid unsent record')
            continue
        require(status != 'not_sent', 'not_sent record cannot have dispatch')
        sent = number(r['sent_ms'], 'sent_ms')
        require(planned <= sent <= finish, 'dispatch must follow plan and precede end')
        require(finish > sent, 'positive dispatch-to-terminal interval required')
        if status == 'incomplete':
            require(finish == stop, 'incomplete must end at cutoff')
        if status == 'rejected':
            require(not times, 'rejected request cannot emit tokens')
        events += [(sent, 1), (finish, -1)]
        sent_count += int(start <= sent < end)
        lags.append(sent-planned)
        previous = sent
        for t in times:
            number(t, 'token time')
            require(previous <= t <= finish, 'token times must be ordered within request')
            previous = t
        require(len(times) <= r['requested_output_tokens'], 'too many returned tokens')
        if times:
            dispatched_ttft.append(times[0]-sent)
            scheduled_ttft.append(times[0]-planned)
        returned += len(times)
        if status == 'completed':
            require(len(times) == r['requested_output_tokens'], 'fixed-output completion mismatch')
            completed_observation += 1
            completed_window += int(start <= finish < end)
            positive_int(r['actual_input_tokens'], 'actual_input_tokens')
            if r['actual_input_tokens'] != r['input_tokens']:
                issue('tokenized_input_length_mismatch', rid)
            if phase == 'prefill_first_token':
                if r['requested_output_tokens'] != 1:
                    issue('prefill_output_not_one', rid)
                input_work += r['actual_input_tokens']
        if phase.startswith('decode') and status == 'completed':
            evidence = r['decode_evidence']
            require(bool(evidence.get('evidence_ref')), 'decode evidence_ref required')
            expected = r['input_tokens']
            for key in ('cached_tokens', 'query_position', 'attention_tokens', 'allocated_slots',
                        'supplied_output_tokens', 'new_decode_tokens'):
                require(type(evidence[key]) is int and evidence[key] >= 0, f'invalid decode evidence: {key}')
            # Explicit one-query full-attention teaching contract: prefix S,
            # next query at position S, attention span S+1. Not MLA/Mamba/CP.
            if evidence['cached_tokens'] != expected or evidence['query_position'] != expected or evidence['attention_tokens'] != expected+1:
                issue('decode_context_mismatch', rid)
            if evidence['allocated_slots'] < expected+1:
                issue('insufficient_first_step_kv_slots', rid)
            supplied, generated = evidence['supplied_output_tokens'], evidence['new_decode_tokens']
            if supplied not in (0, 1) or generated < 1 or supplied + generated != len(times):
                issue('decode_token_accounting_mismatch', rid)
            d_tokens += generated
            d_decode_intervals += generated-1
    active = peak = 0
    for _, change in sorted(events):  # terminal events release slots before same-time sends
        active += change
        peak = max(peak, active)
    if peak > concurrency:
        issue('client_concurrency_exceeded')
    if not completed_observation:
        issue('no_completed_requests')
    duration = (end-start)/1000
    observation = (stop-start)/1000
    return dict(source_kind=run['source_kind'], phase=phase, contract_valid=not findings,
        findings=findings, requested_rate_rps=rate, offered=count,
        planned_window_rps=count/duration, sent_window_rps=sent_count/duration,
        completed_window_rps=completed_window/duration,
        completed_observation_rps=completed_observation/observation,
        arrival_window_seconds=duration, observation_seconds=observation,
        status_counts=statuses, peak_client_inflight=peak, client_wait_ms=percentiles(lags),
        dispatch_relative_first_token_ms=percentiles(dispatched_ttft),
        schedule_relative_first_token_ms=percentiles(scheduled_ttft),
        first_token_population='All dispatched requests with at least one observed token, including partial/failed requests.',
        returned_tokens_observation=returned,
        completed_prefill_input_tokens=input_work if phase == 'prefill_first_token' else None,
        completed_new_decode_tokens=d_tokens if phase.startswith('decode') else None,
        completed_decode_to_decode_intervals=d_decode_intervals if phase.startswith('decode') else None,
        scope='Declared fixed-length cold-baseline contract only. No SLO-capacity, quality, network or runtime-execution certification.',
        warnings=['Finite arrival cohort; window and drained rates are different quantities.',
                  'Fake decode timings exclude real prefill/KV transfer and cannot measure user TTFT.' if phase == 'decode_fake'
                  else 'Stage measurements are not complete PD serving measurements.'])
