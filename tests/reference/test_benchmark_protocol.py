import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.experiments.lesson1302 import DEFAULT_INPUT, teaching_cases
from zero2vllm.reference.benchmark_protocol import audit_phase, replay_client


class PhaseProtocolTests(unittest.TestCase):
    def setUp(self):
        self.base = json.loads(DEFAULT_INPUT.read_text(encoding='utf-8'))

    def test_gate_replay_hand_calculation(self):
        rows = replay_client([300]*5,10,2)
        self.assertEqual([r['sent_ms'] for r in rows],[0,100,300,400,600])
        self.assertEqual([r['end_ms'] for r in rows],[300,400,600,700,900])

    def test_concurrency_and_saturation_have_distinct_arrivals(self):
        self.assertEqual([r['sent_ms'] for r in replay_client([300]*5,10,1)],[0,300,600,900,1200])
        self.assertEqual([r['sent_ms'] for r in replay_client([300]*5,10,5)],[0,100,200,300,400])
        rows=replay_client([300]*5,None,2)
        self.assertEqual([r['planned_ms'] for r in rows],[0]*5)
        self.assertEqual([r['sent_ms'] for r in rows],[0,0,300,300,600])

    def test_rates_use_declared_windows(self):
        report=audit_phase(self.base)
        self.assertEqual([report[k] for k in ('requested_rate_rps','planned_window_rps','sent_window_rps','completed_window_rps','completed_observation_rps')],[10,10,8,4,5])
        self.assertEqual(report['peak_client_inflight'],2)

    def test_client_wait_is_not_hidden_in_dispatch_ttft(self):
        report=audit_phase(self.base)
        self.assertEqual(report['client_wait_ms']['p95'],200)
        self.assertEqual(report['dispatch_relative_first_token_ms']['p95'],150)
        self.assertEqual(report['schedule_relative_first_token_ms']['p95'],350)

    def test_count_supplied_and_generated_tokens_separately(self):
        report=audit_phase(self.base)
        self.assertEqual(report['returned_tokens_observation'],20)
        self.assertEqual(report['completed_new_decode_tokens'],15)
        self.assertEqual(report['completed_decode_to_decode_intervals'],10)

    def test_prefill_includes_one_output(self):
        report=audit_phase(teaching_cases(self.base)['prefill_output_one'])
        self.assertTrue(report['contract_valid'])
        self.assertEqual(report['completed_prefill_input_tokens'],5120)
        self.assertEqual(report['returned_tokens_observation'],5)
        self.assertIsNone(report['completed_new_decode_tokens'])

    def test_each_counterexample_has_expected_findings(self):
        expected={'short_context':'decode_context_mismatch','missing_query_slot':'insufficient_first_step_kv_slots',
                  'double_count_first_token':'decode_token_accounting_mismatch','tokenizer_length_drift':'tokenized_input_length_mismatch',
                  'warm_cache_in_cold_baseline':'baseline_prefix_cache_not_disabled'}
        cases=teaching_cases(self.base)
        for name,code in expected.items():
            with self.subTest(name=name):
                report=audit_phase(cases[name])
                self.assertFalse(report['contract_valid'])
                self.assertEqual([x['code'] for x in report['findings']],[code])

    def test_incomplete_retained_and_excluded_from_completed_counts(self):
        report=audit_phase(teaching_cases(self.base)['incomplete_retained'])
        self.assertEqual(report['offered'],5)
        self.assertEqual(report['status_counts'],{'completed':4,'incomplete':1})
        self.assertEqual(report['completed_observation_rps'],4)
        self.assertEqual(report['returned_tokens_observation'],17)

    def test_unsent_record_is_explicit(self):
        self.base['requests'][-1].update(sent_ms=None,status='not_sent',token_times_ms=[],end_ms=1000)
        report=audit_phase(self.base)
        self.assertEqual(report['status_counts']['not_sent'],1)
        self.assertEqual(report['completed_observation_rps'],4)

    def test_missing_record_is_rejected(self):
        self.base['requests'].pop()
        with self.assertRaisesRegex(ValueError,'count mismatch'): audit_phase(self.base)

    def test_duplicate_ids_rejected(self):
        self.base['requests'][1]['id']='r1'
        with self.assertRaisesRegex(ValueError,'duplicate'): audit_phase(self.base)

    def test_bad_order_and_late_tokens_rejected(self):
        for values in ([150,100,250,300],[150,200,250,301]):
            self.base['requests'][0]['token_times_ms']=values
            with self.subTest(values=values),self.assertRaisesRegex(ValueError,'ordered'): audit_phase(self.base)

    def test_empty_and_negative_windows_rejected(self):
        for end,stop in ((0,1000),(500,400),(-1,1000)):
            self.base['window'].update(end_ms=end,observation_end_ms=stop)
            with self.subTest(end=end),self.assertRaises(ValueError): audit_phase(self.base)

    def test_measurement_end_is_exclusive(self):
        self.base['window']['end_ms']=600
        self.assertEqual(audit_phase(self.base)['sent_window_rps'],4/0.6)
        self.assertEqual(audit_phase(self.base)['completed_window_rps'],2/0.6)

    def test_observation_end_includes_terminal_event(self):
        self.base['window']['observation_end_ms']=900
        self.assertEqual(audit_phase(self.base)['completed_observation_rps'],5/0.9)

    def test_concurrency_violation_reported(self):
        self.base['load']['max_concurrency']=1
        self.assertIn('client_concurrency_exceeded',[x['code'] for x in audit_phase(self.base)['findings']])

    def test_nan_and_bool_rates_rejected(self):
        for value in (float('nan'),float('inf'),True,0,-1):
            self.base['load']['request_rate_rps']=value
            with self.subTest(value=value),self.assertRaises(ValueError): audit_phase(self.base)

    def test_invalid_replay_arguments(self):
        for services,rate,c in (([],10,2),([0],10,2),([-1],10,2),([300],0,2),([300],10,0),([300],10,True)):
            with self.subTest(services=services,rate=rate,c=c),self.assertRaises(ValueError): replay_client(services,rate,c)

    def test_fixed_output_length_mismatch(self):
        self.base['requests'][0]['token_times_ms'].pop()
        with self.assertRaisesRegex(ValueError,'completion mismatch'): audit_phase(self.base)

    def test_no_completed_requests_is_not_a_valid_capacity_point(self):
        for r in self.base['requests']:
            r.update(status='error',token_times_ms=[])
        report=audit_phase(self.base)
        self.assertFalse(report['contract_valid'])
        self.assertEqual(report['completed_observation_rps'],0)
        self.assertIsNone(report['dispatch_relative_first_token_ms']['p95'])

    def test_prefill_multiple_outputs_flagged(self):
        self.base['phase']='prefill_first_token'
        self.assertEqual(len(audit_phase(self.base)['findings']),5)

    def test_evidence_and_identity_are_required(self):
        for edit in ('identity','evidence'):
            doc=copy.deepcopy(self.base)
            if edit=='identity': doc['identity']['model_revision']=''
            else: doc['requests'][0]['decode_evidence']['evidence_ref']=''
            with self.subTest(edit=edit),self.assertRaises(ValueError): audit_phase(doc)

    def test_inputs_remain_unchanged(self):
        before=copy.deepcopy(self.base)
        teaching_cases(self.base); audit_phase(self.base)
        self.assertEqual(before,self.base)

    def test_cli_valid_and_findings_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'out.json'; source=Path(tmp)/'in.json'
            command=[sys.executable,'-m','scripts.experiments.lesson1302','--output',str(output)]
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(len(json.loads(output.read_text(encoding='utf-8'))['results']),8)
            source.write_text(json.dumps(teaching_cases(self.base)['short_context']),encoding='utf-8')
            result=subprocess.run(command+['--input',str(source)],capture_output=True,text=True)
            self.assertEqual(result.returncode,1,result.stderr)
            source.write_text('{}',encoding='utf-8')
            result=subprocess.run(command+['--input',str(source)],capture_output=True,text=True)
            self.assertEqual(result.returncode,2)


if __name__=='__main__': unittest.main()
