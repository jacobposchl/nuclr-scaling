"""Focused VC tagging validation; leaves the project's tests directory unchanged."""

import argparse
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
from src.datasets.allen_vc_optotagging import (
    genotype_label, load_protocol, select_pulses, unit_qc, measure_responses,
    response_passes, read_spike_tail, process_session, load_label_lookup, join_vc_labels, RemoteNWB,
)


CONFIG = ROOT / 'configs/labeling/allen_vc_optotagging_v1.json'


def fixture(path, genotype='Sst-IRES-Cre/wt;Ai32/wt', durations=None):
    starts = np.arange(1., 11.)
    trains = [starts[:3] + .004, np.linspace(1.002, 1.003, 100), starts + .004]
    with h5py.File(path, 'w') as f:
        f['general/session_id'] = '100'
        f['general/subject/subject_id'] = '200'
        f['general/subject/genotype'] = genotype
        u = f.create_group('units')
        u['id'] = [101, 102, 103]
        u['peak_channel_id'] = [201, 202, 203]
        u['quality'] = np.array(['good', 'good', 'noise'], dtype='S5')
        for name, value in [('isi_violations', .01), ('amplitude_cutoff', .01), ('presence_ratio', .99), ('snr', 2.), ('firing_rate', 1.)]:
            u[name] = np.full(3, value)
        u['spike_times'] = np.concatenate(trains)
        u['spike_times_index'] = np.cumsum([len(s) for s in trains])
        t = f.create_group('processing/optotagging/optogenetic_stimulation')
        for name, values in [('id', np.arange(10)), ('duration', np.full(10, .01) if durations is None else durations),
                             ('level', np.full(10, 2.)), ('start_time', starts)]:
            t[name] = values
    return [dict(session_id='100', unit_id=str(101+i), peak_channel_id=str(201+i), probe_id='300',
                 ecephys_structure_acronym='VISp', session_genotype=genotype) for i in range(3)]


class TaggingChecks(unittest.TestCase):
    def setUp(self):
        self.config = load_protocol(CONFIG)
        self.tag = self.config['tagging']

    def test_genotypes(self):
        for value, label in [('Pvalb-IRES-Cre/wt', 'Pvalb'), ('Sst-IRES-Cre/wt', 'Sst'), ('Vip-IRES-Cre/wt', 'Vip'), ('wt/wt', 'wt')]:
            self.assertEqual(genotype_label(value), label)
        with self.assertRaises(ValueError): genotype_label('unrecognized')
        with self.assertRaises(ValueError): genotype_label('Vip-Sst')

    def test_strongest_intensity_is_selected_within_10ms(self):
        table = dict(duration=[.005, .01, .01, .01], level=[10, 1, 2, 2], start_time=[0, 1, 2, 3])
        np.testing.assert_array_equal(select_pulses(table, self.tag), [2, 3])

    def test_no_short_pulse_fallback(self):
        table = dict(duration=[.005, 1.], level=[2., 2.], start_time=[1., 2.])
        self.assertEqual(len(select_pulses(table, self.tag)), 0)
        self.assertEqual(len(select_pulses(None, self.tag)), 0)

    def test_duplicate_pulses_rejected(self):
        with self.assertRaises(ValueError):
            select_pulses(dict(duration=[.01, .01], level=[1, 1], start_time=[2, 2]), self.tag)

    def test_exact_window_edges(self):
        metrics, baseline, evoked, latency = measure_responses([-.010, -.002, .001, .009], [0.], self.tag)
        np.testing.assert_array_equal(baseline, [1])
        np.testing.assert_array_equal(evoked, [1])
        self.assertEqual(latency[0], 1.)

    def test_two_spikes_in_same_half_millisecond_are_counted(self):
        _, _, evoked, _ = measure_responses([.0011, .0012], [0.], self.tag)
        self.assertEqual(evoked[0], 2)

    def test_reliability_is_per_trial_not_spike_count(self):
        metrics, _, _, _ = measure_responses(np.linspace(.002, .003, 100), np.arange(10.), self.tag)
        self.assertGreater(metrics['evoked_rate'], 50)
        self.assertEqual(metrics['trial_reliability'], .1)
        self.assertFalse(response_passes(metrics, self.tag))

    def test_thirty_percent_passes_below_50hz(self):
        metrics, _, _, _ = measure_responses(np.arange(3.) + .004, np.arange(10.), self.tag)
        self.assertEqual(metrics['evoked_rate'], 37.5)
        self.assertEqual(metrics['trial_reliability'], .3)
        self.assertTrue(response_passes(metrics, self.tag))
        self.assertFalse(response_passes(dict(response_ratio=3., trial_reliability=.3), self.tag))

    def test_no_spikes_or_no_trials(self):
        metrics, _, _, _ = measure_responses([], [0, 1], self.tag)
        self.assertEqual(metrics['trial_reliability'], 0)
        self.assertIsNone(metrics['first_spike_latency_ms'])
        self.assertFalse(response_passes(metrics, self.tag))
        metrics, _, _, _ = measure_responses([], [], self.tag)
        self.assertIsNone(metrics['response_ratio'])
        self.assertFalse(response_passes(metrics, self.tag))

    def test_qc_boundaries_and_missing_quality(self):
        good = dict(quality='good', isi_violations=.1, amplitude_cutoff=.01, presence_ratio=.99, snr=2, firing_rate=1)
        self.assertEqual(unit_qc(good, self.config['unit_qc']), [])
        for key, value in [('quality', 'noise'), ('isi_violations', .5), ('amplitude_cutoff', .1),
                           ('presence_ratio', .95), ('snr', 1), ('firing_rate', .1), ('snr', np.nan)]:
            self.assertIn(key, unit_qc(dict(good, **{key: value}), self.config['unit_qc']))

    def test_bounded_tail_matches_whole_array(self):
        values = np.arange(20000.) / 100
        np.testing.assert_array_equal(read_spike_tail(values, 1000, 19000, 50., 130.), values[(values >= 50.) & (values < 130.)])
        self.assertEqual(len(read_spike_tail(values, 50, 50, 10., 11.)), 0)

    def test_end_to_end_unit_qc_and_timing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'input.nwb'
            inventory = fixture(path)
            with h5py.File(path, 'r') as source:
                rows, report = process_session(source, inventory, self.config, Path(d)/'output')
            self.assertEqual(report['positive'], 1)
            self.assertEqual(rows[0]['optotagged_cell_type'], 'Sst')
            self.assertEqual(rows[1]['optotagged_cell_type'], 'Unlabeled')
            self.assertIn('trial_reliability', rows[1]['rejection_reasons'])
            self.assertFalse(rows[2]['measured'])
            data = np.load(Path(d)/'output/trial_responses.npz')
            np.testing.assert_array_equal(data['measured'], [True, True, False])
            self.assertTrue((data['evoked_counts'][2] == -1).all())

    def test_wildtype_remains_unlabeled_and_is_counted_as_control(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'input.nwb'
            inventory = fixture(path, genotype='wt/wt')
            with h5py.File(path,'r') as source:
                rows, report = process_session(source, inventory, self.config, Path(d)/'output')
            self.assertEqual(report['positive'], 0)
            self.assertEqual(report['wt_response_candidates'], 1)
            self.assertTrue(all(r['optotagged_cell_type']=='Unlabeled' for r in rows))

    def test_diagnostics_preserve_labels_and_reconstruct_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'input.nwb'
            inventory = fixture(path)
            with h5py.File(path,'r') as source:
                expected, _ = process_session(source, inventory, self.config, Path(d)/'without')
                actual, _ = process_session(source, inventory, self.config, Path(d)/'with', diagnostics=True)
            self.assertEqual(expected, actual)
            events = np.load(Path(d)/'with/pulse_spikes.npz')
            responses = np.load(Path(d)/'with/trial_responses.npz')
            for unit in np.flatnonzero(responses['measured']):
                for trial in range(10):
                    times = events['event_time_ms'][(events['event_unit_index']==unit)&(events['event_trial_index']==trial)]
                    self.assertEqual(int(((times>=1)&(times<9)).sum()), responses['evoked_counts'][unit,trial])

    def test_missing_10ms_pulses_produces_no_labels(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'input.nwb'
            inventory = fixture(path, durations=np.full(10, .005))
            with h5py.File(path,'r') as source:
                rows, report = process_session(source, inventory, self.config, Path(d)/'output')
            self.assertEqual(report['selected_trials'], 0)
            self.assertEqual(report['positive'], 0)
            self.assertTrue(all('no_10ms_pulses' in r['rejection_reasons'] for r in rows))

    def test_wrong_unit_identity_fails(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'input.nwb'
            inventory = fixture(path)
            inventory[0]['peak_channel_id']='999'
            with h5py.File(path,'r') as source, self.assertRaises(ValueError):
                process_session(source, inventory, self.config, Path(d)/'output')

    def test_validation_artifact_cannot_supply_production_labels(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'manifest.json').write_text(json.dumps({'recipe':{'operation':'allen_vc_optotagging_v1', 'purpose':'validation'}}))
            with self.assertRaises(ValueError): load_label_lookup(d)

    def test_label_join_checks_identity_and_preserves_other_data(self):
        annotation = dict(probe_id='300', ecephys_structure_acronym='VISp',
                          optotagged_cell_type='Sst', optotagging_cre_positive='True')
        row = dict(dataset_id='allen_visual_coding', session_id='100', unit_id='300/1/101',
                   probe_id='300', brain_region='VISp', cell_type='Unlabeled', split='eval')
        other = dict(dataset_id='allen_visual_behavior', cell_type='Vip')
        with patch('src.datasets.allen_vc_optotagging.load_label_lookup', return_value={('100','101'):annotation}):
            joined=join_vc_labels([row,other], '/tmp/labels')
            self.assertEqual(joined[0]['cell_type'],'Sst')
            self.assertEqual(joined[0]['split'],'eval')
            self.assertEqual(row['cell_type'],'Unlabeled')
            self.assertEqual(joined[1],other)
            with self.assertRaises(ValueError): join_vc_labels([dict(row,probe_id='999')], '/tmp/labels')
            with self.assertRaises(ValueError): join_vc_labels([dict(row,unit_id='999')], '/tmp/labels')

    def test_remote_ranges_cache_and_transfer_limit(self):
        payload = b'a' * 262144 + b'b' * 262144 + b'c' * 262144
        class Response:
            status_code=206
            def __init__(self,start,end):
                self.headers={'Content-Range':f'bytes {start}-{end}/{len(payload)}','ETag':'"fixture"'}
                self.raw=io.BytesIO(payload[start:end+1])
            def raise_for_status(self): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
        class Session:
            def mount(self,*args): pass
            def close(self): pass
            def get(self,url,headers,**kwargs):
                start,end=map(int,headers['Range'].removeprefix('bytes=').split('-'))
                return Response(start,min(end,len(payload)-1))
        with patch('src.datasets.allen_vc_optotagging.requests.Session',Session):
            with RemoteNWB('https://example.com/source',max_bytes=524288,memory_blocks=1) as source:
                source.seek(262140)
                self.assertEqual(source.read(8),b'aaaabbbb')
                self.assertEqual(source.transferred,524288)
                self.assertEqual(len(source.blocks),1)
                source.seek(524288)
                with self.assertRaises(RuntimeError): source.read(1)

    def test_server_ignoring_range_is_rejected_before_body_read(self):
        class Response:
            status_code=200
            headers={}
            def raise_for_status(self): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
        class Session:
            def mount(self,*args): pass
            def close(self): pass
            def get(self,*args,**kwargs): return Response()
        with patch('src.datasets.allen_vc_optotagging.requests.Session',Session):
            with self.assertRaises(RuntimeError): RemoteNWB('https://example.com/source')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--work',type=Path,required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        parser.error('Run in an existing authorized CPU job step')
    from src.artifacts.store import ArtifactStore, file_digest, write_json
    from src.artifacts.tracking import tracked_execution
    args.work.mkdir(parents=True,exist_ok=False)
    with tracked_execution(ArtifactStore(ROOT/'artifacts'),'analysis',
            {'purpose':'validation','operation':'vc_optotagging_validation',
             'protocol_sha256':file_digest(CONFIG), 'validator_sha256':file_digest(__file__),
             'implementation_sha256':file_digest(ROOT/'src/datasets/allen_vc_optotagging.py')},
             name='VC optotagging synthetic validation'):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TaggingChecks))
        write_json(args.work/'validation.json',dict(passed=result.wasSuccessful(), checks=result.testsRun,
                   failures=len(result.failures), errors=len(result.errors)))
        if not result.wasSuccessful(): raise RuntimeError('VC tagging validation failed')


if __name__=='__main__': main()
