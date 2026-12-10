"""Explicit VC optotagging annotations from original NWB spikes.

Never edits source data, existing labels, or animal splits. Temporal windows are
left-closed/right-open; rates count spikes directly, without PSTH bin rounding.
"""

from collections import OrderedDict, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re

import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.artifacts.store import ArtifactStore, file_digest


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def genotype_label(genotype):
    value = text(genotype).lower()
    labels = [label for token, label in [('pvalb', 'Pvalb'), ('sst', 'Sst'), ('vip', 'Vip')]
              if token in value]
    if len(labels) == 1:
        return labels[0]
    if not labels and value in {'wt', 'wt/wt', 'c57bl/6j'}:
        return 'wt'
    raise ValueError(f'Unsupported or ambiguous genotype: {genotype!r}')


def load_protocol(path):
    config = json.loads(Path(path).read_text())
    if set(config) != {'schema_version', 'protocol', 'unit_qc', 'tagging', 'cohort_reporting'}:
        raise ValueError('Unexpected protocol keys')
    if config['schema_version'] != 1 or config['protocol'] != 'allen_vc_optotagging_v1':
        raise ValueError('Unsupported optotagging protocol')
    qc, tag = config['unit_qc'], config['tagging']
    if set(qc) != {'quality', 'isi_violations_max', 'amplitude_cutoff_max', 'presence_ratio_min', 'snr_min', 'firing_rate_min_hz'}:
        raise ValueError('Unexpected unit-QC keys')
    expected = {'pulse_duration_s', 'pulse_duration_tolerance_s', 'intensity', 'baseline_window_s',
                'response_window_s', 'ratio_pseudocount_hz', 'response_ratio_min', 'trial_reliability_min'}
    if set(tag) != expected or tag['intensity'] != 'highest_among_10ms_pulses_per_session':
        raise ValueError('Unsupported tagging configuration')
    if tag['pulse_duration_s'] != .01 or not 0 < tag['pulse_duration_tolerance_s'] <= .0001:
        raise ValueError('This protocol uses 10 ms pulses only')
    for name in ['baseline_window_s', 'response_window_s']:
        bounds = np.asarray(tag[name], dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError(f'Invalid {name}')
    if tag['baseline_window_s'][1] > 0 or not (0 < tag['response_window_s'][0] < tag['response_window_s'][1] < .01):
        raise ValueError('Response window must exclude pulse edges; baseline must precede onset')
    if not (0 < tag['trial_reliability_min'] <= 1) or tag['response_ratio_min'] <= 0 or tag['ratio_pseudocount_hz'] <= 0:
        raise ValueError('Invalid response thresholds')
    for key, value in qc.items():
        if key != 'quality' and (not np.isfinite(value) or value < 0):
            raise ValueError(f'Invalid QC threshold {key}')
    return config


def select_pulses(table, tagging):
    """Select intensity AFTER restricting to 10 ms pulses."""
    if table is None:
        return np.empty(0, dtype=int)
    duration, level, starts = (np.asarray(table[key], dtype=float) for key in ['duration', 'level', 'start_time'])
    if not (duration.ndim == 1 and duration.shape == level.shape == starts.shape):
        raise ValueError('Inconsistent pulse-table arrays')
    candidates = np.isfinite(duration) & np.isclose(duration, tagging['pulse_duration_s'], rtol=0,
                                                   atol=tagging['pulse_duration_tolerance_s'])
    if not candidates.any():
        return np.empty(0, dtype=int)
    if not np.isfinite(level[candidates]).all() or not np.isfinite(starts[candidates]).all():
        raise ValueError('Nonfinite 10 ms pulse intensity or timestamp')
    chosen = np.flatnonzero(candidates & np.isclose(level, level[candidates].max(), rtol=1e-7, atol=1e-9))
    chosen = chosen[np.argsort(starts[chosen], kind='stable')]
    if np.any(np.diff(starts[chosen]) <= tagging['pulse_duration_s']):
        raise ValueError('Selected pulses overlap or have duplicate onsets')
    return chosen


def unit_qc(metrics, config):
    failures = []
    if text(metrics['quality']) != config['quality']:
        failures.append('quality')
    for column, bound, relation in [
        ('isi_violations', 'isi_violations_max', 'lt'), ('amplitude_cutoff', 'amplitude_cutoff_max', 'lt'),
        ('presence_ratio', 'presence_ratio_min', 'gt'), ('snr', 'snr_min', 'gt'),
        ('firing_rate', 'firing_rate_min_hz', 'gt'),
    ]:
        value = float(metrics[column])
        passed = np.isfinite(value) and (value < config[bound] if relation == 'lt' else value > config[bound])
        if not passed:
            failures.append(column)
    return failures


def measure_responses(spikes, starts, tagging):
    spikes, starts = np.asarray(spikes, dtype=float), np.asarray(starts, dtype=float)
    if spikes.ndim != 1 or not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
        raise ValueError('Expected finite, sorted unit spike times')
    if starts.ndim != 1 or not np.isfinite(starts).all():
        raise ValueError('Invalid trial starts')
    counts = []
    for lo, hi in [tagging['baseline_window_s'], tagging['response_window_s']]:
        first = np.searchsorted(spikes, starts + lo, side='left')
        last = np.searchsorted(spikes, starts + hi, side='left')
        counts.append((last - first).astype(np.int32))
    baseline, evoked = counts
    first_latency = np.full(len(starts), np.nan)
    responding = evoked > 0
    if responding.any():
        first_latency[responding] = (spikes[first[responding]] - starts[responding]) * 1000
    metrics = {'baseline_rate': None, 'evoked_rate': None, 'response_ratio': None,
               'trial_reliability': None, 'first_spike_latency_ms': None}
    if len(starts):
        base_rate = baseline.mean() / np.diff(tagging['baseline_window_s'])[0]
        evoked_rate = evoked.mean() / np.diff(tagging['response_window_s'])[0]
        metrics.update(baseline_rate=float(base_rate), evoked_rate=float(evoked_rate),
                       response_ratio=float(evoked_rate / (base_rate + tagging['ratio_pseudocount_hz'])),
                       trial_reliability=float(responding.mean()),
                       first_spike_latency_ms=float(first_latency[responding].mean()) if responding.any() else None)
    return metrics, baseline, evoked, first_latency


def response_passes(metrics, tagging):
    ratio, reliability = metrics['response_ratio'], metrics['trial_reliability']
    return (ratio is not None and reliability is not None and np.isfinite([ratio, reliability]).all()
            and ratio > tagging['response_ratio_min'] and reliability >= tagging['trial_reliability_min'])


class RemoteNWB(io.RawIOBase):
    """Bounded HTTP range access with a bounded memory cache and byte hashes.

    Requests that ignore Range fail before reading the response body. The limit
    counts actual transfer, including re-fetches after eviction. No full mirror.
    """
    def __init__(self, url, max_bytes=1024 * 1024 * 1024, memory_blocks=256):
        super().__init__()
        if not url.startswith('https://') or max_bytes < 262144 or memory_blocks < 1:
            raise ValueError('Require HTTPS, a positive transfer budget, and a memory cache')
        self.url, self.max_bytes, self.memory_blocks = url, max_bytes, memory_blocks
        self.block_size, self.position, self.transferred, self.size = 262144, 0, 0, None
        self.blocks, self.hashes, self.etag = OrderedDict(), {}, None
        self.http = requests.Session()
        self.http.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=.5, status_forcelist=[429, 500, 502, 503, 504])))
        try:
            self._block(0)
        except BaseException:
            self.http.close()
            raise

    def _block(self, index):
        if index in self.blocks:
            self.blocks.move_to_end(index)
            return self.blocks[index]
        start = index * self.block_size
        end = min(start + self.block_size, self.size) - 1 if self.size is not None else start + self.block_size - 1
        if self.transferred + end - start + 1 > self.max_bytes:
            raise RuntimeError('NWB transfer budget exceeded; supply a local NWB or explicitly raise --max-remote-mib')
        headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
        if self.etag:
            headers['If-Match'] = self.etag
        with self.http.get(self.url, headers=headers, timeout=30, stream=True) as response:
            response.raise_for_status()
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            if response.status_code != 206 or not match or int(match[1]) != start:
                raise RuntimeError('Source server did not honor the bounded byte-range request')
            size = int(match[3])
            if self.size is not None and size != self.size:
                raise ValueError('Remote source changed size during processing')
            self.size = size
            end = min(end, size - 1)
            if int(match[2]) != end:
                raise ValueError('Unexpected byte-range end')
            etag = response.headers.get('ETag')
            if self.etag and etag and self.etag != etag:
                raise ValueError('Remote source changed ETag during processing')
            self.etag = etag or self.etag
            data = response.raw.read(end - start + 1)
        if len(data) != end - start + 1:
            raise RuntimeError('Truncated NWB byte range')
        checksum = hashlib.sha256(data).hexdigest()
        if index in self.hashes and self.hashes[index] != checksum:
            raise ValueError('Remote source bytes changed during processing')
        self.hashes[index] = checksum
        self.transferred += len(data)
        self.blocks[index] = data
        while len(self.blocks) > self.memory_blocks:
            self.blocks.popitem(last=False)
        return data

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError('Invalid seek mode')
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if position < 0:
            raise ValueError('Negative seek position')
        self.position = position
        return position

    def readinto(self, target):
        count = max(0, min(len(target), self.size - self.position))
        done = 0
        while done < count:
            index, offset = divmod(self.position, self.block_size)
            block = self._block(index)
            n = min(count - done, len(block) - offset)
            target[done:done + n] = block[offset:offset + n]
            self.position += n
            done += n
        return done

    def provenance(self):
        return {'url': self.url, 'source_bytes': self.size, 'transferred_bytes': self.transferred,
                'etag': self.etag, 'block_size': self.block_size,
                'consumed_block_sha256': {str(k): v for k, v in sorted(self.hashes.items())}}

    def close(self):
        self.http.close()
        super().close()


def read_spike_tail(dataset, unit_start, unit_end, lower, upper):
    """Optotagging is at the recording end: expand a tail, not the full session."""
    count = unit_end - unit_start
    width = min(count, 1024)
    while width:
        values = dataset[unit_end - width:unit_end]
        if width == count or values[0] < lower:
            return values[(values >= lower) & (values < upper)]
        width = min(count, width * 4)
    return np.empty(0, dtype=float)


def load_inventory(path):
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    required = {'session_id', 'unit_id', 'probe_id', 'peak_channel_id', 'ecephys_structure_acronym', 'session_genotype'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('VC inventory is missing required identity fields')
    seen, sessions = set(), defaultdict(list)
    for row in rows:
        key = (row['session_id'], row['unit_id'])
        if key in seen or not all(x.isdigit() for x in key):
            raise ValueError('Duplicate or invalid VC unit identity')
        seen.add(key)
        sessions[row['session_id']].append(row)
    return sessions


def process_session(source, inventory, config, output, *, diagnostics=False):
    """Measure QC-passing source-retained units; preserve rejected units as rows."""
    sid = text(source['general/session_id'][()])
    subject = text(source['general/subject/subject_id'][()])
    genotype = text(source['general/subject/genotype'][()])
    label = genotype_label(genotype)
    if not inventory or any(row['session_id'] != sid or genotype_label(row['session_genotype']) != label for row in inventory):
        raise ValueError('Inventory session/genotype does not match the raw NWB')
    cohort = 'published_heldout16' if sid in config['cohort_reporting']['heldout_sessions'] else 'published_pretrain42'
    key = 'processing/optotagging/optogenetic_stimulation'
    pulse_table = None if key not in source else {k: source[key][k][:] for k in ['id', 'duration', 'level', 'start_time']}
    selected = select_pulses(pulse_table, config['tagging'])
    starts = pulse_table['start_time'][selected] if len(selected) else np.empty(0)
    trial_rows = [] if pulse_table is None else [dict(trial_id=int(pulse_table['id'][i]),
        start_time=float(pulse_table['start_time'][i]), duration_s=float(pulse_table['duration'][i]),
        intensity=float(pulse_table['level'][i])) for i in selected]
    units = source['units']
    raw_ids = units['id'][:]
    if len(set(raw_ids)) != len(raw_ids):
        raise ValueError('Duplicate raw NWB unit IDs')
    lookup = {str(uid): i for i, uid in enumerate(raw_ids)}
    columns = ['quality', 'isi_violations', 'amplitude_cutoff', 'presence_ratio', 'snr', 'firing_rate', 'peak_channel_id']
    metadata = {name: units[name][:] for name in columns}
    ends = units['spike_times_index'][:]
    if len(ends) != len(raw_ids) or np.any(np.diff(ends.astype(np.int64)) < 0) or (len(ends) and ends[-1] != len(units['spike_times'])):
        raise ValueError('Invalid unit spike offsets')
    baseline = np.full((len(inventory), len(starts)), -1, dtype=np.int32)
    evoked = baseline.copy()
    latency = np.full(baseline.shape, np.nan)
    measured = np.zeros(len(inventory), dtype=bool)
    event_unit, event_trial, event_time = [], [], []
    rows = []
    for j, annotation in enumerate(inventory):
        uid = annotation['unit_id']
        if uid not in lookup:
            raise ValueError(f'Inventory unit absent from raw NWB: {sid}/{uid}')
        i = lookup[uid]
        if int(annotation['peak_channel_id']) != metadata['peak_channel_id'][i]:
            raise ValueError(f'Peak-channel identity mismatch for {sid}/{uid}')
        metrics = {name: metadata[name][i] for name in columns}
        qc_failures = unit_qc(metrics, config['unit_qc'])
        response = {name: None for name in ['baseline_rate', 'evoked_rate', 'response_ratio', 'trial_reliability', 'first_spike_latency_ms']}
        reasons = ['unit_qc:' + name for name in qc_failures]
        if not len(starts):
            reasons.append('no_10ms_pulses')
        elif not qc_failures:
            lower = config['tagging']['baseline_window_s'][0]
            upper = config['tagging']['response_window_s'][1]
            if diagnostics:
                lower, upper = min(lower, -.02), max(upper, .03)
            spikes = read_spike_tail(units['spike_times'], int(ends[i-1]) if i else 0, int(ends[i]),
                                    starts[0] + lower, starts[-1] + upper)
            response, baseline[j], evoked[j], latency[j] = measure_responses(spikes, starts, config['tagging'])
            measured[j] = True
            if diagnostics:
                for trial, onset in enumerate(starts):
                    left, right = np.searchsorted(spikes, [onset - .02, onset + .03], side='left')
                    relative = (spikes[left:right] - onset) * 1000
                    event_time.extend(relative)
                    event_unit.extend([j] * len(relative))
                    event_trial.extend([trial] * len(relative))
            if response['response_ratio'] <= config['tagging']['response_ratio_min']:
                reasons.append('response_ratio')
            if response['trial_reliability'] < config['tagging']['trial_reliability_min']:
                reasons.append('trial_reliability')
        passes = bool(not qc_failures and response_passes(response, config['tagging']))
        positive = passes and label != 'wt'
        if label == 'wt':
            reasons.append('genotype_ineligible')
        row = dict(session_id=sid, subject_id=subject, unit_id=uid, probe_id=annotation['probe_id'],
                   peak_channel_id=annotation['peak_channel_id'], ecephys_structure_acronym=annotation['ecephys_structure_acronym'],
                   session_genotype=genotype, optotagging_genotype=label, cohort=cohort,
                   optotagged_cell_type=label if positive else 'Unlabeled',
                   optotagging_cre_positive=positive, response_criteria_pass=passes,
                   unit_qc_pass=not qc_failures, measured=bool(measured[j]), selected_trials=len(starts),
                   rejection_reasons=';'.join(reasons), label_protocol=config['protocol'],
                   old_optotagging_cre_positive=annotation.get('optotagging_cre_positive', ''),
                   old_lolcat_celltype=annotation.get('lolcat_celltype', ''))
        row.update({'optotagging_' + name: value for name, value in response.items()})
        row.update({name: text(value) if name == 'quality' else float(value) for name, value in metrics.items() if name != 'peak_channel_id'})
        rows.append(row)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'labels.csv', rows)
    (output / 'trials.json').write_text(json.dumps(trial_rows, indent=2) + '\n')
    np.savez_compressed(output / 'trial_responses.npz', unit_id=np.array([r['unit_id'] for r in rows]),
                        trial_id=np.array([r['trial_id'] for r in trial_rows], dtype=np.int64),
                        measured=measured, baseline_counts=baseline, evoked_counts=evoked, first_spike_latency_ms=latency)
    if diagnostics:
        np.savez_compressed(output / 'pulse_spikes.npz', unit_id=np.array([r['unit_id'] for r in rows]),
                            event_unit_index=np.asarray(event_unit, dtype=np.int32),
                            event_trial_index=np.asarray(event_trial, dtype=np.int32),
                            event_time_ms=np.asarray(event_time, dtype=np.float64),
                            window_ms=np.array([-20., 30.]), selected_trials=len(starts))
    report = dict(session_id=sid, subject_id=subject, genotype=genotype, cohort=cohort,
                  input_units=len(rows), qc_pass=int(sum(r['unit_qc_pass'] for r in rows)),
                  measured=int(measured.sum()), positive=sum(r['optotagging_cre_positive'] for r in rows),
                  wt_response_candidates=sum(r['response_criteria_pass'] and label == 'wt' for r in rows),
                  selected_trials=len(starts), pulse_status='selected' if len(starts) else 'no_10ms_pulses',
                  strongest_10ms_intensity=trial_rows[0]['intensity'] if trial_rows else None)
    (output / 'session.json').write_text(json.dumps(report, indent=2) + '\n')
    return rows, report


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty annotation table')
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coverage(rows):
    groups = defaultdict(list)
    for row in rows:
        for region in ['all_regions'] + (['VIS'] if row['ecephys_structure_acronym'].startswith('VIS') else []):
            groups[(region, row['cohort'], row['optotagging_genotype'])].append(row)
    result = []
    for (region, cohort, label), group in sorted(groups.items()):
        positive = [r for r in group if r['optotagging_cre_positive']]
        result.append(dict(region_scope=region, cohort=cohort, genotype=label,
                           units=len(group), animals=len({r['subject_id'] for r in group}),
                           qc_pass=sum(r['unit_qc_pass'] for r in group), measured=sum(r['measured'] for r in group),
                           positive_units=len(positive), positive_animals=len({r['subject_id'] for r in positive}),
                           wt_response_candidates=sum(r['response_criteria_pass'] and label == 'wt' for r in group)))
    return result


def load_label_lookup(artifact_path):
    """Explicit consumer entry point; validation products cannot become labels."""
    folder = Path(artifact_path)
    manifest = json.loads((folder / 'manifest.json').read_text())
    recipe = manifest['recipe']
    if recipe.get('operation') != 'allen_vc_optotagging_v1' or recipe.get('purpose') != 'labeling':
        raise ValueError('Expected a production labeling artifact, not a validation result')
    if folder.parent.name != 'analyses':
        raise ValueError('Expected a published analysis artifact directory')
    manifest = ArtifactStore(folder.parent.parent).read('analyses', folder.name, verify=False)
    if file_digest(folder / 'labels.csv') != manifest['files']['labels.csv']:
        raise ValueError('Label table checksum mismatch')
    with (folder / 'labels.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        key = (row['session_id'], row['unit_id'])
        if key in result:
            raise ValueError('Duplicate label identity')
        result[key] = row
    return result


def join_vc_labels(rows, artifact_path):
    """Explicitly annotate collection rows, rejecting missing/mismatched identities.

    Existing collections are immutable; callers receive new dictionaries. This
    does not filter non-opto activity or change animal split assignments.
    """
    lookup = load_label_lookup(artifact_path)
    result = []
    for original in rows:
        row = dict(original)
        if row['dataset_id'] == 'allen_visual_coding':
            key = (str(row['session_id']), str(row['unit_id']).split('/')[-1])
            if key not in lookup:
                raise ValueError(f'No tagging annotation for VC unit {key}')
            annotation = lookup[key]
            if annotation['probe_id'] != str(row['probe_id']) or annotation['ecephys_structure_acronym'] != row['brain_region']:
                raise ValueError(f'Tagging annotation probe/region mismatch for {key}')
            label = annotation['optotagged_cell_type']
            if label not in {'Pvalb', 'Sst', 'Vip', 'Unlabeled'}:
                raise ValueError(f'Unrecognized tagging label: {label}')
            if (annotation['optotagging_cre_positive'] == 'True') != (label != 'Unlabeled'):
                raise ValueError('Positive flag and cell-type label disagree')
            row['cell_type'] = label
            row['cell_type_source'] = 'allen_vc_optotagging_v1:' + Path(artifact_path).name
        result.append(row)
    return result
