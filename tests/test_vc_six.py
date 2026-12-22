from copy import deepcopy
import json
from pathlib import Path

import hydra
import pytest

from scripts import run_vc_six as vc
from src.trainers.gradient_accumulation import GradientAccumulator


def test_compiler_headers(tmp_path, monkeypatch):
    import os
    import sys
    monkeypatch.setenv('CPATH', 'other')
    with pytest.raises(FileNotFoundError):
        vc.compiler_headers(tmp_path)
    (tmp_path / 'Python.h').touch()
    version = tmp_path / 'patchlevel.h'
    version.write_text('#define PY_MAJOR_VERSION 2\n')
    with pytest.raises(ValueError):
        vc.compiler_headers(tmp_path)
    version.write_text(f'#define PY_MAJOR_VERSION {sys.version_info.major}\n'
                       f'#define PY_MINOR_VERSION {sys.version_info.minor}\n')
    vc.compiler_headers(tmp_path)
    assert os.environ['CPATH'] == str(tmp_path.resolve()) + os.pathsep + 'other'


def test_composed_config_and_exact_region_policy(tmp_path):
    with hydra.initialize_config_dir(config_dir=str(Path('configs').resolve()), version_base='1.2'):
        cfg = hydra.compose(config_name=vc.PRESET,
                            overrides=['dataset.registry=strict.json', 'num_epochs=163'])
    assert (cfg.views.duration, cfg.views.max_distance, cfg.model.ctx_duration) == (10, 30, 10)
    assert (cfg.model.st_layers, cfg.model.t_layers, cfg.model.lin_dropout) == (2, 2, .2)
    assert (cfg.batch_size, cfg.micro_batch_size, cfg.seed, cfg.max_grad_norm) == (128, 16, 42, 1)
    assert cfg.num_epochs == 163 and not cfg.save_embs.enable and not cfg.ckpt.resume
    assert cfg.dataset.registry == 'strict.json'
    assert cfg.wandb.mode == 'disabled'
    source = json.loads(vc.read('configs/registries/allen_full_non_opto_ibl.json'))
    old = deepcopy(source)
    strict = vc.registry_for(source, tmp_path)['datasets']
    broad = vc.registry_for(source, tmp_path, broad=True)['datasets']
    assert source == old
    assert list(strict) == list(broad) == [vc.DATASET]
    expected = {'VISp', 'VISal', 'VISam', 'VISl', 'VISpm', 'VISrl'}
    assert set(strict[vc.DATASET]['unit_regions']) == expected
    assert set(broad[vc.DATASET]['unit_regions']) == expected | {'VIS'}
    assert strict[vc.DATASET]['optotagging'] == old['datasets'][vc.DATASET]['optotagging']


def test_excluding_generic_vis_keeps_all_animals():
    rows = {}
    for label, n, keep in zip(vc.loso.CLASSES, [167, 293, 195], [165, 270, 190]):
        for i in range(n):
            rows[(label, i)] = dict(ecephys_structure_acronym='VISl' if i < keep else 'VIS',
                                    old_lolcat_celltype=label, session_id=i % 16)
    assert len(vc.cohort(rows, 'released')) == 655
    assert len(vc.cohort(rows, 'strict')) == 625
    rows[('Sst', 1)]['ecephys_structure_acronym'] = 'VISli'
    with pytest.raises(ValueError):
        vc.cohort(rows, 'strict')


def test_missing_grad_clip_not_silently_replaced_with_zero():
    with pytest.raises(ValueError):
        GradientAccumulator(None, weighted=True, max_grad_norm=0)


def test_eval_only_requires_all_eval_records():
    sessions = sorted(str(i) for i in range(16))
    records = [dict(dataset_id=vc.DATASET, session_id=s, split='eval') for s in sessions]
    assert len(vc.loso.vc_evaluation_sessions(records, sessions, eval_only=True)) == 16
    with pytest.raises(ValueError):
        vc.loso.vc_evaluation_sessions(records, sessions)
    for bad in (records[:-1], records + [records[0]], records[:-1] + [dict(records[-1], split='pretrain')]):
        with pytest.raises(ValueError):
            vc.loso.vc_evaluation_sessions(bad, sessions, eval_only=True)


def test_keep_last_exactly_once_and_reject_missing_epochs(tmp_path):
    plan = vc.schedule(39200, 16, 128, 5)
    assert plan['steps'] == 307 and plan['epochs'] == 163
    assert plan['keep'] == list(range(5, 161, 5)) + [163]
    assert vc.schedule(40000, 16, 128, 5)['keep'].count(160) == 1
    inv = tmp_path / 'saved.json'
    status = dict(state='complete', completed_epochs=163, steps_per_epoch=307,
                  last_epoch={'train_step': 163 * 307}, sessions={vc.DATASET: 42}, run_id='test',
                  checkpoint_inventory=str(inv), last_completed_checkpoint='last.pt')
    (tmp_path / 'status.json').write_text(json.dumps(status))
    ids = {f'epoch:{e}': dict(epoch=e, train_step=e*307, path=f'{e}.pt', artifact_id=f'id{e}')
           for e in plan['keep'][:-1]}
    inv.write_text(json.dumps(dict(checkpoints=ids)))
    items = vc.checkpoints(tmp_path, plan)
    assert len(items) == 33 and items[-1]['path'] == 'last.pt'
    del ids['epoch:5']
    inv.write_text(json.dumps(dict(checkpoints=ids)))
    with pytest.raises(ValueError):
        vc.checkpoints(tmp_path, plan)


@pytest.mark.parametrize('limit,expected', [(None, -2.), (1., -1.)])
def test_clip_after_weight_normalization(limit, expected):
    import torch
    param = torch.nn.Parameter(torch.tensor(0.))
    optimizer = torch.optim.SGD([param], lr=1.)
    accumulator = GradientAccumulator(optimizer, weighted=True, max_grad_norm=limit)
    for multiplier, weight in [(5., 1.), (1., 3.)]:
        accumulator.backward(param * multiplier, {'train/loss_weight': weight})
    accumulator.step()
    assert param.item() == pytest.approx(expected, abs=2e-6)
