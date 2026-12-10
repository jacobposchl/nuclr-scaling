"""Audit and benchmark inductive VC training inside an existing GPU allocation.

Runs two production epochs, including checkpoint resume, without launching the
full experiment. The intended long-run schedule remains intact during validation.
"""

import argparse
from collections import Counter
import copy
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]


def audit(cfg):
    import torch
    from hydra.utils import instantiate
    from torch_brain.samplers import RandomFixedWindowSampler
    from src.datasets.constrastive_wrapper import ContrastiveDatasetWrapper
    from src.trainers.gradient_accumulation import pretraining_batch_settings

    base = instantiate(cfg.dataset, root=cfg.data_root, regime='pretrain', split='train+val')
    split = base.provenance['split_manifest']['partitions']
    pretrain = set(split['pretrain'][0]['sessions'])
    heldout = set(split['eval'][0]['sessions'])
    assert len(split['pretrain']) == len(split['eval']) == 1
    assert split['pretrain'][0]['dataset_id'] == split['eval'][0]['dataset_id'] == 'allen_visual_coding'
    assert len(pretrain) == 42 and len(heldout) == 16 and not pretrain & heldout
    labels = json.loads((ROOT/'artifacts/analyses/c25c4dbc11cf795aa5632ee7579aac31926c22655ab4abcc61617011b901468c/summary.json').read_text())
    assert pretrain == {s['session_id'] for s in labels['sessions'] if s['cohort'] == 'published_pretrain42'}
    assert heldout == {s['session_id'] for s in labels['sessions'] if s['cohort'] == 'published_heldout16'}
    assert {rid.split('/')[1] for rid in base.recording_ids} == pretrain
    subjects = {role: {base.registry.describe('allen_visual_coding', sid)['subject_uid']
                       for sid in sessions} for role, sessions in [('pretrain', pretrain), ('eval', heldout)]}
    assert len(subjects['pretrain']) == 42 and len(subjects['eval']) == 16
    assert not subjects['pretrain'] & subjects['eval']
    assert cfg.samples_per_recording is None and not cfg.save_embs.enable
    assert base.evaluator_cls is None
    intervals = base.get_sampling_intervals()
    sampler = RandomFixedWindowSampler(sampling_intervals=intervals, window_length=cfg.views.duration,
                                       generator=torch.Generator().manual_seed(cfg.seed))
    wrapper = ContrastiveDatasetWrapper(base, tokenizer=lambda x: x)
    wrapper.enable_two_views(cfg.views.max_distance, cfg.seed)
    inventory = []
    opto = base.registry.config['datasets']['allen_visual_coding']['optotagging']
    for rid, (_, sid, desc) in base._recordings.items():
        for a, b in desc['intervals']:
            assert all(b <= c or a >= d for c, d in opto['intervals_by_session'].get(sid, []))
        inventory.append(dict(recording_id=rid, subject_uid=desc['subject_uid'],
                              units=len(desc['rows']), intervals=desc['intervals']))
    counts = Counter()
    for first in sampler:
        second = wrapper._get_second_view(first)
        assert first.recording_id == second.recording_id
        assert abs(first.start-second.start) <= cfg.views.max_distance + 1e-6
        for index in [first, second]:
            assert any(a <= index.start and index.end <= b
                       for a, b in base._recordings[index.recording_id][2]['intervals'])
        counts[first.recording_id] += 1
    assert set(counts) == set(base.recording_ids) and sum(counts.values()) == len(sampler)
    micro, accum = pretraining_batch_settings(cfg, 1)
    micro_batches = len(sampler) // micro  # Production loader drop_last=True.
    updates = math.ceil(micro_batches/accum)
    return dict(pretrain_animals=42, heldout_animals=16, subject_overlap=0,
                pretrain_units=sum(x['units'] for x in inventory), inventory=inventory,
                windows_per_epoch=len(sampler), loaded_pairs_per_epoch=micro_batches*micro,
                dropped_pairs_per_epoch=len(sampler) % micro,
                windows_by_session=dict(counts), micro_batches_per_epoch=micro_batches,
                optimizer_steps_per_epoch=updates, accumulation_steps=accum,
                last_update_pairs=(micro_batches % accum or accum)*micro,
                epochs_for_50000=math.ceil(50000/updates),
                rounded_optimizer_steps=math.ceil(50000/updates)*updates,
                all_sampled_view_pairs_inside_pretrain_non_opto_intervals=True)


def benchmark(cfg, output, report):
    import torch
    from src.utils import instantiate
    from omegaconf import OmegaConf
    from scripts.benchmark_pretraining_batches import check_gradients
    from src.artifacts.store import ArtifactStore, write_json
    from src.artifacts.tracking import tracked_execution

    assert cfg.num_epochs == report['epochs_for_50000'], 'Set the preset epoch count from --audit-only first'
    setup_start = time.monotonic()
    trainer = instantiate(cfg.trainer, cfg=cfg)
    report['setup_seconds'] = time.monotonic()-setup_start
    report['encoder_parameters'] = sum(p.numel() for p in trainer.model.parameters())
    report['run_url'] = trainer.logger.wandb_run.url
    assert trainer.optimizer_steps_per_epoch == report['optimizer_steps_per_epoch']
    assert not trainer.doing_eval and not hasattr(trainer, 'eval_loader')
    allowed_units = set(trainer.train_dataset.get_unit_ids())
    report['epochs'] = []
    with tracked_execution(ArtifactStore(cfg.artifact_root), 'pretraining',
                           {'purpose': 'vc_inductive_validation', 'target_steps': 50000}):
        for epoch in range(2):
            trainer.epoch = epoch
            counts, losses, update_seconds = Counter(), [], []
            before = next(trainer.model.parameters()).detach().clone()
            start_step = trainer.train_step
            def record(module, positional, kwargs, result):
                assert torch.isfinite(result[0]).item()
                losses.append(float(result[0].detach()))
                counts['pairs'] += len(kwargs['seqlen'])//2
                counts['micro_batches'] += 1
                # Every actual training unit must come from a selected session.
                assert all(unit in allowed_units for unit in kwargs['unit_ids'])
            last_update = time.monotonic()
            def progress(*unused):
                nonlocal last_update
                now = time.monotonic()
                update_seconds.append(now-last_update)
                last_update = now
                if len(update_seconds) % 20 == 0:
                    print(f'VALIDATION epoch={epoch+1} updates={len(update_seconds)} '
                          f'elapsed_seconds={now-start:.1f}', flush=True)
            hooks = [trainer.ssl_loss.register_forward_hook(record, with_kwargs=True),
                     trainer.optimizer.register_step_pre_hook(check_gradients),
                     trainer.optimizer.register_step_post_hook(progress)]
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = last_update = time.monotonic()
            trainer.train_epoch()
            torch.cuda.synchronize()
            elapsed = time.monotonic()-start
            for hook in hooks:
                hook.remove()
            assert trainer.train_step-start_step == report['optimizer_steps_per_epoch']
            assert counts['micro_batches'] == report['micro_batches_per_epoch']
            assert 0 < counts['pairs'] <= report['loaded_pairs_per_epoch']
            assert not torch.equal(before, next(trainer.model.parameters()).detach())
            del before
            save_start = time.monotonic()
            trainer._save_last_checkpoint()
            save_seconds = time.monotonic()-save_start
            row = dict(epoch=epoch+1, optimizer_steps=trainer.train_step-start_step,
                       seconds=elapsed, checkpoint_save_seconds=save_seconds,
                       usable_pairs=counts['pairs'], micro_batches=counts['micro_batches'],
                       mean_micro_loss=sum(losses)/len(losses),
                       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                       update_seconds=update_seconds)
            report['epochs'].append(row)
            write_json(output/'progress.json', report)
            print('EPOCH_COMPLETE '+json.dumps({k:v for k,v in row.items() if k!='update_seconds'}), flush=True)
            if epoch == 0:
                # Exercise production publication and optimizer/scheduler resume.
                publish_start = time.monotonic()
                path = trainer._publish_retained_checkpoint(trainer.last_ckpt_path, role='validation', remove_source=False)
                report['checkpoint_publication_seconds'] = time.monotonic()-publish_start
                report['checkpoint_artifact'] = trainer.last_published_checkpoint
                saved = torch.load(path, map_location='cpu', weights_only=False)
                for key, value in trainer.model.state_dict().items():
                    assert torch.equal(value.cpu(), saved['model_state_dict'][key])
                resumed_cfg = copy.deepcopy(cfg)
                resumed_cfg.ckpt.load_from = str(path)
                resumed_cfg.ckpt.resume = True
                expected_lr = trainer.lr_scheduler.state_dict()
                # Shut down persistent workers before replacing the trainer.
                if trainer.train_loader._iterator is not None:
                    trainer.train_loader._iterator._shutdown_workers()
                del trainer
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                trainer = instantiate(resumed_cfg.trainer, cfg=resumed_cfg)
                assert trainer.epoch == 1 and trainer.train_step == report['optimizer_steps_per_epoch']
                assert trainer.lr_scheduler.state_dict() == expected_lr
                assert trainer.optimizer.state_dict()['param_groups'] == saved['optimizer_state_dict']['param_groups']
                for key, state in saved['optimizer_state_dict']['state'].items():
                    for field, value in state.items():
                        actual = trainer.optimizer.state_dict()['state'][key][field]
                        assert torch.equal(actual.cpu(), value) if torch.is_tensor(value) else actual == value
                report['checkpoint_model_optimizer_scheduler_roundtrip'] = True
                del saved
        report['finite_losses_gradients_and_parameter_updates'] = True
        report['planned_epochs'] = cfg.num_epochs
        warm = report['epochs'][1]
        report['minutes_for_50000_training_only'] = 50000*warm['seconds']/warm['optimizer_steps']/60
        report['minutes_for_rounded_run'] = (report['setup_seconds'] + report['epochs'][0]['seconds']
            + (cfg.num_epochs-1)*warm['seconds']
            + cfg.num_epochs*warm['checkpoint_save_seconds']
            + (cfg.num_epochs//cfg.ckpt.every_n_epochs)*report['checkpoint_publication_seconds'])/60
        report['estimate_note'] = 'Second production epoch throughput; includes conservative every-five-epoch publication overhead. Not a convergence estimate.'
        # Bound memory using the largest training population, with no unit dropout.
        # Adam states are already resident; the second backward also retains grads.
        from src.datasets.constrastive_wrapper import ContrastiveDatasetWrapper
        from src.utils import move_to_device
        base = trainer.train_dataset.dataset
        rid = max(base._recordings, key=lambda key: len(base._recordings[key][2]['rows']))
        dataset, session, desc = base._recordings[rid]
        begin = next(a for a, b in desc['intervals'] if b-a >= cfg.views.duration)
        data = base.registry.window(dataset, session, begin, begin+cfg.views.duration, desc)
        item = dict(model_inputs=trainer.model.tokenize(data), unit_seqlen=len(data.units),
                    unit_ids=data.units.id.tolist(), probe_ids=data.units.probe_id.tolist())
        torch.cuda.reset_peak_memory_stats()
        batch = move_to_device(ContrastiveDatasetWrapper.collate(
            [(item, item)]*cfg.micro_batch_size, two_view=True), trainer.device)
        for _ in range(2):
            with torch.autocast('cuda', dtype=trainer.precision.dtype):
                z = trainer.model(**batch['model_inputs'])
                loss, _ = trainer.ssl_loss(z, batch['unit_seqlen'], batch['unit_ids'], batch['probe_ids'])
            assert torch.isfinite(z).all() and torch.isfinite(loss)
            loss.backward()
            check_gradients(trainer.optimizer)
            del z, loss
        torch.cuda.synchronize()
        report['population_stress'] = dict(recording_id=rid, units=len(data.units),
            micro_batch_size=cfg.micro_batch_size, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            total_gpu_gib=torch.cuda.get_device_properties(0).total_memory/2**30)
        assert report['population_stress']['peak_allocated_gib'] <= .85*report['population_stress']['total_gpu_gib']
        trainer.optimizer.zero_grad(set_to_none=True)
        print('POPULATION_STRESS '+json.dumps(report['population_stress']), flush=True)
        OmegaConf.save(trainer.cfg, output/'resumed_config.yaml', resolve=True)
        trainer.logger.wandb_run.summary.update({
            'validation/passed': True, 'validation/steps_per_epoch': warm['optimizer_steps'],
            'validation/target_epochs': cfg.num_epochs,
            'validation/projected_minutes': report['minutes_for_rounded_run']})
    trainer.logger.wandb_run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Requires an existing user-authorized GPU allocation')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT/'artifacts/.working'):
        parser.error('--output must be under artifacts/.working')
    output.mkdir(parents=True, exist_ok=False)
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from scripts.run_allen_pretraining import freeze_data_inputs
    from src.artifacts.store import ArtifactStore, file_digest, implementation_stamp, write_json
    from src.artifacts.tracking import tracked_execution, read_receipt
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    with initialize_config_dir(config_dir=str(ROOT/'configs'), version_base='1.2'):
        cfg = compose(config_name='train_nuclr_vc_pretrain_parcc_50k')
    cfg.output_dir = str(output)
    cfg.artifact_root = str(ROOT/'artifacts')
    cfg.ckpt.dir = str(output/'checkpoints')
    cfg.wandb.dir = str(output/'wandb')
    cfg.wandb.name = 'validation-vc-pretrain42-inductive-50k'
    cfg.wandb.job_type = 'validation'
    cfg.wandb.tags.append('validation')
    OmegaConf.update(cfg, 'purpose', 'validation_only', force_add=True)
    OmegaConf.update(cfg, 'disable_pbar', True, force_add=True)
    # source.tar.gz below freezes code explicitly; avoid W&B walking archived
    # outputs and the virtual environment twice during trainer setup/resume.
    OmegaConf.update(cfg, 'wandb_upload_code', False, force_add=True)
    freeze_data_inputs(cfg, output)
    report = dict(command=sys.argv, host=socket.gethostname(), job_id=os.environ['SLURM_JOB_ID'],
                  gpu=torch.cuda.get_device_name(0), batch_size=cfg.batch_size,
                  micro_batch_size=cfg.micro_batch_size, implementation=implementation_stamp())
    store = ArtifactStore(cfg.artifact_root)
    product = output/'product'
    product.mkdir()
    # Freeze executable sources before numerical work, including untracked edits.
    with tarfile.open(product/'source.tar.gz', 'w:gz') as archive:
        for directory in ['src', 'configs']:
            for path in (ROOT/directory).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts:
                    archive.add(path, arcname=str(path.relative_to(ROOT)))
        for name in ['validate_vc_pretraining.py', 'benchmark_pretraining_batches.py',
                     'run_allen_pretraining.py', 'launch_existing_allen_gpu.sh', 'run_existing_gpu.sh']:
            archive.add(ROOT/'scripts'/name, arcname='scripts/'+name)
    (product/'git_diff.patch').write_bytes(subprocess.check_output(['git','diff','HEAD'], cwd=ROOT))
    (product/'git_commit.txt').write_bytes(subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT))
    if args.audit_only:
        with tracked_execution(store, 'analysis', report, name='VC inductive split and sampler audit'):
            report.update(audit(cfg))
            print('AUDIT '+json.dumps({k:v for k,v in report.items() if k not in ['inventory','windows_by_session','implementation']}), flush=True)
    else:
        report.update(audit(cfg))
        benchmark(cfg, output, report)
    OmegaConf.save(cfg, output/'resolved_config.yaml', resolve=True)
    write_json(product/'report.json', report)
    for name in ['resolved_config.yaml', 'split_manifest.json', 'registry.json']:
        shutil.copy2(output/name, product/name)
    recipe = dict(operation='vc_inductive_pretraining_validation', audit_only=args.audit_only,
                  report_sha256=file_digest(product/'report.json'), source_sha256=file_digest(product/'source.tar.gz'))
    aid = store.publish_directory(product, 'analyses', recipe, label='VC inductive pretraining validation')
    result = dict(computation_status='completed', artifact_id=aid, report=str(store.path('analyses',aid)/'report.json'),
                  wandb=read_receipt(store,'analyses',aid))
    write_json(output/'result.json', result)
    print(json.dumps(result), flush=True)
    print(json.dumps({k:v for k,v in report.items() if k not in ['inventory','windows_by_session','implementation','epochs']}), flush=True)


if __name__ == '__main__':
    main()
