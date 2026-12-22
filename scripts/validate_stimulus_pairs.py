"""Check the joint stimulus preset using real files, without GPU, training or tracking."""

import argparse
from collections import Counter
from itertools import islice
import json
import logging
from pathlib import Path


def check_epoch(trainer):
    """Replay one epoch against the original sampler using the same two RNG streams."""
    from src.datasets.probe_balanced import ProbeContrastiveDatasetWrapper
    from src.datasets.stimulus_pairs import VB, VC
    from src.samplers.probe_window import ProbeWindowSampler

    ibl = "ibl_brain_wide_bench_2026"
    ds, cfg = trainer.train_dataset, trainer.cfg
    base, sampler = ds.dataset, trainer.train_loader.sampler.sampler
    if (cfg.views.duration, cfg.views.max_distance, cfg.loss.weighting) != (20, 120, "equal_probe"):
        raise ValueError("Unexpected joint preset")
    original = ProbeContrastiveDatasetWrapper(base, None)
    original.enable_two_views(120., cfg.seed)
    control = ProbeWindowSampler(sampling_intervals=original.get_sampling_intervals(),
                                 window_length=20., batch_size=cfg.batch_size, seed=cfg.seed)
    if control.probe_capacities != sampler.probe_capacities or len(sampler) != 460829:
        raise ValueError("Probe exposure changed")
    sessions = Counter(r.split("/")[0] for r in base.recording_ids)
    if sessions != {VB: 88, VC: 42, ibl: 391}:
        raise ValueError(f"Unexpected joint split: {sessions}")
    totals, distant, seen = Counter(), Counter(), Counter()
    state = ds._rng.bit_generator.state
    try:
        for x, ref in zip(sampler, control, strict=True):
            probe = x.recording_id
            name = probe.split("/")[0]
            y = ds._get_second_view(x)
            old = original._get_second_view(ref)
            if probe != ref.recording_id or y.recording_id != probe:
                raise ValueError("Mismatched probe or changed draw order")
            delta = abs(x.start - y.start)
            if name == ibl:
                if (x.start, x.end, y.start, y.end) != (ref.start, ref.end, old.start, old.end) or delta > 120:
                    raise ValueError("IBL pair changed")
            else:
                domain = ds._stimulus_domains[probe]
                if domain.label(x.start, x.end) != domain.label(y.start, y.end):
                    raise ValueError(f"Cross-stimulus pair on {probe}")
                distant[name] += int(delta > 120)
            totals[name] += 1
            seen[probe] += 1
    finally:
        ds._rng.bit_generator.state = state
    if seen != sampler.probe_capacities or min(distant[VB], distant[VC]) == 0:
        raise ValueError("Failed exposure or unconstrained-time check")
    return dict(pairs=totals, sessions=sessions, probes=len(seen), over_120s=distant,
                ibl_identical_pairs=totals[ibl], matched_crossings=0)


def main():
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from src.trainers.probe_window_pretrainer import ProbeWindowPreTrainer
    from src.utils import instantiate, seed_everything

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workstation", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
        cfg = compose(config_name="train_nuclr_joint_stimulus_150k")
    if args.workstation:
        cfg.dataset.registry = "configs/registries/allen_full_non_opto_ibl.json"
        cfg.data_root = json.loads(Path(cfg.dataset.registry).read_text())["root"]
    cfg.num_workers, cfg.pin_memory = 0, False
    cfg.ckpt.enable, cfg.wandb.mode = False, "disabled"
    cfg.output_dir = str(args.output)
    seed_everything(cfg.seed)
    # Only the tokenizer and loader are needed. Skip trainer GPU and logging setup.
    t = ProbeWindowPreTrainer.__new__(ProbeWindowPreTrainer)
    t.cfg, t.world_size = cfg, 1
    t.model, t.logger = instantiate(cfg.model), logging.getLogger(__name__)
    t.setup_train_loader()
    OmegaConf.save(t.cfg, args.output / "resolved.yaml", resolve=True)
    result = check_epoch(t)
    counts = Counter()
    for batch in islice(t.train_loader, t.accumulation_steps):
        offset = 0
        for a, b in batch["unit_seqlen"].reshape(-1, 2).tolist():
            end = offset + a + b
            probes = set(batch["probe_ids"][offset:end])
            ids = batch["unit_ids"]
            if len(probes) != 1 or not set(ids[offset:offset+a]).intersection(ids[offset+a:end]):
                raise ValueError("Pair lost its probe or positive unit after dropout")
            counts[probes.pop().split("/")[0]] += 1
            offset = end
        if offset != len(batch["model_inputs"]["bins"]):
            raise ValueError("Token count mismatch")
    if sum(counts.values()) != cfg.batch_size or counts.keys() != result["pairs"].keys():
        raise ValueError("Incomplete joint update")
    result.update(first_update=counts, state="passed", training_started=False)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
