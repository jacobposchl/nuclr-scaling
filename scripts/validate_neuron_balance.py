"""Check re-grouping on real pretraining windows. No checkpoint or remote tracking."""
import argparse
from copy import deepcopy
from pathlib import Path
import gc

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from scripts.nuclr_batch_plan import SPLITS, load_data, partition, sample_windows
from src.artifacts.lifecycle import atomic_json
from src.datasets.constrastive_wrapper import ContrastiveDatasetWrapper
from src.trainers.gradient_accumulation import GradientAccumulator
from src.utils import move_to_device

MICRO = {"vb": 6, "vc": 6, "ibl": 14}


def components(name, seed, compile_kernels=False):
    with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base="1.2"):
        cfg = compose(config_name=SPLITS[name][3])
    torch.manual_seed(seed)
    model = instantiate(cfg.model).cuda()
    loss_fn = instantiate(cfg.loss, dim_in=model.emb_dim).cuda()
    if compile_kernels:
        model.enable_compiled_kernels()
    settings = dict(model=OmegaConf.to_container(cfg.model), loss=OmegaConf.to_container(cfg.loss),
                    dim_in=model.emb_dim, config=SPLITS[name][3], wd=cfg.wd, lr=cfg.lr.peak,
                    compiled=compile_kernels, batch=84, duration=cfg.views.duration,
                    separation=cfg.views.max_distance, seed=seed, torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(), capacity_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                    cuda=torch.version.cuda)
    assert settings["duration"] == 20 and settings["separation"] == 120
    return model, loss_fn, settings


def optimizer(model, loss_fn, settings):
    decay, no_decay = [], []
    for module in (model, loss_fn):
        for k, p in module.named_parameters():
            (no_decay if "norm" in k or "bias" in k else decay).append(p)
    return torch.optim.AdamW([dict(params=decay, weight_decay=settings["wd"]),
                              dict(params=no_decay, weight_decay=0.)], lr=settings["lr"])


class Pairs:
    """One full optimizer update per item. Keep both views of every pair together."""
    def __init__(self, name, model, seed, updates):
        ds = load_data(name)
        self.dataset = ContrastiveDatasetWrapper(ds, model.tokenize)
        self.dataset.enable_two_views(120., seed)
        self.windows = sample_windows(ds, seed)[:84*updates]
        assert len(self.windows) == 84*updates
        self.seed = seed

    def __len__(self):
        return len(self.windows)//84

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        # One RNG stream per update. All random data transforms precede partitioning.
        seed = self.seed + 100003*idx
        np.random.seed(seed)
        self.dataset._rng = np.random.default_rng(seed)
        return [self.dataset[x] for x in self.windows[idx*84:(idx+1)*84]]


def sizes(pairs):
    return [0 if not pair else sum(v["unit_seqlen"] for v in pair) for pair in pairs]


def grouped(pairs, micro, policy):
    plan = partition(sizes(pairs), micro, policy)
    for indices in plan:
        live = [i for i in indices if pairs[i] is not None]
        if live:
            yield live, ContrastiveDatasetWrapper.collate([pairs[i] for i in live], two_view=True)


def objective(module, x, batch):
    return module(x=x, seqlen=batch["unit_seqlen"], unit_ids=batch["unit_ids"],
                  probe_ids=batch["probe_ids"], prefix="train/")


def flat(params, grad=False):
    parts = [(p.grad if grad else p).detach().reshape(-1) for p in params]
    return torch.cat(parts).cpu()


def compute_update(pairs, model, loss_fn, settings, micro, policy, embeddings=None):
    # The FP64 control freezes the encoder outputs and checks the projection,
    # matched-pair weighting and AdamW independently of BF16 kernel roundoff.
    if embeddings is not None:
        model = torch.nn.Identity()
        loss_fn.double()
    model.eval()  # disable only internal dropout; input dropout is already frozen
    opt = optimizer(model, loss_fn, settings)
    params = list(model.parameters()) + list(loss_fn.parameters())
    before = flat(params)
    acc = GradientAccumulator(opt, weighted=True)
    grads, z_by_pair = [], {}
    opt.register_step_pre_hook(lambda *_: grads.append(flat(params, True)))
    for ids, batch in grouped(pairs, micro, policy):
        batch = move_to_device(batch, torch.device("cuda"))
        if embeddings is None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(**batch["model_inputs"])
                loss, logs = objective(loss_fn, z, batch)
            split = [sum(v["unit_seqlen"] for v in pairs[i]) for i in ids]
            z_by_pair.update(zip(ids, z.detach().cpu().split(split)))
        else:
            z = torch.cat([embeddings[i] for i in ids]).cuda().double()
            loss, logs = objective(loss_fn, z, batch)
        acc.backward(loss, logs)
        del loss, z, batch
    report = acc.step()
    if not report or not torch.isfinite(grads[0]).all():
        raise ValueError("Empty update or nonfinite gradients")
    return dict(loss=report["train/loss"], matches=report["train/loss_weight"],
                gradient=grads[0], delta=flat(params)-before, embeddings=z_by_pair)


def compare(ref, test):
    if ref["matches"] != test["matches"]:
        raise AssertionError("Changed the loss weights")
    row = dict(reference=ref["loss"], balanced=test["loss"], loss_abs=abs(ref["loss"]-test["loss"]),
               matches=ref["matches"])
    for key in ("gradient", "delta"):
        a, b = ref[key].double(), test[key].double()
        row[key] = dict(rel_l2=float((a-b).norm()/a.norm()), max_abs=float((a-b).abs().max()),
                        cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)))
    return row


def validate(name, seed, updates, output):
    model, loss, cfg = components(name, seed)
    micro = MICRO[name]
    dataset = Pairs(name, model, seed, updates)
    results = dict(settings=cfg, micro=micro, updates=[])
    for j, pairs in enumerate(dataset):
        counts = sizes(pairs)
        summary = dict(index=j, usable=sum(x>0 for x in counts), units=sum(counts))
        for policy in ("consecutive", "balanced"):
            summary[policy] = [sum(counts[i] for i in group) for group in partition(counts,micro,policy)]
        features = None
        for kind in ("full_bf16", "fixed_features_fp64"):
            def run(policy):
                return compute_update(pairs, deepcopy(model), deepcopy(loss), cfg, micro, policy, features)
            ref = run("consecutive")
            test = run("balanced")
            check = compare(ref, test)
            if kind == "full_bf16":
                features = ref["embeddings"]
            summary[kind] = check
            print(name, j, kind, check, flush=True)
            del ref, test
        results["updates"].append(summary)
        atomic_json(output / f"{name}.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--datasets", choices=SPLITS, nargs="+", default=list(SPLITS))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    for ds in args.datasets:
        validate(ds, args.seed, args.updates, args.output)
        gc.collect()
        torch.cuda.empty_cache()
