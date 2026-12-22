"""Numerical and performance probes for ZEN on the RTX 5090."""
import json
import traceback

import torch
import triton

from src.decoding.zen_kernels.attention import activation_tables, backward, cross_backward, drop_gelu
from src.decoding.zen_kernels.rotary import apply_rotation
from src.decoding.zen_kernels.blocks import activation_backward


def errors(xs, ys):
    diffs = []
    for a, b in zip(xs, ys, strict=True):
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError((a.dtype, b.dtype, a.shape, b.shape))
        if torch.equal(a, b):
            diffs.append(0)
        else:
            err = (a.float() - b.float()).abs()
            diffs.append([int((err != 0).sum()), err.max().item(),
                          (err.norm() / b.float().norm().clamp_min(1.e-20)).item()])
    return diffs


def timing(run):
    return round(triton.testing.do_bench(run, warmup=10, rep=55, return_mode="median"), 5)


def sample(cross, large=True):
    lengths = [4 * (125 + i * 97 % 580) for i in range(128)] if large else [4, 127, 200, 512, 1552, 29]
    lengths[3] = 3932 if large else 512
    qlens = [1] * len(lengths) if cross else lengths
    def cu(lens):
        return torch.tensor([0] + lens, dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    def rand(n):
        return torch.randn(sum(n), 4, 64, device="cuda", dtype=torch.bfloat16)
    q, k, v, g = rand(qlens), rand(lengths), rand(lengths), rand(qlens)
    cq, ck, mq, mk = cu(qlens), cu(lengths), max(qlens), max(lengths)
    o, ls, *_ = torch.ops.aten._flash_attention_forward(
        q, k, v, cq, ck, mq, mk, 0., False, return_debug_mask=False)
    return q, k, v, o, g, ls, cq, ck, mq, mk


def native(q, k, v, o, g, ls, cq, ck, mq, mk):
    rng = torch.zeros(2, dtype=torch.uint64, device=q.device)
    return torch.ops.torch_attn._varlen_attn_backward(g, q, k, v, o, ls, cq, ck, mq, mk, False, rng)


def probe(out):
    import torch.nn.attention.varlen  # register the installed reference operator
    torch.manual_seed(42)
    data = {}

    def save(key, val):
        data[key] = val
        print(key, val, flush=True)
        (out / "probe.json").write_text(json.dumps(data, indent=2))

    try:
        tables = activation_tables()
        for rows in (5, 211456):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
            g = torch.randn_like(x)
            def base():
                act, mask = torch.ops.aten.native_dropout(x, .1, True)
                return torch.nn.functional.gelu(act), mask, act
            before = torch.cuda.get_rng_state()
            y0, mask0, z0 = base()
            after = torch.cuda.get_rng_state()
            dx0 = torch.ops.aten.native_dropout_backward(torch.ops.aten.gelu_backward(g, z0), mask0, 1./.9)
            torch.cuda.set_rng_state(before)
            y, mask = drop_gelu(x, tables[0])
            dx = activation_backward(x, mask, g, .1, tables[1])
            save(f"drop{rows}", [errors([y, mask, dx], [y0, mask0, dx0]),
                                  torch.equal(after, torch.cuda.get_rng_state())])
            if rows > 100:
                save("drop_ms", [timing(base)] + [timing(lambda: drop_gelu(x, tables[0], b))
                                                  for b in (512, 1024, 2048, 4096)])
            del x, g, y, mask, y0, mask0, z0, dx0, dx
    except Exception:
        save("drop_error", traceback.format_exc()[-1400:])
    for cross in (True, False):
        label = "cross" if cross else "self"
        try:
            args = sample(cross)
            ref = lambda: native(*args)
            save(label + "_ms", [len(args[0]), len(args[1]), timing(ref)])
            torch.use_deterministic_algorithms(True)
            gold = ref()
            torch.use_deterministic_algorithms(False)
            save(label + "_control", errors(ref(), gold))
            for fma in (False,):
                run = lambda: backward(*args, fma=fma, m=16 if cross else 64)
                save(f"{label}_fma_{fma}", [errors(run(), gold), timing(run)])
            if cross:
                table = torch.randn(len(args[1]), 128, device="cuda")
                def pack(res):
                    buf = res[1].new_empty((len(table), 2, 4, 64))
                    for a, out_slice in zip(res[1:], buf.unbind(1)):
                        apply_rotation(a, table, False, True, out_slice)
                    return res[0], buf.view(len(table), -1)
                gpack = pack(gold)
                save("native_cross_packed", timing(lambda: pack(ref())))
                for w in (2, 4, 8):
                    run = lambda: cross_backward(*args, warps=w)
                    save(f"cross_raw{w}", [errors(run(), gold), timing(run)])
                    run = lambda: cross_backward(*args, table=table, warps=w)
                    save(f"cross_packed{w}", [errors(run(), gpack), timing(run)])
                continue
            for m, n, w, stages in ((64, 128, 4, 2), (64, 128, 8, 2), (32, 128, 4, 2),
                                    (32, 128, 4, 3), (32, 128, 8, 2), (64, 64, 4, 3)):
                try:
                    run = lambda: backward(*args, separate=False, m=m, n=n, warps=w,
                                           stages=stages, trans=True)
                    save(f"{label}_atomic_{m}_{n}_{w}_{stages}", [errors(run(), gold), timing(run)])
                except Exception:
                    save(f"{label}_error_{n}_{w}", traceback.format_exc()[-500:])
        except Exception:
            save(label + "_error", traceback.format_exc()[-1600:])
        finally:
            torch.use_deterministic_algorithms(False)
    print("Probe complete", flush=True)


def check_cross(args, table, dq, dkv, audit):
    from torch_brain.nn import RotaryTimeEmbedding

    # The specialized kernel always reduces dQ in ascending tile order.
    # Compare to native deterministic attention for this same upstream grad.
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        ref_q, ref_k, ref_v = native(*args)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    audit("cross_dq", dq, ref_q)
    for got, g in zip(dkv.view(-1, 2, 4, 64).unbind(1), (ref_k, ref_v)):
        with torch.enable_grad():
            x = torch.zeros_like(g, requires_grad=True)
            y = RotaryTimeEmbedding.rotate(x, table, 1)
            ref, = torch.autograd.grad(y, x, g)
        audit("grad", got, ref)
    # Also check the raw K and V gradients before rotation.
    raw = cross_backward(*args)
    for label, value, ref in zip(("raw_dq", "raw_dk", "raw_dv"), raw, (ref_q, ref_k, ref_v)):
        audit(label, value, ref)


def warmup():
    from src.decoding.zen_kernels.blocks import activation_backward
    tables = activation_tables()
    for rows in (5, 211456):
        x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
        g = torch.randn_like(x)
        state = torch.cuda.get_rng_state()
        dropped, mask = torch.ops.aten.native_dropout(x, .1, True)
        after = torch.cuda.get_rng_state()
        y = torch.nn.functional.gelu(dropped)
        dx = torch.ops.aten.native_dropout_backward(torch.ops.aten.gelu_backward(g, dropped), mask, 1./.9)
        torch.cuda.set_rng_state(state)
        actual, kept = drop_gelu(x, tables[0], 512)
        grad = activation_backward(x, kept, g, .1, tables[1])
        diffs = errors([actual, kept, grad, torch.cuda.get_rng_state()], [y, mask, dx, after])
        if any(diffs):
            raise ValueError(f"Dropout/GELU mismatch: {diffs}")
        del x, g, y, mask, dropped, dx, actual, kept, grad
    args = sample(True)
    rot = torch.randn(len(args[1]), 128, device="cuda")
    dq, dkv = cross_backward(*args, table=rot)
    def audit(name, got, expected):
        if not torch.equal(got, expected):
            raise ValueError(f"{name} mismatch: {errors([got], [expected])}")
    check_cross(args, rot, dq, dkv, audit)
    return True


def paired_replay(trainer, out):
    """Within-process comparison. No optimizer, data wait, EMA or validation."""
    from time import perf_counter
    from src.decoding.zen_kernels.rotary import fused_rotations
    from src.decoding.zen_kernels.blocks import block_kernels
    from src.metrics.metrics import LOSS_DICT
    from src.utils.util import move_to_device

    trainer.set_model_mode("train")
    trainer.train_loader.sampler.set_epoch(0)
    loader = iter(trainer.train_loader)
    results = []
    names = ("previous", "drop", "cross", "both")
    # Balanced order over groups of four batches. Every arm appears in every
    # position, and every ordered pair of distinct arms occurs once.
    for index in range(18):
        x, y = move_to_device(next(loader), trainer.device)
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        item = dict(batch=index+1, neurons=len(x["decoder_input"]["bins"]),
                    warmup=index < 2, timings={})
        ref = None
        for pos in (0, 1, 3, 2):
            arm = (index + pos) % 4
            trainer.optimizer.zero_grad(set_to_none=True)
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(gpu)
            with fused_rotations(trainer), block_kernels(
                    trainer, fast=bool(arm & 1), fast_cross=bool(arm & 2)):
                start, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                torch.cuda.synchronize()
                wall = perf_counter()
                start.record()
                with torch.autocast("cuda", dtype=trainer.precision.dtype):
                    pred = trainer.forward(x, y)
                    loss = LOSS_DICT[trainer.train_dataset.loss_name](pred, y["values"])
                mid.record()
                loss.backward()
                end.record()
                end.synchronize()
                elapsed = (perf_counter() - wall) * 1.e3
                item["timings"][names[arm]] = dict(
                    forward=start.elapsed_time(mid), backward=mid.elapsed_time(end),
                    total=start.elapsed_time(end), wall=elapsed)
                observed = [pred.detach(), loss.detach(), torch.get_rng_state(), torch.cuda.get_rng_state()]
                if ref is None:
                    ref = observed
                elif not all(torch.equal(a, b) for a, b in zip(ref, observed)):
                    raise ValueError(f"Replay mismatch: {index}, {names[arm]}")
                del pred, loss
        results.append(item)
        print(json.dumps(item), flush=True)
    (out / "paired.json").write_text(json.dumps(results, indent=2, allow_nan=False))
