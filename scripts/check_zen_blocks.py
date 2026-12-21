"""Kernel verification and single-stream timings for the ZEN benchmark."""
import json
from time import perf_counter

import torch
import triton

from scripts.zen_blocks_triton import norm_forward, norm_backward, activation_backward, derivative_table, _norm_dx


def mismatch(a, b):
    diff = (a.float() - b.float()).abs()
    return dict(changed=int((a != b).sum()), max_abs=diff.max().item(),
                rel_l2=diff.norm().item() / max(b.float().norm().item(), 1.e-20))


def synthetic(time_ops=False):
    report = {}
    torch.manual_seed(20261221)
    def compare(key, a, b):
        v = mismatch(a, b)
        report[key] = v
        if v["changed"] and time_ops:
            print(key, v, flush=True)

    def bench(key, run):
        if time_ops:
            report[key] = round(triton.testing.do_bench(run, warmup=12, rep=45,
                                                       return_mode="median"), 4)

    for n in (65539, 211456):
        x = torch.randn(n, 256, dtype=torch.bfloat16, device="cuda")
        x[0].fill_(1.)
        w, b = torch.randn(2, 256, device="cuda")
        g = torch.randn_like(x)
        def fwd():
            y, m, r = torch.native_layer_norm(x.float(), (256,), w, b, 1.e-5)
            return y.bfloat16(), m, r
        y, m, r = fwd()
        def bwd():
            dx, dw, db = torch.ops.aten.native_layer_norm_backward(
                g.float(), x.float(), (256,), m, r, w, b, (True, True, True))
            return dx.bfloat16(), dw, db
        ty, tm, tr = norm_forward(x, w, b, 1.e-5)
        compare(f"mean{n}", tm, m.flatten())
        compare(f"rstd{n}", tr, r.flatten())
        compare(f"y{n}", ty, y)
        for k, u, v in zip(("dx", "dw", "db"), norm_backward(x, w, g, m, r), bwd()):
            compare(f"{k}{n}", u, v)
        if n > 200000:
            if time_ops:
                dx = bwd()[0]
                for v in (5, 4, 6, 9, 8, 10, 13, 12, 14):
                    trial = torch.empty_like(dx)
                    _norm_dx[(triton.cdiv(n, 4),)](x, w, g, m, r, trial, n, 4, v, num_warps=4,
                                                   enable_fp_fusion=False)
                    print("dx", v, mismatch(trial, dx), flush=True)
            bench("native_fwd", fwd)
            bench("triton_fwd", lambda: norm_forward(x, w, b, 1.e-5))
            bench("native_bwd_incl_input_cast", bwd)
            bench("triton_bwd", lambda: norm_backward(x, w, g, m, r))
    x = torch.randn(211456, 1024, device="cuda", dtype=torch.bfloat16)
    g = torch.randn_like(x)
    x, mask = torch.ops.aten.native_dropout(x, 0.1, True)
    def activation():
        return torch.ops.aten.native_dropout_backward(
            torch.ops.aten.gelu_backward(g, x), mask, 1. / .9)
    table = derivative_table()
    compare("activation", activation_backward(x, mask, g, .1, table), activation())
    bench("native_activation", activation)
    bench("triton_activation", lambda: activation_backward(x, mask, g, .1, table))
    report["passed"] = all(v["changed"] == 0 for v in report.values() if isinstance(v, dict))
    return report


def probe(out):
    start = perf_counter()
    results = synthetic(True)
    results["seconds"] = perf_counter() - start
    print(json.dumps(results), flush=True)
    (out / "blocks.json").write_text(json.dumps(results, indent=2, allow_nan=False))
