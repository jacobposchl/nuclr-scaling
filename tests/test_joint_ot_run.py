"""Fail closed on incomplete rotations and mismatched validation receipts."""
import json

import pytest

from scripts.run_joint_ot import check_steps, check_updates, CHECK_STEPS, TRAIN_STEPS
from src.datasets.joint_ot_pairs import BLOCKS


def diagnostics(steps, checking):
    counts = dict(total_loss=steps, ot_loss=steps // 4, ot_grad_norm=steps // 4,
                  grad_norm=steps if checking else 12)
    return dict(updates=steps, train_step=steps, start_step=0, ot_updates=steps // 4,
                by_stimulus={block: steps // 12 for block in BLOCKS},
                stats={k: dict(count=n, min=1., max=2., mean=1.5) for k, n in counts.items()})


@pytest.mark.parametrize("steps,checking", [(12, True), (96, True), (149978, False)])
def test_gate(steps, checking):
    assert CHECK_STEPS == 96 and TRAIN_STEPS == 149978
    report = diagnostics(steps, checking)
    check_updates(report, steps, checking)
    report["stats"]["ot_grad_norm"]["min"] = 0.
    with pytest.raises(RuntimeError):
        check_updates(report, steps, checking)
    report = diagnostics(steps, checking)
    report["by_stimulus"][BLOCKS[1]] -= 1
    with pytest.raises(RuntimeError):
        check_updates(report, steps, checking)


def test_warm_timing_requires_correct_application(tmp_path):
    rows = []
    for i in range(1, 97):
        aux = i % 4 == 0
        pair = i // 4 - 1
        rows.append(dict(train_step=i, micro_batches=i*2, ot_pair_index=pair if aux else None,
                         ot_stimulus_index=pair % 3 if aux else None, ot_loss=4. if aux else None,
                         ot_weighted_loss=.4 if aux else 0., loss=2., total_loss=2.4 if aux else 2.,
                         step_seconds=50. if i <= 12 else (1.1 if aux else 1.), ot_seconds=.1 if aux else 0.))
    path = tmp_path / "steps.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    timing = check_steps(path)
    assert timing["ordinary"]["count"] == 63 and timing["with_ot"]["count"] == 21
    assert timing["with_ot"]["median"] == 1.1
    rows[7]["total_loss"] = 2.
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(RuntimeError):
        check_steps(path)
