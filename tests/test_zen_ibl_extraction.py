"""Small CPU checks of ZEN IBL extraction using the actual dataset and sampler."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch
from torch_brain.batching import collate
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries

from scripts.extract_zen_ibl import extract, sampling_intervals, zen_tokenize
from src.artifacts.store import file_digest
from src.models.unit_encoders.emb_table import EmbTable
from src.models.unit_encoders.nuclr import NuCLR
from src.utils.run_resources import init_tensor_worker


def recording(rid, regime):
    prefix = "pretrain_" if regime == "pretrain" else "ts1_"
    domains = {prefix + "train_domain": Interval(0., 4.5), prefix + "val_domain": Interval(6., 8.)}
    if regime == "eval":
        domains.update(ts1_test_domain=Interval(9., 12.), ts2_train_domain=Interval(9., 12.))
    return Data(
        domain=Interval(0., 12.), session=Data(id=rid),
        units=ArrayDict(id=np.array(["c", "a", "b", "d"]),
                        probe_id=np.array(["Z", "Z", "A", "F"]),
                        qc_neural=np.array(["PASS", "PASS", "WARNING", "FAIL"])),
        spikes=IrregularTimeSeries(
            domain=Interval(0., 12.),
            timestamps=np.array([.25, 1.25, 1.5, 2.3, 4.25, 5.1, 7.5, 9.2]),
            unit_index=np.array([0, 1, 3, 2, 0, 0, 2, 1])),
        **domains,
    )


def tiny_model():
    cfg = dict(ctx_duration=2., latent_step=1., bin_size=.25, dim=16, self_heads=2,
               dim_head=8, lin_dropout=.3, t_layers=1, st_layers=1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        return NuCLR(**cfg).eval(), cfg


class ZenIBLExtractionTests(unittest.TestCase):
    def test_long_job_tmpdir_falls_back_for_linux_worker_sockets(self):
        with patch("sys.platform", "linux"), patch.object(tempfile, "tempdir", "/tmp/job"):
            init_tensor_worker(0)
            self.assertEqual(tempfile.gettempdir(), "/tmp/job")
            tempfile.tempdir = "/home/jposchl/eden-runs/nuclr-scaling/" + "a" * 32 + "/output"
            init_tensor_worker(0)
            self.assertEqual(tempfile.gettempdir(), "/tmp")

    def test_original_schema_clips_to_spikes_and_rejects_test_overlap(self):
        rec = SimpleNamespace(
            session=SimpleNamespace(id="r"), spikes=SimpleNamespace(domain=Interval(1., 11.)),
            train_domain=Interval(0., 4.), val_domain=Interval(5., 8.), test_domain=Interval(9., 12.))
        ds = SimpleNamespace(schema="zen", regime="eval", recording_ids=["r"],
                             get_recording=lambda rid: rec)
        _, audit = sampling_intervals(ds)
        self.assertEqual(audit["r"]["intervals"], [[1., 4.], [5., 8.]])
        rec.test_domain = Interval(7., 9.)
        with self.assertRaisesRegex(ValueError, "overlaps test"):
            sampling_intervals(ds)

    def test_reference_sorts_probe_counts_while_preserving_unit_rows(self):
        model, _ = tiny_model()
        data = recording("a", "pretrain").slice(0., 2.)
        tokens = collate([zen_tokenize(data, model=model)])
        self.assertEqual(tokens["spax_seqlen"].tolist(), [1, 1, 2])
        self.assertEqual(tokens["bins"].sum(1).tolist(), [1, 1, 0, 1])

    def test_checkpoint_to_two_tables_with_reference_windowing_and_qc(self):
        model, cfg = tiny_model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "checkpoint.pt"
            cfg["_target_"] = "src.models.unit_encoders.nuclr.NuCLR"
            torch.save({"cfg": OmegaConf.create({"model": cfg}), "model_state_dict": model.state_dict()}, ckpt)
            for regime in ("pretrain", "eval"):
                folder = root / "ibl_brain_wide_bench_2026" / regime
                folder.mkdir(parents=True)
                with h5py.File(folder / f"{regime}.h5", "w") as handle:
                    recording(regime, regime).to_hdf5(handle)

            args = SimpleNamespace(ckpt=ckpt, out=root / "means.pt", data_root=root, schema="bwb_v0.1.0",
                                   step_frac=.5, batch_size=2, num_workers=0, precision="fp32")
            # Only the recording lists are reduced. Use the production transforms,
            # single-view wrapper, collator, sampler, encoder and FP64 collector.
            with patch("src.datasets.ibl_benchmark.ibl_benchmark._get_neural_qc_recording_list",
                       side_effect=lambda regime: [regime]):
                extract(args, torch.device("cpu"))
            cache = torch.load(args.out, weights_only=False)
            report = json.loads((root / "means.pt.json").read_text())
            self.assertEqual(report["cache_sha256"], file_digest(args.out))
            self.assertEqual(report["checkpoint_sha256"], file_digest(ckpt))
            self.assertEqual(cache["meta"], {"ckpt": str(ckpt), "domains": "train+val",
                                             "window_length": 2., "step": 1., "dataset": "IBLBrainWideBench2026"})

            # Last train window is anchored to the end at 4.5. No windows
            # cross the gap or use the interleaved ts2 train or ts1 test spikes.
            bins = torch.zeros(5, 3, 8, dtype=torch.int16)
            for win, start in enumerate([0., 1., 2., 2.5, 6.]):
                for t, unit in [(.25, 0), (1.25, 1), (2.3, 2), (4.25, 0), (7.5, 2)]:
                    if start <= t < start + 2.:
                        bins[win, unit, int((t - start) * 4)] += 1
            with torch.inference_mode():
                z = model(bins.reshape(-1, 8), torch.tensor([1, 2] * 5))
            expected = z.double().reshape(5, 3, -1).mean(0)[[1, 2, 0]]
            table = EmbTable(embs_path=args.out, missing_policy="zero", reference_ibl_cache=True)
            self.assertEqual(table.provenance["sha256"], report["cache_sha256"])
            for regime, key in [("pretrain", "train"), ("eval", "eval")]:
                rows = cache[key + "_embs"]
                self.assertEqual(cache[key + "_uids"].tolist(), [f"{regime}/{u}" for u in "abcd"])
                self.assertEqual(rows.dtype, torch.float64)
                self.assertTrue(torch.isnan(rows[3]).all())
                torch.testing.assert_close(rows[:3], expected, rtol=1e-5, atol=1e-6)
                units = ArrayDict(id=np.array([f"{regime}/b", f"{regime}/d", "absent"]))
                lookup = table(**collate([table.tokenize(Data(units=units))]))
                torch.testing.assert_close(lookup[0], rows[1].float())
                self.assertEqual(int(lookup[1:].count_nonzero()), 0)
                self.assertEqual(report["regimes"][regime]["observations_per_row"], [5, 5, 5, 0])
            with self.assertRaises(FileExistsError):
                extract(args, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
