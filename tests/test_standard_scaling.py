"""Guard the matched-data, standard-sampling architecture experiment."""

from pathlib import Path
import tempfile
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from scripts.validate_standard_scaling import ARCHITECTURES, BASELINE, validate
from scripts.run_standard_scaling_job import resume_checkpoint


class StandardScalingTests(unittest.TestCase):
    def configs(self, name):
        with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base="1.2"):
            return compose(config_name=name), compose(config_name=BASELINE)

    def test_parameter_budgets_and_matching_scientific_settings(self):
        for name in ARCHITECTURES:
            with self.subTest(config=name):
                cfg, baseline = self.configs(name)
                result = validate(cfg, baseline, name)
                self.assertEqual(result["loss_weighting"], "positive_matches")
                self.assertEqual(result["blocks"], 40 if "depth" in name else 10)

    def test_rejects_equal_probe_weighting(self):
        name = next(iter(ARCHITECTURES))
        cfg, baseline = self.configs(name)
        OmegaConf.update(cfg, "loss.weighting", "equal_probe", force_add=True)
        with self.assertRaises(AssertionError):
            validate(cfg, baseline, name)

    def test_rejects_changed_data_or_training_schedule(self):
        name = next(iter(ARCHITECTURES))
        for key, value in (("samples_per_recording", 100), ("views.duration", 40),
                           ("lr.peak", .001), ("num_epochs", 10)):
            with self.subTest(key=key):
                cfg, baseline = self.configs(name)
                OmegaConf.update(cfg, key, value)
                with self.assertRaises(AssertionError):
                    validate(cfg, baseline, name)

    def test_resume_requires_existing_completed_checkpoint(self):
        self.assertIsNone(resume_checkpoint(dict(state="complete", completed_epochs=30), 30))
        for status in (dict(state="failed"), dict(state="running"),
                       dict(state="complete", completed_epochs=20)):
            with self.subTest(status=status), self.assertRaises(RuntimeError):
                resume_checkpoint(status, 30)
        with tempfile.NamedTemporaryFile() as checkpoint:
            self.assertEqual(resume_checkpoint(dict(state="interrupted", completed_epochs=5,
                                                   last_completed_checkpoint=checkpoint.name), 30),
                             str(Path(checkpoint.name).resolve()))


if __name__ == "__main__":
    unittest.main()
