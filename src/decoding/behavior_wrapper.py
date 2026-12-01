"""Handle batches whose short-context samples were all rejected by ZEN."""

from src.datasets.behavior_wrapper import BehaviorDatasetWrapper


class ZenBehaviorDatasetWrapper(BehaviorDatasetWrapper):
    @staticmethod
    def collate_fn(data):
        if not any(sample is not None for sample in data):
            return None
        return BehaviorDatasetWrapper.collate_fn(data)
