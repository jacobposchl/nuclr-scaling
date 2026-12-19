"""NuCLR process settings. Import this module before importing torch."""

import os
import re


def configure_nuclr_allocator():
    """Use expandable CUDA segments as retained neuron counts change between passes."""
    config = os.getenv("PYTORCH_ALLOC_CONF") or os.getenv("PYTORCH_CUDA_ALLOC_CONF", "")
    # Preserve other options, including comma-separated subdivision lists.
    key = r"(^|,)\s*expandable_segments\s*:\s*[^,]*"
    if re.search(key, config):
        config = re.sub(key, r"\1expandable_segments:True", config)
    else:
        config = ",".join(filter(None, (config, "expandable_segments:True")))
    os.environ["PYTORCH_ALLOC_CONF"] = config
    if "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = config
