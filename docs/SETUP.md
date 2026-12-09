# Environment and setup

Use the root [requirements.txt](../requirements.txt) for NuCLR, extraction,
analysis, ZEN decoding, and W&B tools. The separate ZEN, migration, and PARCC
requirements files have been consolidated into it.

## Supported environment target

- Python 3.12 on Linux x86_64, with a project-local `.venv`.
- PyTorch 2.10.0 and xFormers 0.0.34 with the CUDA 12 wheel dependencies pinned
  in `requirements.txt`. GPU execution also needs a compatible NVIDIA driver.
- The file retains exact package versions and Git commits from the PARCC
  snapshot, plus the ZEN pilot's torchmetrics/lightning-utilities versions
  and the previously selected W&B report tools.
- CPU analysis uses the same environment; it does not require a separate
  requirements file. The supported training path requires a GPU.

The consolidation changes installation instructions, not existing environments.
A fresh combined install remains unverified; migration runtime checks use the
existing Betty environment. Workstation validation is separate work. Do not
claim that matching versions alone establish CUDA or numerical compatibility.

## Installation

On a host/resource authorized for installation and execution:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

An existing `uv` installation may instead install the same file with
`uv pip install --python .venv/bin/python -r requirements.txt`.
Do not replace an environment that an active run is using.

On Betty, do not execute these commands, numerical checks, or tests on the login
node. The user supplied existing allocation 11966481 for this migration.
Validation must cover relevant imports, config
composition, and bounded training/extraction/decoding checks on suitable resources.

Legacy ZEN runs used a `.validation-deps/zen-venv` overlay for torchmetrics.
Keep their frozen launch environments intact. Fresh installs should use the
consolidated environment instead of adding another overlay.

## Data and host configuration

Source data are external to this repository. Choose the registry and release
appropriate to the experiment, and verify local availability before execution.
The held-out sessions and QC rules are part of the scientific input.

- PARCC presets use shared lab data. Current held-out/QC presets are summarized
  in [Pretraining](PRETRAINING.md); older all-session configurations are distinct
  experiments, not interchangeable defaults.
- Workstation registries use workstation-local paths. `/home/jposchl/...` paths
  recorded there must not be interpreted as existing Betty files.
- Keep credentials in the established environment/credential store. Do not
  record secrets in run configuration, documentation, or source snapshots.

W&B uses `pretraining` for NuCLR and ZEN training and `analysis` for extraction
and downstream work. See [WORKFLOW.md](WORKFLOW.md) for tracking and retention.
