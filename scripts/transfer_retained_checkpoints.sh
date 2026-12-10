#!/usr/bin/env bash
# This static transfer recipe has been retired by the artifact migration.
printf "%s\n" "Select checkpoint locations from artifacts/catalog/checkpoints.json." "For a portable folder, use python -m src.artifacts.packages plan/build; see docs/PACKAGES.md." "The original recipe is preserved in docs/history/TRANSFER_RETAINED_CHECKPOINTS.sh." "Transfer setup and execution are managed separately by the user." >&2
exit 2
