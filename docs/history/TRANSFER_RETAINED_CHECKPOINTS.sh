#!/usr/bin/env bash
# Run from Betty with SSH access to the destination workstation.
# Copy the 12 distinct retained checkpoints; baseline last.pt duplicates epoch 30.
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
destination='jposchl@158.130.109.162'
destination_dir='/home/jposchl/nuclr-scaling/transferred_ckpts'
baseline="$project_root/runs/allen-ibl-parcc-30epochs-compiled-20261123/checkpoints/gz0dvh7u"
rate="$project_root/runs/allen-ibl-parcc-rate-separated-30epochs-20261123/checkpoints/vo4iw3xj"

sources=()
names=()
for epoch in 5 10 15 20 25 30; do
    sources+=("$baseline/epoch_${epoch}.pt")
    names+=("baseline_epoch_${epoch}.pt")
done
for epoch in 5 10 15 20 25; do
    sources+=("$rate/epoch_${epoch}.pt")
    names+=("firing_rate_epoch_${epoch}.pt")
done
sources+=("$rate/last.pt")
names+=("firing_rate_epoch_29.pt")

for source in "${sources[@]}"; do
    [[ -r "$source" ]] || { printf 'Cannot read checkpoint: %s\n' "$source" >&2; exit 1; }
done

ssh "$destination" "mkdir -p -- '$destination_dir'"
for index in "${!sources[@]}"; do
    source=${sources[$index]}
    name=${names[$index]}
    temporary="$destination_dir/.${name}.upload.$$"
    printf 'Uploading %s (%s/12)\n' "$name" "$((index + 1))"
    # Publish only after scp succeeds and the received byte count matches.
    scp -p "$source" "$destination:$temporary"
    expected=$(stat -c %s -- "$source")
    received=$(ssh "$destination" "stat -c %s -- '$temporary'")
    if [[ "$received" != "$expected" ]]; then
        printf 'Size mismatch for %s; temporary upload left at %s\n' "$name" "$temporary" >&2
        exit 1
    fi
    ssh "$destination" "mv -f -- '$temporary' '$destination_dir/$name'"
done
printf 'Transferred all 12 checkpoints to %s:%s/\n' "$destination" "$destination_dir"
