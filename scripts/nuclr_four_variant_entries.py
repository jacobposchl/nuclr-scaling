"""Verified E10 collection identities for the four standard NuCLR variants."""
import json

from scripts.compare_95m_model_sizes import data_recipe
from scripts.compare_e10_single_scaled import WORKS, load_entry

MODELS = ('NuCLR 10M single', 'NuCLR 10M scaled', 'NuCLR 42M scaled', 'NuCLR 95M scaled')
DIMENSIONS = (256, 256, 512, 768)


def build_entries(store, root, datasets=None):
    result = {}
    for dataset in (list(WORKS) if datasets is None else datasets):
        single, _, short = WORKS[dataset]
        locations = [(single, f'NuCLR-{short}-only-E10'),
                     ('nuclr-and-rd-all-checkpoints', 'NuCLR-E10'),
                     ('nuclr-42m-e10-all-datasets', 'NuCLR-42M-E10'),
                     ('nuclr-95m-standard-e5-e10-e20-fused-means', 'NuCLR-95M-standard-E10')]
        entries = [dict(load_entry(root, work, label, model), epoch=10, dimension=dim)
                   for (work, label), model, dim in zip(locations, MODELS, DIMENSIONS)]
        reference = data_recipe(entries[0]['recipe'], dataset)
        for number, entry in enumerate(entries):
            training = store.read('checkpoints', entry['checkpoint_id'], verify=False)['recipe']['training']
            family = 'NuCLR-95M-standard' if number == 3 else 'NuCLR'
            if training['completed_epochs'] != 10 or training['family'] != family:
                raise ValueError('Wrong checkpoint epoch or model family')
            if 'embedding_layout' in entry['recipe'] or data_recipe(entry['recipe'], dataset) != reference:
                raise ValueError('Incompatible input data, pooling, precision or model variant')
            index = json.loads((store.path('collections', entry['collection_id']) / 'index.json').read_text())
            if index['dimension'] != entry['dimension']:
                raise ValueError('Wrong embedding dimension')
        result[dataset] = entries
    return result
