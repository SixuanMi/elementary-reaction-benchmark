"""Frozen QMER-7 source, streamed without changing labels or splits."""
import csv
import gzip
import json
import os
from pathlib import Path

import pandas as pd
from src.datasets import Dataset

DEFAULT_SOURCE = os.environ.get('QMER_SOURCE', './data/qmer7')
EXPECTED_ROWS = {'train': 2808778, 'val': 351080, 'test': 351114}


class Qmer7(Dataset):
    key = 'qmer7'

    @property
    def source(self):
        return Path(os.environ.get('QMER_SOURCE', DEFAULT_SOURCE))

    def rows(self, split):
        if split not in EXPECTED_ROWS and split != 'endpoints':
            raise ValueError(split)
        with gzip.open(self.source / (split + '.csv.gz'), 'rt') as f:
            for row in csv.DictReader(f):
                if split != 'endpoints' and row['split'] != split:
                    raise ValueError('split_mismatch')
                yield row

    def acquire(self):
        # No download, new split, target editing, or copying multi-GB input tables.
        for name in (*EXPECTED_ROWS, 'endpoints'):
            if not (self.source / (name + '.csv.gz')).is_file():
                raise FileNotFoundError(name)
        Path(self.dir, 'source.json').write_text(json.dumps({
            'source': str(self.source), 'expected_rows': EXPECTED_ROWS,
            'files_sha256': json.loads((self.source / 'FILES_SHA256.json').read_text())}, indent=2))

    def is_acquired(self):
        return all((self.source / (s + '.csv.gz')).is_file() for s in EXPECTED_ROWS)

    def load_x(self):
        return pd.DataFrame({'substrates': r['R_smiles'], 'product': r['P_smiles'],
                             'record_id': r['record_id']} for s in EXPECTED_ROWS for r in self.rows(s))

    def load_metadata(self):
        return pd.DataFrame({'record_id': r['record_id'], 'split': s}
                            for s in EXPECTED_ROWS for r in self.rows(s))
