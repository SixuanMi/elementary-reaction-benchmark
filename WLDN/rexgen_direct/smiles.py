import os
from rdkit import Chem

from rexgen_direct.qmer_settings import QMER_MAX_BOND_EDITS, check_rdkit_version

qmer_mode = os.environ.get("WLDN_KEEP_H", "1") == "1"
DEFAULT_MAX_BOND_EDITS = int(os.environ.get("WLDN_KMAX", QMER_MAX_BOND_EDITS if qmer_mode else 5))
if DEFAULT_MAX_BOND_EDITS < 1:
    raise ValueError("WLDN_KMAX must be positive")
if qmer_mode:
    check_rdkit_version()
    _params = Chem.SmilesParserParams()
    _params.removeHs = False
    def parse_smiles(text):
        return Chem.MolFromSmiles(text, _params)
else:
    parse_smiles = Chem.MolFromSmiles
