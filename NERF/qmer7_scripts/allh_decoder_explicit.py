"""All-H explicit serialization decoder derived from upstream utils.result2mol.

Leaves upstream utils.py and historical audit_rdkit20260301_20261109/audit.py
untouched so all historical SHA-256 provenance checks remain valid.

Changes relative to upstream utils.result2mol:
1. a.SetNoImplicit(True) when creating each atom (same as allh_decoder).
2. Chem.MolToSmiles(mol, allHsExplicit=True) so under-coordinated heavy atoms
   are serialized in bracket notation (e.g. [O]) rather than bare organic-subset
   symbols that RDKit would silently backfill with implicit hydrogens on re-parse.
"""
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils
from utils import result2mol

_src = inspect.getsource(result2mol)
assert "def result2mol(" in _src
assert "a = Chem.Atom(element[i])" in _src
assert "smile = Chem.MolToSmiles(mol)" in _src

_explicit_src = (
    _src.replace("def result2mol(", "def result2mol_allh_explicit(")
    .replace("a = Chem.Atom(element[i])", "a = Chem.Atom(element[i]); a.SetNoImplicit(True)")
    .replace("smile = Chem.MolToSmiles(mol)", "smile = Chem.MolToSmiles(mol, allHsExplicit=True)")
)
_ns = dict(vars(utils))
exec(_explicit_src, _ns)
allh_decoder_explicit = _ns["result2mol_allh_explicit"]
