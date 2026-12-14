"""One-based QMER bond/charge actions and their shared full-inventory decoder."""
from dataclasses import dataclass
import importlib.util
import math
from numbers import Integral
from pathlib import Path

from rdkit import Chem

CHEMISTRY_PATH = Path(__file__).resolve().parent / "chemistry.py"
_spec = importlib.util.spec_from_file_location("qmer_wldn_chemistry", CHEMISTRY_PATH)
_chem = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_chem)
parse = _chem.parse
identity = _chem.identity

BOND_ORDERS = (0., 1., 2., 3., 1.5)
CHARGE_DELTAS = (-3, -2, -1, 1, 2, 3)
MAX_BONDS = 15
MAX_CHARGES = 7


def _map_id(i):
    if isinstance(i, bool) or not isinstance(i, Integral) or i < 1:
        raise ValueError(f"Invalid one-based atom map: {i}")
    return int(i)


def _bond(i, j, order):
    i, j = _map_id(i), _map_id(j)
    if i == j or isinstance(order, bool) or order not in BOND_ORDERS:
        raise ValueError(f"Invalid bond action: {(i, j, order)}")
    return min(i, j), max(i, j), float(order)


def _charge(i, delta):
    i = _map_id(i)
    if isinstance(delta, bool) or delta not in CHARGE_DELTAS:
        raise ValueError(f"Invalid charge action: {(i, delta)}")
    return i, int(delta)


@dataclass(frozen=True)
class Edits:
    bonds: tuple = ()
    charges: tuple = ()

    def __post_init__(self):
        bonds = tuple(sorted(_bond(*item) for item in self.bonds))
        charges = tuple(sorted(_charge(*item) for item in self.charges))
        if len(bonds) > MAX_BONDS or len(charges) > MAX_CHARGES:
            raise ValueError("QMER edit count exceeds the configured vocabulary")
        if len({(i,j) for i,j,_ in bonds}) != len(bonds) or len({i for i,_ in charges}) != len(charges):
            raise ValueError("Two actions target the same bond or atom charge")
        object.__setattr__(self, "bonds", bonds)
        object.__setattr__(self, "charges", charges)

    def as_dict(self):
        return {"bonds": [list(b) for b in self.bonds], "charges": [list(q) for q in self.charges]}


def parse_label(text):
    """Read the prepared WLDN B/H/Q label. Mapped hydrogen nodes participate in bonds."""
    b, h, q = text.split("/")
    if h:
        raise ValueError("Attached-H labels are outside the explicit-H project vocabulary")
    bonds = []
    for item in b.split(";") if b else ():
        i, j, t = item.split("-")
        bonds.append((int(i), int(j), float(t)))
    charges = []
    for item in q.split(";") if q else ():
        i, delta = item.split(":")
        charges.append((int(i), float(delta)))
    return Edits(bonds, charges)


def _winning_actions(scores, normalize, threshold, cap):
    by_site = {}
    for *raw_action, raw_score in scores:
        action = normalize(*raw_action)
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError("Action score must be finite")
        if score <= threshold:
            continue
        site = action[:-1]
        item = (-score, action)
        if site not in by_site or item < by_site[site]:
            by_site[site] = item
    return tuple(action for _, action in sorted(by_site.values())[:cap])


def direct_edit(bond_scores, charge_scores, threshold=0.0):
    """Select best above-threshold logit per site; resolve ties lexicographically."""
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    return Edits(_winning_actions(bond_scores, _bond, threshold, MAX_BONDS),
                 _winning_actions(charge_scores, _charge, threshold, MAX_CHARGES))


def decode(reactant, edits):
    """Apply predicted actions to all reactant atoms; return a sanitized, atom-mapped Mol."""
    mol = parse(reactant) if isinstance(reactant, str) else reactant
    if not isinstance(mol, Chem.Mol) or not isinstance(edits, Edits):
        raise TypeError("Expected an RDKit reactant or SMILES and an Edits object")
    if sum(delta for _, delta in edits.charges):
        raise ValueError("Predicted edits violate QMER total formal charge conservation")
    maps = {atom.GetAtomMapNum() for atom in mol.GetAtoms()}
    if 0 in maps or len(maps) != mol.GetNumAtoms():
        raise ValueError("Reactant requires unique positive atom maps")
    actions = []
    for i,j,t in edits.bonds:
        if i not in maps or j not in maps:
            raise ValueError("Missing atom map in predicted bond edit")
        actions.append((i-1, j-1, t, "b"))
    for i,d in edits.charges:
        if i not in maps:
            raise ValueError("Missing atom map in predicted charge edit")
        actions.append((i-1, i-1, d, "f"))
    return _chem.apply_edits(mol, actions)
