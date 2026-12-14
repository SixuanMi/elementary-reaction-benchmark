"""Try alternative target graph encodings using the released model's bond and aromatic classes."""
import torch
from rdkit import Chem
from qmer import public, oracle, supervised


def candidates(row):
    ex = supervised(row)
    target = public.parse(public.align_archived_pair(row["R_smiles"], row["P_smiles"],
                                                     row["R_unmapped_smiles"])["P_aligned_smiles"])
    n = target.GetNumAtoms()
    canonical = [a.GetIdx() for a in sorted(target.GetAtoms(), key=lambda a: a.GetAtomMapNum())]
    for name, order, aromatic in (
        ("input-order Kekule", canonical, False),
        ("reverse input-order Kekule", canonical[::-1], False),
        ("aromatic atom flags", canonical, True),
    ):
        mol = Chem.RenumberAtoms(target, order)
        if not aromatic:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        neighbors = [[] for _ in range(n)]
        flags = torch.zeros(n, dtype=torch.long)
        for atom in mol.GetAtoms():
            flags[atom.GetAtomMapNum()-1] = int(atom.GetIsAromatic())
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtom().GetAtomMapNum()-1, bond.GetEndAtom().GetAtomMapNum()-1
            k = 1 if bond.GetIsAromatic() else bond.GetBondTypeAsDouble()
            if k not in (1, 2, 3):
                break
            neighbors[a].extend([b] * int(k))
            neighbors[b].extend([a] * int(k))
        else:
            if all(len(x) <= 6 for x in neighbors):
                slots = torch.tensor([x + [i]*(6-len(x)) for i,x in enumerate(neighbors)])
                yield name, dict(ex, product_aromas=flags, product_bonds=slots)


def first_exact(row):
    for name, example in candidates(row):
        try:
            if oracle(example) == row["P_unmapped_smiles"]:
                return name, example
        except (RuntimeError, ValueError, AssertionError):
            continue
    return None, None
