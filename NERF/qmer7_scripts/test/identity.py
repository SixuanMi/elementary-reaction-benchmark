import collections
from rdkit import Chem
from audit import common as public
def identity(mol):
    """Map/stereo independent, full system identity; preserve H and multiplicity."""
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    # Reconstruct target and generated graphs through the same sanitized SMILES
    # parser before identity comparison. This removes construction-path state
    # without changing model inputs, actions, or beam ranking.
    serialized = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True,
                                  allHsExplicit=True)
    m = public.parse(serialized)  # removeHs=False; invalid chemistry still raises
    Chem.SanitizeMol(m)
    m = Chem.AddHs(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True, allHsExplicit=True)

def inventory(m):
    x = Chem.AddHs(Chem.Mol(m))
    return (collections.Counter((a.GetAtomicNum(), a.GetIsotope()) for a in x.GetAtoms()),
            sum(a.GetFormalCharge() for a in x.GetAtoms()))

