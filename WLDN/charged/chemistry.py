"""Full-inventory graph editing for explicit-H QMER inputs."""
from rdkit import Chem

def parse(s):
    p=Chem.SmilesParserParams();p.removeHs=False
    m=Chem.MolFromSmiles(s,p)
    if m is None: raise ValueError("Invalid molecular graph")
    return m

def identity(m):
    m=parse(m) if isinstance(m,str) else Chem.Mol(m)
    Chem.RemoveStereochemistry(m)
    for a in m.GetAtoms(): a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True,allHsExplicit=True)

def apply_edits(rmol, edits):
    m=Chem.RWMol(rmol); amap={a.GetAtomMapNum()-1:a.GetIdx() for a in m.GetAtoms()}
    types={1.:Chem.BondType.SINGLE,2.:Chem.BondType.DOUBLE,3.:Chem.BondType.TRIPLE,1.5:Chem.BondType.AROMATIC}
    seen=set()
    for x,y,t,kind in edits:
        target=(kind,min(x,y),max(x,y)) if kind=='b' else (kind,x)
        if target in seen: raise ValueError("Conflicting edits")
        seen.add(target)
        if kind=='b':
            if x==y: raise ValueError("Self bond")
            if m.GetBondBetweenAtoms(amap[x],amap[y]) is not None: m.RemoveBond(amap[x],amap[y])
            if t: m.AddBond(amap[x],amap[y],types[t])
        elif kind=='f':
            a=m.GetAtomWithIdx(amap[x]);a.SetFormalCharge(a.GetFormalCharge()+int(t))
        elif kind=='h': raise ValueError("Attached-H edits disabled: explicit H nodes only")
        else: raise ValueError(kind)
    # Existing non-aromatic bond types can retain aromatic flags after ring edits.
    for b in m.GetBonds(): b.SetIsAromatic(b.GetBondType()==Chem.BondType.AROMATIC)
    for a in m.GetAtoms():
        a.SetIsAromatic(any(b.GetBondType()==Chem.BondType.AROMATIC for b in a.GetBonds()))
        a.SetNumRadicalElectrons(0)
        a.SetNoImplicit(True)
    m.UpdatePropertyCache(strict=False)
    before=Chem.Mol(m)
    aromatic_pairs={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in m.GetBonds() if b.GetBondType()==Chem.BondType.AROMATIC}
    Chem.SanitizeMol(m)
    perceived={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in m.GetBonds() if b.GetBondType()==Chem.BondType.AROMATIC}
    if aromatic_pairs != perceived:
        # Ring-basis dependent re-perception can change a valid explicit aromatic
        # assignment in bridged systems. Validate a Kekule copy without changing
        # the caller-specified aromatic graph or consulting any target molecule.
        m=Chem.RWMol(before)
        flags=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
        Chem.SanitizeMol(m,sanitizeOps=flags)
        Chem.Kekulize(Chem.Mol(m),clearAromaticFlags=True)
    if m.GetNumAtoms()!=rmol.GetNumAtoms(): raise AssertionError("Atom inventory changed")
    return m
