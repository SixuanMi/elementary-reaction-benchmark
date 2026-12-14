"""R-only public input, preserving explicit H/isotopes/radicals; maps are metadata.

Requires the pinned RDKit runtime. No public-input function accepts a P label.
"""
import hashlib,json,ast
from rdkit import Chem
SCHEMA='qmer7-r-only-graph-v1'

def parse(smiles):
    p=Chem.SmilesParserParams();p.removeHs=False
    m=Chem.MolFromSmiles(smiles,p)
    if m is None:raise ValueError('SMILES failed sanitized parsing')
    return m

def atom_features(a):
    return [a.GetAtomicNum(),a.GetIsotope(),a.GetFormalCharge(),a.GetNumRadicalElectrons(),
            a.GetNumExplicitHs(),a.GetNumImplicitHs(),int(a.GetIsAromatic())]

def mapped_signature(m):
    atoms=sorted((a.GetAtomMapNum(),*atom_features(a)) for a in m.GetAtoms())
    bonds=sorted((min(b.GetBeginAtom().GetAtomMapNum(),b.GetEndAtom().GetAtomMapNum()),
                  max(b.GetBeginAtom().GetAtomMapNum(),b.GetEndAtom().GetAtomMapNum()),
                  b.GetBondTypeAsDouble()) for b in m.GetBonds())
    return atoms,bonds

def parse_atom_output_order(raw, natoms):
    # RDKit releases differ on whether the bracketed list has a trailing comma.
    # literal_eval handles both forms without evaluating executable code.
    order=ast.literal_eval(raw)
    if not isinstance(order,list) or any(type(i) is not int for i in order):
        raise ValueError('Atom output order must be an integer list')
    if sorted(order)!=list(range(natoms)):
        raise ValueError('Atom output order is not a complete permutation')
    return order

def canonical_graph(m):
    x=Chem.Mol(m);Chem.RemoveStereochemistry(x)
    for a in x.GetAtoms():a.SetAtomMapNum(0)
    s=Chem.MolToSmiles(x,canonical=True,isomericSmiles=True,allHsExplicit=True)
    order=parse_atom_output_order(x.GetProp('_smilesAtomOutputOrder'), x.GetNumAtoms())
    y=parse(s)
    # Compare every original atom in actual SMILES output order to its readback.
    # This detects silent loss of a radical or isotope, not just total inventory.
    assert len(order)==x.GetNumAtoms()==y.GetNumAtoms()
    atoms=[atom_features(x.GetAtomWithIdx(i)) for i in order]
    assert atoms==[atom_features(a) for a in y.GetAtoms()], 'per-atom state changed in map-free roundtrip'
    inverse={old:new for new,old in enumerate(order)}
    bonds=sorted([min(inverse[b.GetBeginAtomIdx()],inverse[b.GetEndAtomIdx()]),
                  max(inverse[b.GetBeginAtomIdx()],inverse[b.GetEndAtomIdx()]),b.GetBondTypeAsDouble()]
                 for b in x.GetBonds())
    actual=sorted([min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),b.GetBondTypeAsDouble()] for b in y.GetBonds())
    assert bonds==actual,'bond graph changed in map-free roundtrip'
    return {'schema':SCHEMA,'smiles':s,'atoms':atoms,'bonds':bonds}

def input_hash(public_input):
    return hashlib.sha256(json.dumps(public_input,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def build_query_input(R_smiles):
    """Only R enters this function; atom-map labels are never model features."""
    return canonical_graph(parse(R_smiles))

def align_archived_pair(R_mapped,P_mapped,query_canonical_smiles):
    """Return fixed R input and P alignment to its atom indices, from R only.

    The public graph must use build_query_input(query_canonical_smiles). The
    bookkeeping maps on returned SMILES are atom indices+1, not learned features.
    Symmetry tie-breaking uses the original R traversal only, never the P graph.
    """
    r=parse(R_mapped);p=parse(P_mapped);template=parse(query_canonical_smiles)
    public=canonical_graph(r)
    assert public['smiles']==query_canonical_smiles
    assert all(a.GetAtomMapNum()>0 for a in r.GetAtoms())
    maps=[a.GetAtomMapNum() for a in r.GetAtoms()];assert len(set(maps))==len(maps)
    assert sorted((a.GetAtomMapNum(),a.GetAtomicNum(),a.GetIsotope()) for a in r.GetAtoms())==sorted((a.GetAtomMapNum(),a.GetAtomicNum(),a.GetIsotope()) for a in p.GetAtoms())
    x=Chem.Mol(r)
    for a in x.GetAtoms():a.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(x)
    # Match order depends only on template and R; P is consulted after this.
    match=x.GetSubstructMatch(template,useChirality=False)
    assert len(match)==template.GetNumAtoms()==x.GetNumAtoms()
    assert all(atom_features(template.GetAtomWithIdx(i))==atom_features(x.GetAtomWithIdx(j)) for i,j in enumerate(match))
    old_map_to_input={r.GetAtomWithIdx(old).GetAtomMapNum():i for i,old in enumerate(match)}
    for a in p.GetAtoms():a.SetAtomMapNum(old_map_to_input[a.GetAtomMapNum()]+1)
    Chem.RemoveStereochemistry(p)
    fixed=Chem.Mol(template)
    for i,a in enumerate(fixed.GetAtoms()):a.SetAtomMapNum(i+1)
    return {'public_input':public,'input_sha256':input_hash(public),
            'R_bookkeeping_smiles':Chem.MolToSmiles(fixed,canonical=False,isomericSmiles=True,allHsExplicit=True),
            'P_aligned_smiles':Chem.MolToSmiles(p,canonical=True,isomericSmiles=True,allHsExplicit=True),
            'original_R_atom_map_to_input_atom':old_map_to_input}
