"""QMER inputs for the fixed SynBridge forward model."""
from pathlib import Path
import sys
import torch
from rdkit import Chem

import os
WORK = Path(os.environ.get('SYNBRIDGE_ROOT', str(Path(__file__).resolve().parents[2])))
SHARED = Path(os.environ.get('QMER_SHARED_DIR', str(WORK.parent / 'shared')))
ID = Path(os.environ.get('QMER_ID_DIR', str(WORK / 'data/id')))
OOD = Path(os.environ.get('QMER_OOD_DIR', str(WORK / 'data/ood')))
sys.path[:0] = [str(SHARED), str(WORK)]
import r_only_adapter as public
from synflow.chem.constants import get_element_type
from synflow.chem.utils import result2mol
from synflow.data.collate import collate_1d_features, collate_tokens, collate_padding_masks
from synflow.models.diffusion.utils import transform_to_adjacency

def graph(mol, order, prefix):
    n = mol.GetNumAtoms()
    if sorted(order) != list(range(n)) or n >= 192:
        raise ValueError("Unsupported inventory/length")
    mol = Chem.Mol(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    elements, charges, segments = [0]*n, [0]*n, [0]*n
    neighbors = [[] for _ in range(n)]
    for segment, frag in enumerate(Chem.GetMolFrags(mol), 1):
        if segment >= 30:
            raise ValueError("Segment embedding range")
        for i in frag:
            atom = mol.GetAtomWithIdx(i)
            idx = order[i]
            elements[idx] = atom.GetAtomicNum()
            charges[idx] = atom.GetFormalCharge()
            segments[idx] = segment
            if not get_element_type(elements[idx]) or abs(charges[idx]) > 6:
                raise ValueError("Atom class outside model vocabulary")
    for bond in mol.GetBonds():
        i,j = order[bond.GetBeginAtomIdx()],order[bond.GetEndAtomIdx()]
        k = bond.GetBondTypeAsDouble()
        if k not in (1,2,3):
            raise ValueError("Unsupported bond")
        neighbors[i].extend([j]*int(k))
        neighbors[j].extend([i]*int(k))
    if any(len(row)>6 for row in neighbors):
        raise ValueError("More than six bond slots")
    fields = dict(elements=elements, charges=charges, segments=segments,
                  aromas=[0]*n, element_types=[get_element_type(x) for x in elements],
                  bonds=[row+[i]*(6-len(row)) for i,row in enumerate(neighbors)])
    output = {prefix+'_'+k: torch.tensor(v,dtype=torch.long) for k,v in fields.items()}
    output[prefix+'_masks'] = torch.zeros(n,dtype=torch.bool)
    return output

def source(smiles):
    mol = public.parse(public.build_query_input(smiles)['smiles'])
    n = mol.GetNumAtoms()
    fields = graph(mol, list(range(n)), 'reactant')
    fields.update(elements=fields['reactant_elements'],padding_masks=torch.zeros(n,dtype=torch.bool),
                  reactant_flags=torch.ones(n,dtype=torch.long))
    return fields

def supervised(row):
    aligned = public.align_archived_pair(row['R_smiles'],row['P_smiles'],row['R_unmapped_smiles'])
    fields = source(row['R_unmapped_smiles'])
    mol = public.parse(aligned['P_aligned_smiles'])
    fields.update(graph(mol,[a.GetAtomMapNum()-1 for a in mol.GetAtoms()],'product'))
    assert torch.equal(fields['elements'],fields['product_elements'])
    return fields

def batch(rows):
    result = {}
    for k in rows[0]:
        pad = collate_padding_masks if k.endswith('masks') else collate_1d_features if k.endswith('bonds') else collate_tokens
        result[k] = pad([r[k] for r in rows],192)
    return result

def decode(elements, mask, bonds, aromas, charges):
    valid_mask = mask.ne(1).cpu()
    elem_list = elements.cpu().tolist()
    charge_list = charges.cpu().tolist()
    aroma_list = aromas.cpu().tolist()
    bond = bonds.cpu()
    if bond.ndim == 3:
        bond = bond.argmax(dim=-1)

    mol = Chem.RWMol()
    node_to_idx = {}
    for i, keep in enumerate(valid_mask.tolist()):
        if not keep:
            continue
        a = Chem.Atom(int(elem_list[i]))
        a.SetNoImplicit(True)
        node_to_idx[i] = mol.AddAtom(a)
    if not node_to_idx:
        return None

    bond_indices = torch.nonzero(bond, as_tuple=False)
    if bond_indices.numel() > 0:
        keep_edges = valid_mask[bond_indices[:, 0]] & valid_mask[bond_indices[:, 1]] & (bond_indices[:, 0] < bond_indices[:, 1])
        for i, j in bond_indices[keep_edges].tolist():
            order = int(bond[i, j])
            if order == 1:
                btype = Chem.rdchem.BondType.AROMATIC if (aroma_list[i] == aroma_list[j] and aroma_list[i] > 0) else Chem.rdchem.BondType.SINGLE
            elif order == 2:
                btype = Chem.rdchem.BondType.DOUBLE
            elif order == 3:
                btype = Chem.rdchem.BondType.TRIPLE
            else:
                continue
            mol.AddBond(node_to_idx[i], node_to_idx[j], btype)

    for i, item in enumerate(charge_list):
        if i in node_to_idx and item != 0:
            mol.GetAtomWithIdx(node_to_idx[i]).SetFormalCharge(int(item))

    mol = mol.GetMol()
    try:
        Chem.SanitizeMol(mol)
        return public.canonical_graph(mol)['smiles']
    except (ValueError, RuntimeError, AssertionError):
        return None

def oracle(row):
    n = len(row['elements'])
    adj = transform_to_adjacency(row['product_bonds'][None],remove_self_loops=True)[0]
    return decode(row['elements'],torch.zeros(n,dtype=torch.bool),adj,row['product_aromas'],row['product_charges'])
