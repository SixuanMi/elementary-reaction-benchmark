"""Canonicalize a joint bond/charge label under one reactant graph automorphism.

Map IDs identify input/output atoms only. The input features orient a map-free,
stereo-free reactant template; they do not use the product or edit labels.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json

from rdkit import Chem

from .edits import Edits, parse


FEATURE_DIM = 12


@dataclass(frozen=True)
class Layout:
    order: tuple
    groups: tuple
    features: dict


@dataclass(frozen=True)
class ReactantGraph:
    maps: tuple
    atoms: tuple
    bonds: tuple


@lru_cache(maxsize=512)
def _reactant(smiles):
    mol = parse(smiles)
    maps = tuple(a.GetAtomMapNum() for a in mol.GetAtoms())
    if not maps or min(maps) < 1 or len(set(maps)) != len(maps):
        raise ValueError("Reactant requires unique positive atom maps")
    # Attached H and explicit H vertices are separate. Isotopes and radical
    # counts matter; stereochemistry follows the project's stereo-free identity.
    atoms = tuple((a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(),
                   a.GetNumRadicalElectrons(), a.GetTotalNumHs(), a.GetIsAromatic())
                  for a in mol.GetAtoms())
    bonds = []
    for bond in mol.GetBonds():
        order = bond.GetBondTypeAsDouble()
        if order not in (1., 1.5, 2., 3.):
            raise ValueError(f"Bond order {order} is outside the QMER input graph")
        i, j = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        color = (order, bond.GetIsAromatic(), bond.GetIsConjugated(), bond.IsInRing())
        bonds.append((i, j, color))
    return ReactantGraph(maps, atoms, tuple(sorted(bonds)))


def _colored_graph(graph, order, edits=Edits()):
    """Encode original edges and edit edges as differently colored vertices."""
    positions = {graph.maps[old]: new for new, old in enumerate(order)}
    charges = dict(edits.charges)
    colors = [(0, *graph.atoms[i], charges.get(graph.maps[i], 0)) for i in order]
    edges = []
    for i, j, color in graph.bonds:
        a, b = sorted((positions[graph.maps[i]], positions[graph.maps[j]]))
        edges.append((a, b, (1, *color)))
    for i, j, target in edits.bonds:
        a, b = sorted((positions[i], positions[j]))
        edges.append((a, b, (2, target)))
    edges.sort()
    colors.extend(color for _, _, color in edges)
    palette = {color: idx for idx, color in enumerate(sorted(set(colors)), 1)}
    mol = Chem.RWMol()
    for color in colors:
        atom = Chem.Atom(0)
        atom.SetNoImplicit(True)
        atom.SetIsotope(palette[color])
        mol.AddAtom(atom)
    for vertex, (a, b, _) in enumerate(edges, len(order)):
        mol.AddBond(a, vertex, Chem.BondType.SINGLE)
        mol.AddBond(b, vertex, Chem.BondType.SINGLE)
    result = mol.GetMol()
    result.UpdatePropertyCache(strict=False)
    return result


def _serialize(mol):
    # Isotopes encode the complete vertex color on this auxiliary dummy graph.
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True, allBondsExplicit=True)


def _atom_order(aux, original_indices):
    _serialize(aux)
    emitted = json.loads(aux.GetProp("_smilesAtomOutputOrder"))
    return tuple(original_indices[i] for i in emitted if i < len(original_indices))


@lru_cache(maxsize=512)
def describe(reactant):
    """Return original map IDs in canonical template order, exact orbits and features."""
    graph = _reactant(reactant)
    n = len(graph.maps)
    aux = _colored_graph(graph, range(n))
    order = _atom_order(aux, range(n))
    colors = [aux.GetAtomWithIdx(i).GetIsotope() for i in range(n)]
    populations = Counter(colors)
    marked_color = 1 + max(a.GetIsotope() for a in aux.GetAtoms())
    orbits = defaultdict(list)
    for i in order:
        c = colors[i]
        if populations[c] == 1:
            certificate = (c, "")
        else:
            # Equality of rooted colored graph certificates is an actual
            # automorphism taking one root to the other. Never enumerate the
            # factorial group of explicit-H or identical-fragment permutations.
            atom = aux.GetAtomWithIdx(i)
            atom.SetIsotope(marked_color)
            certificate = (c, _serialize(aux))
            atom.SetIsotope(c)
        orbits[certificate].append(graph.maps[i])
    ordered_maps = tuple(graph.maps[i] for i in order)
    rank = {site: i for i, site in enumerate(ordered_maps)}
    groups = tuple(tuple(group) for group in orbits.values())
    features = {}
    for group in groups:
        size = len(group)
        for slot, site in enumerate(group):
            features[site] = ((rank[site]+1)/n, float(size > 1), slot/max(1, size-1), 1./size,
                              *(float(size > 1 and slot == k) for k in range(8)))
    return Layout(ordered_maps, groups, features)


def _transport(graph, source, target, edits):
    """Verify the complete reactant automorphism before moving every edit together."""
    perm = dict(zip(source, target))
    if (len(perm) != len(graph.maps) or set(perm.values()) != set(perm)
            or any(graph.atoms[i] != graph.atoms[j] for i, j in perm.items())):
        raise ValueError("Canonical alignment lost or changed a reactant atom")
    moved_bonds = {(min(perm[i], perm[j]), max(perm[i], perm[j]), color)
                   for i, j, color in graph.bonds}
    if moved_bonds != set(graph.bonds):
        raise ValueError("Canonical alignment changed the reactant bond graph")
    m = {graph.maps[i]: graph.maps[j] for i, j in perm.items()}
    return Edits(tuple((m[i], m[j], order) for i, j, order in edits.bonds),
                 tuple((m[i], delta) for i, delta in edits.charges))


@lru_cache(maxsize=1024)
def canonical_edits(reactant, edits):
    """Return one joint representative in original map coordinates; no product required."""
    if not isinstance(edits, Edits):
        raise TypeError("Expected an Edits instance")
    graph = _reactant(reactant)
    nodes = {i for i, _, _ in edits.bonds} | {j for _, j, _ in edits.bonds} | {i for i, _ in edits.charges}
    if not nodes.issubset(graph.maps):
        raise ValueError("An edit references a map absent from the reactant")
    if not nodes:
        return edits
    layout = describe(reactant)
    if all(len(group) == 1 or nodes.isdisjoint(group) for group in layout.groups):
        return edits
    # Canonicalize the decorated graph first. Removing the decoration after
    # this step produces the same ordered reactant representation for every
    # realization of an edit orbit. Its canonical traversal aligns it to the
    # very same unmarked template that inference uses.
    indices = range(len(graph.maps))
    decorated = _atom_order(_colored_graph(graph, indices, edits), indices)
    source = _atom_order(_colored_graph(graph, decorated), decorated)
    index = {site: i for i, site in enumerate(graph.maps)}
    target = tuple(index[site] for site in layout.order)
    return _transport(graph, source, target, edits)
