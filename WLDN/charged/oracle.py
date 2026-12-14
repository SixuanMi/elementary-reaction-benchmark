"""Measure joint proposal and decoding coverage with ideal synthetic logits on frozen splits."""
import argparse
from collections import Counter
import hashlib
import json
from itertools import chain
import multiprocessing as mp
from pathlib import Path
import sys
from time import monotonic

from rdkit import Chem, RDLogger, rdBase
from edits import CHEMISTRY_PATH, Edits, decode, direct_edit, identity, parse, parse_label

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replay_audit"))
from full_replay import boundaries, digest, write_atomic

RDLogger.DisableLog("rdApp.*")
SPLITS = ("train", "val", "test")


def scored_proposal(edits):
    # The score generator is the oracle. direct_edit and decode receive no product or labels.
    b = [(*action, 10.) for action in edits.bonds]
    q = [(*action, 10.) for action in edits.charges]
    # A non-gold competing class at the exact threshold; omitted logits are implicitly negative.
    if b:
        i, j, t, _ = b[0]
        b.insert(0, (i,j, 1. if t == 0 else 0., 0.))
    if q:
        i, d, _ = q[0]
        q.insert(0, (i,-d,0.))
    return direct_edit(b, q)


def atom_properties(m):
    return {a.GetAtomMapNum(): (a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge())
            for a in m.GetAtoms()}


def check_reaction(r, p, label):
    expected = parse_label(label)
    predicted = scored_proposal(expected)
    result = decode(r, predicted)
    target = parse(p)
    return {
        "selection_exact": predicted == expected,
        "full_product_exact": identity(result) == identity(target),
        "mapped_atoms_elements_isotopes_charges_exact": atom_properties(result) == atom_properties(target),
        "total_charge_delta_zero": sum(v for _,v in expected.charges) == 0,
        "has_charge_edits": bool(expected.charges),
        "bonds": len(expected.bonds), "charges":len(expected.charges),
    }


def check_chunk(work):
    path, start, end = work
    counts = Counter()
    issues = []
    with path.open("rb") as f:
        f.seek(start)
        while f.tell() < end:
            pos=f.tell()
            reaction, label = f.readline().decode().split()
            r,p=reaction.split(">>")
            counts["rows"] += 1
            try:
                row=check_reaction(r,p,label)
                for k in ("selection_exact","full_product_exact","mapped_atoms_elements_isotopes_charges_exact",
                          "total_charge_delta_zero","has_charge_edits"):
                    counts[k] += int(row[k])
                if not all(row[k] for k in ("selection_exact","full_product_exact","mapped_atoms_elements_isotopes_charges_exact")):
                    if len(issues) < 2: issues.append({"byte":pos,"label":label,"checks":row})
                counts["max_bonds"] = max(counts["max_bonds"],row["bonds"])
                counts["max_charges"] = max(counts["max_charges"],row["charges"])
            except Exception as exc:
                counts["failed_decode_or_input"] += 1
                if len(issues)<2: issues.append({"byte":pos,"label":label,"error":repr(exc)})
    return path.stem, counts, issues


def collision():
    original=json.loads((ROOT/"replay_audit/full_charge_collision.json").read_text())["rows"]
    assert len({(x["reactant"],x["bond_edits"]) for x in original}) == 1
    checks=[]
    for row in original:
        predicted=scored_proposal(parse_label(row["bond_edits"]+"//"+row["charge_edits"]))
        product=identity(decode(row["reactant"],predicted))
        assert product==identity(row["product"])==row["full_graph_identity"]
        checks.append({"sample_id":row["sample_id"], "proposal":predicted.as_dict(),"product":product})
    assert checks[0]["product"]!=checks[1]["product"]
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    assert rdBase.rdkitVersion=="2026.03.1"
    manifest=json.loads((ROOT/"replay_audit/full_replay.json").read_text())
    data=Path(manifest["prepared_input"])
    assert digest(CHEMISTRY_PATH)==manifest["chemistry_sha256"]
    paths={s:data/(s+".proc") for s in SPLITS}
    hashes={s:digest(p) for s,p in paths.items()}
    assert hashes==manifest["sha256"]
    started=monotonic()
    chunks=list(chain.from_iterable(boundaries(p,1<<20) for p in paths.values()))
    totals={s:Counter() for s in SPLITS}
    errors={s:[] for s in SPLITS}
    with mp.Pool(args.workers) as pool:
        for n,(split,counts,issues) in enumerate(pool.imap_unordered(check_chunk,chunks),1):
            for key,value in counts.items():
                if key.startswith("max_"): totals[split][key]=max(totals[split][key],value)
                else: totals[split][key]+=value
            errors[split]=sorted(errors[split]+issues,key=lambda item:item['byte'])[:5]
            if n%5==0 or n==len(chunks):
                write_atomic(args.out.with_name("oracle_progress.json"),{
                    "chunks_done":n,"chunks":len(chunks),"rows":{s:t["rows"] for s,t in totals.items()},
                    "seconds":monotonic()-started})
    for s,t in totals.items():
        assert t["rows"]==manifest["splits"][s]["rows"]
    relevant=("selection_exact","full_product_exact","mapped_atoms_elements_isotopes_charges_exact","total_charge_delta_zero")
    passed=all(all(t[k]==t["rows"] for k in relevant) for t in totals.values())
    proof={"passed":passed,"rdkit":rdBase.rdkitVersion,"smiles_editing_sha256":digest(CHEMISTRY_PATH),
        "edits_py_sha256":digest(ROOT/"charged/edits.py"),"oracle_py_sha256":digest(Path(__file__)),
        "input":str(data),"sha256":hashes,"seconds":monotonic()-started,"splits":totals,"failures":errors,
        "collision":collision(),"score_semantics":"oracle places +10 logits on every true bond and atom delta; threshold ties on decoys equal 0, remaining logits implicitly negative. Real selection and decoder used; no trained Core/Ranker scores."}
    write_atomic(args.out,proof)
    if not passed: raise SystemExit("One or more rows failed. See evidence.")


if __name__=="__main__":
    main()
