"""Generate a Python 3 / TensorFlow compat.v1 runner from Coley's pinned sources.

Usage: python prepare_runtime.py /path/to/rexgen_direct /new/runtime
Run the four nntrain/nntest entry points with python -m from the runtime.
--steps uses the upstream checkpoint counter (core batches, rank examples).
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile
from textwrap import dedent

COMMIT = "5905475ae279a49fb318d7cf8d33a93b9a0c4e49"
MODULES = {
    "core_wln_global": [
        "nn", "models", "mol_graph", "mol_graph_rich", "ioutils_direct",
        "nntrain_direct", "nntest_direct",
    ],
    "rank_diff_wln": [
        "nn", "models", "mol_graph_direct_useScores", "edit_mol_direct_useScores",
        "nntrain_direct_useScores", "nntest_direct_useScores",
    ],
    "scripts": ["eval_by_smiles"],
}

# Python's default RDKit parser folds mapped, explicit H into heavy atoms.
# Both graphs use atom maps as array indices, so this loses QMER vertices.
SMILES_HELPER = '''import os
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
'''


def replace_block(source: str, start: str, end: str, replacement: str) -> str:
    left = source.index(start)
    right = source.index(end, left)
    return source[:left] + replacement + source[right:]


def common(source: str) -> str:
    source = source.replace("import tensorflow as tf", "import tensorflow.compat.v1 as tf\ntf.disable_v2_behavior()")
    if "size_func = " in source:
        source = source.replace("size_func = ", "from functools import reduce\nsize_func = ")
    source = re.sub(r"^from (nn|models|mol_graph_direct_useScores|edit_mol_direct_useScores) import",
                    r"from .\1 import", source, flags=re.MULTILINE)
    if "Chem.MolFromSmiles(" in source:
        source = source.replace("Chem.MolFromSmiles(", "parse_smiles(")
        # Some core scripts get Chem via a star import.
        idx = source.find("from __future__ import print_function\n")
        idx = 0 if idx == -1 else idx + len("from __future__ import print_function\n")
        source = source[:idx] + "from rexgen_direct.smiles import parse_smiles\n" + source[idx:]
    return source


def train(source: str, rank: bool) -> str:
    default = "6000000" if rank else "140000"
    source = source.replace("opts,args = parser.parse_args()", f"""parser.add_option("--steps", type="int", default={default})
opts,args = parser.parse_args()
if opts.steps < 1:
    parser.error("--steps must be positive")
""")
    begin = "try:\n    while not coord.should_stop():"
    if rank:
        source = source.replace("batch_size = int(opts.batch_size)", """batch_size = int(opts.batch_size)
if batch_size < 1 or opts.steps % batch_size:
    parser.error("--steps must be divisible by --batch")""")
        source = source.replace("labels=label, logits=score", "labels=tf.cast(label, score.dtype), logits=score")
        source = replace_block(source, "    except Exception as e:", "def read_data(coord):", "    except Exception:\n        raise\n\n")
        source = source.replace("def read_data(coord):", "def read_data():")
        source = source.replace("        data.append((r,cbonds,gbonds))", """        if not cand_split or cand_split[0] != r.split('>')[0]:
            raise ValueError("candidate/reactant mismatch at " + r)
        if 2 < count(r.split('>')[0]) <= 100:
            data.append((r,cbonds,gbonds))""")
        source = replace_block(source, "    data_len = len(data)", "# Save all checkpoints", """    if not data:
        raise ValueError("no eligible ranker training records")
    while True:
        for datum in data:
            values, _ = do_one_smiles2graph(datum)
            yield dict(zip(_src_holder, values))

batches = read_data()

""")
        # grad_norm depends on the same dequeue as the per-example gradient.
        # Fetch it alongside accumulation. Adam only reads accumulated variables.
        source = source.replace("ans = session.run(accum_ops + [pred])", """session.run(enqueue, feed_dict=next(batches))
            ans = session.run(accum_ops + [pred, grad_norm])
            sum_gnorm += ans[-1]""")
        source = source.replace("if ans[-1] != 0:", "if ans[-2] != 0:")
        source = source.replace("_, pnorm, gnorm = session.run([backprop, param_norm, grad_norm]",
                                "_, pnorm = session.run([backprop, param_norm]")
        source = source.replace("        sum_gnorm += gnorm\n", "")
        source = source.replace("sum_gnorm / 20 * batch_size", "sum_gnorm / 20")
        end = "        if it % 6000000"
    else:
        source = source.replace("sigmoid_cross_entropy_with_logits(flat_score, tf.to_float(flat_label))",
                                "sigmoid_cross_entropy_with_logits(logits=flat_score, labels=tf.to_float(flat_label))")
        source = source.replace("def read_data(path, coord):", "def read_data(path):")
        source = replace_block(source, "        session.run(enqueue, feed_dict=feed_map)",
                               "saver = tf.train.Saver(", """        yield feed_map, sp_label

batches = read_data(opts.train_path)
""")
        source = source.replace("        it += 1\n", """        it += 1
        feed_map, sp_label = next(batches)
        session.run(enqueue, feed_dict=feed_map)
""")
        source = source.replace("        sp_label = queue.get()\n", "")
        end = "except Exception as e:"
    left = source.index(begin)
    body = dedent(source[left + len(begin):source.index(end, left)]).strip("\n")
    source = source[:left] + "while it < opts.steps:\n" + "\n".join("    " + s if s else "" for s in body.splitlines()) + "\n"
    return source + """saver.save(session, opts.save_path + "/model.ckpt", global_step=it)
print("Saved checkpoint at", it, flush=True)
session.close()
"""


def test_core(source: str) -> str:
    source = source.replace("def read_data(path, coord):", "def read_data(path):")
    source = source.replace("for it in range(0, len(data), batch_size):", """for it in range(0, len(data), batch_size):
        count_in_batch = min(batch_size, len(data) - it)""")
    source = replace_block(source, "            pmol = ", "            # ratoms", """            patoms = set() if opts.hard else {
                atom.GetAtomMapNum() for atom in parse_smiles(p).GetAtoms()
            }

""")
    source = replace_block(source, "        if detailed:\n            queue.put", "it, sum_acc", """        session.run(enqueue, feed_dict=feed_map)
        yield count_in_batch, sp_label, all_ratoms, all_rbonds, react_batch

seen = 0
""")
    begin = source.index("try:\n    while not coord.should_stop():")
    body = source.index("        if detailed:\n            cur_topk", begin)
    end = source.index("except Exception as e:", body)
    report = source[source.index("    if tot_samples > 0:", end):source.rindex("    coord.request_stop()")]
    source = (source[:begin] +
              "for valid, sp_label, all_ratoms, all_rbonds, react_batch in read_data(opts.train_path):\n    seen += valid\n" +
              re.sub(r"^    ", "", source[body:end].replace("range(batch_size)", "range(valid)"), flags=re.MULTILINE) +
              "tot_samples = seen\n" + dedent(report))
    return source.replace("tot_samples = batch_size * it", "tot_samples = seen").replace(".iteritems()", ".items()").replace(
        " / nbos", " // nbos").replace(" / cur_dim", " // cur_dim")


def test_rank(source: str) -> str:
    reader = source.index("def read_data(coord):")
    start = source.index("        data = []", reader)
    stop = source.index("            queue.put((r,conf))", start)
    read_body = source[start:stop].replace("            data.append((r,cbonds))", """            if not cand_split or cand_split[0] != r.split('>')[0]:
                raise ValueError("candidate/reactant mismatch at " + r)
            data.append((r,cbonds))""")
    source = (source[:reader] + "def read_data():\n" + re.sub("^    ", "", read_body, flags=re.MULTILINE) +
              "        yield r, conf, dict(zip(_src_holder, src_tuple))\n\n" + source[source.index("# Restore at given checkpoint"):])
    start = source.index("try:\n    while not coord.should_stop():")
    body = source[source.index("        cur_pred = ", start):source.index("except Exception as e:", start)]
    source = source[:start] + """for r, conf, feed_map in read_data():
    total += 1
    if not conf:
        if opts.verbose:
            print('')
        continue
    session.run(enqueue, feed_dict=feed_map)
""" + re.sub("^    ", "", body, flags=re.MULTILINE)
    return source.replace("bond_types.index(bond.GetBondType()) + 1", "bond.GetBondTypeAsDouble()").replace(
        "'%d-%d-%d' % (x, y, t)", "'%d-%d-%g' % (x, y, t)")


def transform(name: str, source: str) -> str:
    source = common(source)
    if name == "mol_graph_direct_useScores":
        source = source.replace("from rexgen_direct.smiles import parse_smiles", "from rexgen_direct.smiles import DEFAULT_MAX_BOND_EDITS, parse_smiles")
        source = source.replace("core_size=20, kmax=5,", "core_size=20, kmax=DEFAULT_MAX_BOND_EDITS,")
    if name.startswith("nntrain"):
        source = train(source, "useScores" in name)
    elif name == "nntest_direct":
        source = test_core(source)
    elif name == "nntest_direct_useScores":
        source = test_rank(source)
    if name in ("nntrain_direct", "nntest_direct"):
        source = re.sub(r"k=(NK\d*)\)", r"k=tf.minimum(\1, tf.shape(score)[1]))", source)
        source = re.sub(r"for j in range\((NK\d*)\):", r"for j in range(min(\1, cur_topk.shape[1])):", source)
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    origin = args.source.resolve()
    destination = args.destination.resolve()
    if destination == origin or origin in destination.parents:
        parser.error("the generated tree must be outside the source checkout")
    if destination.exists():
        parser.error("destination must be a new directory")
    revision = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        parser.error(f"expected {COMMIT}, got {revision}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        build = Path(tmp) / "runtime"
        base = build / "rexgen_direct"
        base.mkdir(parents=True)
        (base / "__init__.py").touch()
        (base / "smiles.py").write_text(SMILES_HELPER)
        (base / "qmer_settings.py").write_bytes(Path(__file__).with_name("qmer_settings.py").read_bytes())
        for group, names in MODULES.items():
            folder = base / group
            folder.mkdir()
            (folder / "__init__.py").touch()
            for name in names:
                path = Path("rexgen_direct") / group / f"{name}.py"
                source = (origin / path).read_text()
                (build / path).write_text(transform(name, source))
        for path in base.rglob("*.py"):
            compile(path.read_text(), str(path), "exec")
        build.rename(destination)
    print(f"Generated runtime from {revision} in {destination}")


if __name__ == "__main__":
    main()
