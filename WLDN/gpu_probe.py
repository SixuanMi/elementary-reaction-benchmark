"""Check the selected interpreter and prove GPU execution with CPU fallback disabled."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

result = {"python": sys.version, "executable": sys.executable, "modules": {}}
for name in ("tensorflow", "numpy", "rdkit", "scipy", "molvs"):
    try:
        module = importlib.import_module(name)
        result["modules"][name] = getattr(module, "__version__", "available")
    except Exception as exc:
        result["modules"][name] = f"{type(exc).__name__}: {exc}"
result["gpu"] = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    text=True).splitlines()
if sys.argv[2] == "compat":
    import tensorflow as tf
    from rdkit import Chem
    tf.config.set_soft_device_placement(False)
    devices = tf.config.list_physical_devices("GPU")
    assert len(devices) == 1, devices
    tf.config.experimental.set_memory_growth(devices[0], True)
    with tf.device("/GPU:0"):
        a = tf.constant([[1., 2.], [3., 4.]])
        product = tf.matmul(a, a)
        assert product.numpy().tolist() == [[7., 10.], [15., 22.]]
        assert "GPU:0" in product.device
    result["matmul_device"] = product.device
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles("[H:1][O:2][H:3]", params)
    assert mol.GetNumAtoms() == 3
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
