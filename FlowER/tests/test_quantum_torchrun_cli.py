"""CPU-only regression using the production application parser and torchrun."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
root = Path(__file__).resolve().parents[1]
parser_source = (root / 'scripts/run_quantum_ablation.py').read_text().split('import rdkit', 1)[0]
with tempfile.TemporaryDirectory() as tmp:
    mock = Path(tmp) / 'argv_probe.py'
    mock.write_text(parser_source + '\nprint(json.dumps(vars(a), sort_keys=True))\n')
    for i, mode in enumerate(('r_only', 'r_quantum')):
        expected = dict(mode=mode, data='/verified/cpu/data', output_dir=f'/new/run/{mode}')
        command = [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=1', '--master_addr=127.0.0.1', f'--master_port={1261+i}', str(mock), '--mode', mode, '--data', expected['data'], '--output-dir', expected['output_dir']]
        result = subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), text=True, capture_output=True, timeout=90)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.strip().splitlines()[-1]) == expected, result.stdout
        print(json.dumps(dict(mode=mode, passed=True, argv=command)))
