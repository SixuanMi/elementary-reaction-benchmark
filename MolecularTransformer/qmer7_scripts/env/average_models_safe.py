"""Arithmetic checkpoint mean without in-place writes to aliased tensors.

External optional adapter. Original repository remains unchanged.
Python 3.5 / Torch 0.4.1. Accepts checkpoints from the same training run.
"""
import argparse
import torch

def average(paths):
    result = None
    for i, path in enumerate(paths):
        checkpoint = torch.load(path, map_location='cpu')
        if result is None:
            result = {k: checkpoint[k] for k in ['vocab', 'opt']}
            result['optim'] = None
            for section in ['model', 'generator']:
                result[section] = {k: v.clone() for k, v in checkpoint[section].items()}
        else:
            for section in ['model', 'generator']:
                assert set(result[section]) == set(checkpoint[section])
                for key, value in checkpoint[section].items():
                    assert value.size() == result[section][key].size()
                    result[section][key] = (result[section][key] * i + value) / (i + 1)
    assert result is not None
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-models', nargs='+', required=True)
    parser.add_argument('-output', required=True)
    args = parser.parse_args()
    torch.save(average(args.models), args.output)
