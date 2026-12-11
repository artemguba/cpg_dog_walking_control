#!/usr/bin/env python3
"""Verify shipped hashes and safely check WTW policy inference on CPU."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    manifest = json.loads((ROOT / 'models/manifest.json').read_text(encoding='utf-8'))
    verified = []
    for model in manifest['models']:
        if model['status'] != 'included':
            continue
        path = ROOT / model['checkpoint']
        assert path.stat().st_size == model['bytes'], 'Size mismatch: ' + str(path)
        assert sha256(path) == model['sha256'], 'Checkpoint hash mismatch'
        for param in model['params']:
            assert sha256(ROOT / param['path']) == param['sha256'], 'Parameter hash mismatch'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        policy = saved['policy']
        dimensions = model['architecture']
        x = torch.randn(17, dimensions[0], generator=torch.Generator().manual_seed(242))
        for layer, (inputs, outputs) in enumerate(zip(dimensions, dimensions[1:])):
            key = f'net_container.{layer * 2}'
            weight, bias = policy[key + '.weight'], policy[key + '.bias']
            assert list(weight.shape) == [outputs, inputs]
            assert list(bias.shape) == [outputs]
            assert torch.isfinite(weight).all() and torch.isfinite(bias).all()
            x = F.linear(x, weight, bias)
            if layer != len(dimensions) - 2:
                x = F.elu(x)
        assert x.shape == (17, 12) and torch.isfinite(x).all()
        verified.append({'id': model['id'], 'sha256': model['sha256'], 'architecture': dimensions, 'output_shape': list(x.shape)})
    print(json.dumps({'cpu_only': True, 'torch': torch.__version__, 'verified': verified}, indent=2))


if __name__ == '__main__':
    main()
