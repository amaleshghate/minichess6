"""Export a checkpoint to the JSON weight file used by the web interface.

BatchNorm layers are folded into the preceding convolutions, so the browser
only has to run conv / relu / linear layers.

    python export_weights.py checkpoints/latest.pt web/weights.json
"""
import base64
import json
import os
import sys

import numpy as np
import torch


def _b64(t):
    return base64.b64encode(np.ascontiguousarray(t, dtype='<f4').tobytes()).decode('ascii')


def _fold(conv, bn):
    w = conv.weight.detach().cpu().double()
    b = conv.bias.detach().cpu().double() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float64)
    if bn is not None:
        s = bn.weight.detach().cpu().double() / torch.sqrt(bn.running_var.detach().cpu().double() + bn.eps)
        w = w * s[:, None, None, None]
        b = (b - bn.running_mean.detach().cpu().double()) * s + bn.bias.detach().cpu().double()
    return w.float().numpy(), b.float().numpy()


def export_dict(net):
    net = net.eval()
    layers = []

    def conv(name, c, bn, relu):
        w, b = _fold(c, bn)
        layers.append({'name': name, 'type': 'conv', 'out': w.shape[0], 'in': w.shape[1], 'k': w.shape[2],
                       'relu': relu, 'w': _b64(w), 'b': _b64(b)})

    def linear(name, l, act):
        layers.append({'name': name, 'type': 'linear', 'out': l.out_features, 'in': l.in_features,
                       'act': act, 'w': _b64(l.weight.detach().cpu().numpy()),
                       'b': _b64(l.bias.detach().cpu().numpy())})

    conv('stem', net.stem, net.stem_bn, True)
    for i, blk in enumerate(net.tower):
        conv('block%d.conv1' % i, blk.conv1, blk.bn1, True)
        conv('block%d.conv2' % i, blk.conv2, blk.bn2, False)
    conv('policy.conv', net.p_conv, net.p_bn, True)
    conv('policy.out', net.p_out, None, False)
    conv('value.conv', net.v_conv, net.v_bn, True)
    linear('value.fc1', net.v_fc1, 'relu')
    linear('value.fc2', net.v_fc2, 'tanh')
    return {'format': 'minichess6-az-v1', 'config': net.config, 'blocks': len(net.tower), 'layers': layers}


def export_json(net, path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(export_dict(net), f)
    return path


if __name__ == '__main__':
    from minichess.net import load_checkpoint
    src = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/latest.pt'
    dst = sys.argv[2] if len(sys.argv) > 2 else 'web/weights.json'
    net, _ = load_checkpoint(src)
    export_json(net, dst)
    print('wrote', dst, os.path.getsize(dst), 'bytes')
