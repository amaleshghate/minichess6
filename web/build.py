"""Build the web interface.

    python web/build.py [weights.json] [label]

Writes
  web/dist/index.html + web/dist/weights.json   (hosted version: page fetches weights.json)
  web/play_offline.html                         (single file with the network embedded;
                                                 double-click to play without a server)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def build(weights_path=None, label=None):
    weights_path = weights_path or os.path.join(HERE, 'weights.json')
    with open(os.path.join(HERE, 'index.template.html')) as f:
        tpl = f.read()
    with open(os.path.join(HERE, 'engine.js')) as f:
        engine = f.read()
    with open(os.path.join(HERE, 'search.js')) as f:
        engine += '\n' + f.read()
    with open(weights_path) as f:
        w = json.load(f)
    if label:
        w['label'] = label
    page = tpl.replace('/*ENGINE*/', engine)
    os.makedirs(os.path.join(HERE, 'dist'), exist_ok=True)
    with open(os.path.join(HERE, 'dist', 'index.html'), 'w') as f:
        f.write(page.replace('<!--WEIGHTS-->', ''))
    with open(os.path.join(HERE, 'dist', 'weights.json'), 'w') as f:
        json.dump(w, f)
    emb = '<script type="application/json" id="weights-json">%s</script>' % json.dumps(w)
    with open(os.path.join(HERE, 'play_offline.html'), 'w') as f:
        f.write(page.replace('<!--WEIGHTS-->', emb))
    print('built web/dist/index.html, web/dist/weights.json, web/play_offline.html')


if __name__ == '__main__':
    build(sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else None)
