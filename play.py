"""Play MiniChess6 against the native engine on this computer.

    python play.py            (opens http://localhost:8765 in your browser)

The board page is the same as the online one, but the bot runs as a native program using
your CPU cores. If overnight training produces a better network, the next search uses it.
"""
import argparse
import json
import os
import re
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from mc6tools import ROOT, NO_WINDOW, find_engine, cpu_count

PAGE_DIR = os.path.join(ROOT, 'web', 'dist')
NET = os.path.join(ROOT, 'nnue', 'nnue.json')


class EngineProcess:
    def __init__(self, exe, threads, hash_mb):
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                  creationflags=NO_WINDOW)
        self.lock = threading.Lock()
        self.search_id = 0
        self.state = {}          # id -> {'info': dict or None, 'bestmove': str or None}
        self.ready = threading.Event()
        self.net_mtime = None
        self.net_label = 'hand-crafted evaluation'
        self.threads = threads
        threading.Thread(target=self._reader, daemon=True).start()
        self.send('uci')
        self.send('setoption name Threads value %d' % threads)
        self.send('setoption name Hash value %d' % hash_mb)
        self.reload_net()
        self.wait_ready()

    def send(self, line):
        self.p.stdin.write(line + '\n')
        self.p.stdin.flush()

    def wait_ready(self):
        self.ready.clear()
        self.send('isready')
        self.ready.wait(10)

    def reload_net(self):
        if not os.path.exists(NET):
            return
        mt = os.path.getmtime(NET)
        if mt != self.net_mtime:
            self.net_mtime = mt
            self.send('setoption name EvalFile value %s' % NET)
            try:
                with open(NET) as f:
                    self.net_label = json.load(f).get('label') or 'NNUE'
            except Exception:
                pass

    def _reader(self):
        for line in self.p.stdout:
            line = line.strip()
            if line == 'readyok':
                self.ready.set()
            elif line.startswith('info depth'):
                info = parse_info(line)
                with self.lock:
                    st = self.state.get(self.search_id)
                    if st is not None and st['bestmove'] is None:
                        st['info'] = info
            elif line.startswith('bestmove'):
                with self.lock:
                    st = self.state.get(self.search_id)
                    if st is not None:
                        st['bestmove'] = line.split()[1]

    def go(self, moves, avgtime=0, depth=0, fen='', movetime=0):
        with self.lock:
            running = self.search_id in self.state and self.state[self.search_id]['bestmove'] is None
        if running:
            self.stop()
        self.reload_net()
        with self.lock:
            self.search_id += 1
            sid = self.search_id
            self.state = {sid: {'info': None, 'bestmove': None}}
        self.send(('position fen ' + fen if fen else 'position startpos') + (' moves ' + ' '.join(moves) if moves else ''))
        if depth:
            self.send('go depth %d' % depth)
        elif movetime:
            self.send('go movetime %d' % movetime)
        else:
            self.send('go avgtime %d' % max(50, avgtime))
        return sid

    def stop(self):
        self.send('stop')
        self.wait_ready()

    def poll(self, sid):
        with self.lock:
            st = self.state.get(sid)
            return dict(st) if st else None

    def newgame(self):
        self.send('ucinewgame')


def parse_info(line):
    t = line.split()
    d = {'pv': []}
    i = 1
    while i < len(t):
        k = t[i]
        if k in ('depth', 'nodes', 'nps', 'time'):
            d[k] = int(t[i + 1]); i += 2
        elif k == 'score':
            d['kind'], d['value'] = t[i + 1], int(t[i + 2]); i += 3
        elif k == 'pv':
            d['pv'] = t[i + 1:]; break
        else:
            i += 1
    return d


def make_handler(engine):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path, ctype):
            if not os.path.exists(path):
                self.send_error(404)
                return
            with open(path, 'rb') as f:
                body = f.read()
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ('/', '/index.html'):
                self._file(os.path.join(PAGE_DIR, 'index.html'), 'text/html; charset=utf-8')
            elif u.path == '/weights.json':
                self._file(NET if os.path.exists(NET) else os.path.join(PAGE_DIR, 'weights.json'), 'application/json')
            elif u.path == '/api/hello':
                engine.reload_net()
                self._json({'native': True, 'threads': engine.threads, 'net': engine.net_label})
            elif u.path == '/api/poll':
                sid = int(parse_qs(u.query).get('id', ['0'])[0])
                self._json(engine.poll(sid) or {'gone': True})
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(n) or b'{}')
            if self.path == '/api/go':
                moves = [m for m in body.get('moves', []) if re.fullmatch(r'[a-f][1-6][a-f][1-6][qbnr]?', m)]
                fen = body.get('fen') or ''
                if not re.fullmatch(r'[pnbrqkPNBRQK1-6/]{11,71} [wb] [-a-f1-6]{1,2} [-a-f1-6]{1,2} \d{1,4} \d{1,4}', fen):
                    fen = ''
                sid = engine.go(moves, int(body.get('avgtime') or 3000), int(body.get('depth') or 0), fen,
                                int(body.get('movetime') or 0))
                self._json({'id': sid, 'net': engine.net_label})
            elif self.path == '/api/stop':
                engine.stop()
                self._json({'ok': True})
            elif self.path == '/api/newgame':
                engine.newgame()
                self._json({'ok': True})
            else:
                self.send_error(404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--threads', type=int, default=0, help='search threads (default: all cores but one)')
    ap.add_argument('--hash', type=int, default=256, help='transposition table size in MB')
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    exe = find_engine()
    threads = a.threads or max(1, cpu_count() - 1)
    engine = EngineProcess(exe, threads, a.hash)
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(engine))
    url = 'http://localhost:%d/' % a.port
    print('MiniChess6: native engine %s, %d threads, network: %s' % (os.path.basename(exe), threads, engine.net_label))
    print('Open %s  (Ctrl+C to quit)' % url, flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.send('quit')


if __name__ == '__main__':
    main()
