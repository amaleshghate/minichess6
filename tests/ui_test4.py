"""UI test for the position editor + analysis."""
import sys, time
from playwright.sync_api import sync_playwright
url = sys.argv[1] if len(sys.argv) > 1 else 'file:///home/claude/minichess6/web/play_offline.html'
sq = lambda n: 'abcdef'.index(n[0]) + (int(n[1]) - 1) * 6
errors = []
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
    ctx = b.new_context(viewport={'width': 1280, 'height': 1100}); ctx.grant_permissions(['clipboard-read', 'clipboard-write'])
    pg = ctx.new_page()
    pg.on('pageerror', lambda e: errors.append(str(e)))
    pg.goto(url); pg.evaluate("localStorage.clear()"); pg.reload(); time.sleep(1.5)
    pg.click('[data-mode=setup]'); time.sleep(0.3)
    print('editor visible:', pg.is_visible('#editorCard'), '| moves card hidden:', not pg.is_visible('#movesCard'))
    pg.select_option('#anTime', '5000'); time.sleep(3)
    print('start position:', pg.inner_text('#status').replace('\n', ' | '))
    pg.click('#edClear'); time.sleep(0.4)
    print('empty board msg:', pg.inner_text('#edMsg'))
    def place(pc, square): pg.click(f'#palette [data-pc="{pc}"]'); pg.click(f'[data-sq="{sq(square)}"]')
    place(6, 'b2'); place(-6, 'e5'); place(5, 'c3'); place(1, 'a4'); place(-1, 'f4')
    pg.click(f'#palette [data-pc="-1"]')  # deselect
    time.sleep(3)
    print('fen:', pg.input_value('#fenInput'))
    print('KQP vs KP:', pg.inner_text('#status').replace('\n', ' | '))
    print('analysis card:', pg.inner_text('#lines').replace('\n', ' | ')[:160])
    # drag the white queen from c3 to e3
    a = pg.locator(f'[data-sq="{sq("c3")}"]').bounding_box(); t = pg.locator(f'[data-sq="{sq("e3")}"]').bounding_box()
    pg.mouse.move(a['x'] + 40, a['y'] + 40); pg.mouse.down(); pg.mouse.move(t['x'] + 30, t['y'] + 30, steps=8); pg.mouse.move(t['x'] + 45, t['y'] + 45, steps=3); pg.mouse.up(); time.sleep(0.3)
    print('after drag fen:', pg.input_value('#fenInput'))
    # right-click removes
    pg.click(f'[data-sq="{sq("a4")}"]', button='right'); time.sleep(0.3)
    print('after right-click fen:', pg.input_value('#fenInput'))
    # invalid: own king attacked with wrong side to move
    pg.fill('#fenInput', '4k1/4Q1/6/6/6/K5 w - - 0 1'); pg.click('#fenLoad'); time.sleep(0.5)
    print('invalid msg:', pg.inner_text('#edMsg'))
    # checkmate position
    pg.fill('#fenInput', 'k5/1Q4/1K4/6/6/6 b - - 0 1'); pg.click('#fenLoad'); time.sleep(0.5)
    print('mate msg:', pg.inner_text('#edMsg'), '| status:', pg.inner_text('#status').replace('\n', ' | '))
    # black to move, play White from here (bot moves first)
    pg.fill('#fenInput', 'nbqkbn/pppppp/6/6/PPPPPP/NBQKBN b - - 0 1'); pg.click('#fenLoad'); time.sleep(0.5)
    pg.select_option('#strength', 'd3')
    pg.click('#fromWhite')
    pg.wait_for_function("[...document.querySelectorAll('#moves span[data-ply]')].filter(s=>s.textContent.trim()).length >= 1 && document.querySelector('#status').textContent.startsWith('Your move')", timeout=30000)
    pg.click(f'[data-sq="{sq("c2")}"]'); pg.click(f'[data-sq="{sq("c3")}"]')
    pg.wait_for_function("[...document.querySelectorAll('#moves span[data-ply]')].filter(s=>s.textContent.trim()).length >= 3 && document.querySelector('#status').textContent.startsWith('Your move')", timeout=30000)
    time.sleep(2)
    print('moves (black started):', pg.inner_text('#moves').replace('\n', ' '))
    pg.click('#pgnBtn'); time.sleep(0.3)
    print('pgn:', pg.evaluate("navigator.clipboard.readText()").replace('\n', ' | ')[-140:])
    pg.click('[data-mode=setup]'); time.sleep(2.5)
    pg.screenshot(path='/tmp/ui_setup.png')
    b.close()
print('errors:', errors)
