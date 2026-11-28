"""Headless browser test of the web interface."""
import sys, time
from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else 'file:///home/claude/minichess6/web/play_offline.html'
shot = sys.argv[2] if len(sys.argv) > 2 else '/tmp/ui.png'
sq = lambda n: 'abcdef'.index(n[0]) + (int(n[1]) - 1) * 6
errors = []
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
    pg = b.new_page(viewport={'width': 1280, 'height': 900})
    pg.on('pageerror', lambda e: errors.append(str(e)))
    pg.on('console', lambda m: errors.append('console: ' + m.text) if m.type == 'error' else None)
    pg.goto(url)
    pg.evaluate("localStorage.clear()")
    pg.reload()
    pg.select_option('#strength', 'd3')
    pg.click('[data-mode=white]')
    pg.wait_for_function("document.querySelector('#status').textContent.startsWith('Your move')", timeout=20000)
    def click(n):
        pg.click(f'[data-sq="{sq(n)}"]')
    def wait_moves(k):
        pg.wait_for_function(f"document.querySelectorAll('#moves span:not(.num):not(.empty)').length >= {k} && document.querySelector('#status').textContent.startsWith('Your move')", timeout=60000)
    click('c2'); click('c4'); wait_moves(2)
    print('after 1:', pg.inner_text('#moves').replace('\n', ' '))
    # drag a knight
    a = pg.locator(f'[data-sq="{sq("b1")}"]').bounding_box(); t = pg.locator(f'[data-sq="{sq("c2")}"]').bounding_box()
    pg.mouse.move(a['x'] + a['width'] / 2, a['y'] + a['height'] / 2); pg.mouse.down()
    pg.mouse.move(t['x'] + 20, t['y'] + 20, steps=8); pg.mouse.move(t['x'] + t['width'] / 2, t['y'] + t['height'] / 2, steps=4); pg.mouse.up()
    time.sleep(0.3)
    print('after drag (bishop b1-c2 if legal):', pg.inner_text('#moves').replace('\n', ' '))
    pg.click('#hintBtn') if not pg.is_disabled('#hintBtn') else None
    time.sleep(3)
    print('status:', pg.inner_text('#status').replace('\n', ' | '))
    print('lines:', pg.inner_text('#lines').replace('\n', ' | ')[:200])
    pg.screenshot(path=shot, full_page=True)
    # mobile layout
    pg.set_viewport_size({'width': 390, 'height': 844}); time.sleep(0.5)
    pg.screenshot(path=shot.replace('.png', '_mobile.png'), full_page=True)
    # dark mode
    pg.set_viewport_size({'width': 1280, 'height': 900}); pg.emulate_media(color_scheme='dark'); time.sleep(0.3)
    pg.screenshot(path=shot.replace('.png', '_dark.png'))
    b.close()
print('errors:', errors)
