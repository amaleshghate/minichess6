"""UI test for clocks, move review and settings."""
import time
from playwright.sync_api import sync_playwright
url = 'file:///home/claude/minichess6/web/play_offline.html'
sq = lambda n: 'abcdef'.index(n[0]) + (int(n[1]) - 1) * 6
COUNT = "[...document.querySelectorAll('#moves span[data-ply]')].filter(s=>s.textContent.trim()).length"
errors = []
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
    pg = b.new_page(viewport={'width': 1280, 'height': 1000})
    pg.on('pageerror', lambda e: errors.append(str(e)))
    pg.goto(url); pg.evaluate("localStorage.clear()"); pg.reload(); time.sleep(1.5)
    pg.select_option('#strength', 't1000'); pg.select_option('#clockSel', '1+0'); pg.click('[data-mode=white]'); time.sleep(0.5)
    print('clocks visible:', pg.is_visible('#stripBottom .clock'), pg.inner_text('#stripBottom .clock'), pg.inner_text('#stripTop .clock'))
    def click(n): pg.click(f'[data-sq="{sq(n)}"]')
    def wait_count(k): pg.wait_for_function(f"{COUNT} >= {k} && document.querySelector('#status').textContent.startsWith('Your move')", timeout=60000)
    click('c2'); click('c3'); wait_count(2)
    time.sleep(2.5)
    click('a1'); click('b3'); wait_count(4); time.sleep(3)
    print('moves:', pg.inner_text('#moves').replace('\n', ' '))
    print('review:', pg.inner_text('#review'))
    print('badges in list:', pg.evaluate("[...document.querySelectorAll('#moves .mk')].map(x=>x.title).join(', ')"))
    print('board badge:', pg.evaluate("(document.querySelector('.mbadge')||{}).title"))
    print('clocks:', pg.inner_text('#stripBottom'), '|', pg.inner_text('#stripTop'))
    pg.screenshot(path='/tmp/ui3.png')
    # settings toggles
    pg.click('#optEngine'); pg.click('#optTakebacks'); time.sleep(0.2)
    print('engine card hidden:', not pg.is_visible('#engineCard'), '| evalbar hidden:', pg.evaluate("getComputedStyle(document.querySelector('#evalbar')).visibility"), '| undo hidden:', not pg.is_visible('#undoBtn'))
    pg.click('#optComments'); time.sleep(0.2)
    print('review hidden:', not pg.is_visible('#reviewCard'), '| badges now:', pg.evaluate("document.querySelectorAll('.mk,.mbadge').length"))
    pg.click('#optComments'); pg.click('#optEngine'); pg.click('#optTakebacks')
    # click an earlier move to see its comment
    pg.click('#moves span[data-ply="0"]'); time.sleep(0.2)
    print('ply0 review:', pg.inner_text('#review'))
    # flag test: 1 minute clock, wait for flag on our side by fast-forwarding the clock
    pg.evaluate("1")  # placeholder
    b.close()
print('errors:', errors)
