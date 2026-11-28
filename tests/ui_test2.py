"""UI test: real game vs bot, promotion dialog, checkmate overlay, undo."""
import json, sys, time
from playwright.sync_api import sync_playwright
url = 'file:///home/claude/minichess6/web/play_offline.html'
seqs = json.load(open('/home/claude/minichess6/tests/ui_sequences.json'))
sq = lambda n: 'abcdef'.index(n[0]) + (int(n[1]) - 1) * 6
COUNT = "[...document.querySelectorAll('#moves span:not(.num)')].filter(s=>s.textContent.trim()).length"
errors = []
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
    pg = b.new_page(viewport={'width': 1280, 'height': 900})
    pg.on('pageerror', lambda e: errors.append(str(e)))
    pg.goto(url); pg.evaluate("localStorage.clear()"); pg.reload()
    pg.select_option('#strength', 'd3'); pg.click('[data-mode=white]')
    pg.wait_for_function("document.querySelector('#status').textContent.startsWith('Your move')", timeout=20000)
    def click(n): pg.click(f'[data-sq="{sq(n)}"]')
    def wait_count(k): pg.wait_for_function(f"{COUNT} >= {k} && document.querySelector('#status').textContent.startsWith('Your move')", timeout=60000)
    click('c2'); click('c4'); time.sleep(0.3); print('illegal c2-c4 rejected:', pg.evaluate(COUNT) == 0); click('c2'); click('c3'); wait_count(2)
    print('vs bot after 1 move:', pg.inner_text('#moves').replace('\n', ' '))
    # drag knight a1 -> b3
    a = pg.locator(f'[data-sq="{sq("a1")}"]').bounding_box(); t = pg.locator(f'[data-sq="{sq("b3")}"]').bounding_box()
    pg.mouse.move(a['x'] + 40, a['y'] + 40); pg.mouse.down(); pg.mouse.move(t['x'] + 30, t['y'] + 30, steps=10); pg.mouse.move(t['x'] + 45, t['y'] + 45, steps=3); pg.mouse.up()
    wait_count(4)
    print('after drag Nb3 + reply:', pg.inner_text('#moves').replace('\n', ' '))
    pg.click('#undoBtn'); time.sleep(0.3)
    print('after undo:', pg.inner_text('#moves').replace('\n', ' '), '| count', pg.evaluate(COUNT))
    pg.click('#hintBtn'); pg.wait_for_function("document.querySelector('#status').textContent.includes('Hint:')", timeout=30000)
    print('hint status:', pg.inner_text('#status').replace('\n', ' | '))
    pg.screenshot(path='/tmp/ui_hint.png')
    # promotion in two-player mode
    pre, mv = seqs['promo']
    pg.evaluate(f"localStorage.setItem('mc6.game', JSON.stringify({{mode:'two', moves:{json.dumps(pre)}}}))"); pg.reload()
    pg.wait_for_function("!document.querySelector('#status').textContent.startsWith('Loading')", timeout=20000)
    click(mv[:2]); click(mv[2:4]); time.sleep(0.2)
    print('promo dialog visible:', pg.is_visible('#promoBox'))
    pg.screenshot(path='/tmp/ui_promo.png')
    pg.click('#promoBtns button[data-p=n]'); time.sleep(0.2)
    print('last moves:', pg.inner_text('#moves').replace('\n', ' ')[-30:])
    # checkmate
    pre, mv = seqs['mate']
    pg.evaluate(f"localStorage.setItem('mc6.game', JSON.stringify({{mode:'two', moves:{json.dumps(pre)}}}))"); pg.reload()
    pg.wait_for_function("!document.querySelector('#status').textContent.startsWith('Loading')", timeout=20000)
    click(mv[:2]); click(mv[2:4]); time.sleep(0.3)
    if pg.is_visible('#promoBox'): pg.click('#promoBtns button[data-p=q]'); time.sleep(0.2)
    print('end overlay:', pg.is_visible('#endBox'), pg.inner_text('#endTitle'), '/', pg.inner_text('#endReason'))
    pg.screenshot(path='/tmp/ui_mate.png')
    b.close()
print('errors:', errors)
