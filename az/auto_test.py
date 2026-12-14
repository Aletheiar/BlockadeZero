"""Run only anonymous practice and same-device games. Never enter online rooms."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

site = '--site' in sys.argv
url = ('https://blockade-grid15.zhangshunhan2536.chatgpt.site/' if site else
       Path('BlockadeZero.html').resolve().as_uri())
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='msedge')
    page=browser.new_page(viewport={'width':1366,'height':850})
    page.set_default_timeout(10000)
    errors=[]
    page.on('pageerror',lambda exc:errors.append(str(exc)))
    # Block any state-changing network requests from the test tab.
    page.route('**/api/game*',lambda r:r.abort())
    page.goto(url,wait_until='domcontentloaded',timeout=35000)
    page.add_script_tag(path='BlockadeZero.user.js')
    switch=page.locator('#bz-hints #auto')
    wait=page.wait_for_function
    read=page.evaluate
    def start(side):
        page.click('#new')
        page.select_option('#side',index=side)
        assert page.is_checked('#practice')
        page.click('#ok')
        assert read('!online && human==='+str(side))
        wait("document.querySelector('#bz-layer').dataset.action!==undefined")
        assert switch.input_value()=='manual'
    def choose(mode):
        assert read('!online')
        switch.select_option(mode)
    def stopped():
        assert switch.input_value()=='manual'
        initial=read('JSON.stringify([s,turn,hist])')
        page.wait_for_timeout(1250)
        assert read('JSON.stringify([s,turn,hist])')==initial
    def confirm():
        assert read('!online')
        page.click('#done')
        page.click('#ok')
    try:
        page.click('[data-open=local]')
        page.click('#ok')
        assert read('!online && human===2')
        wait("document.querySelector('#bz-layer').dataset.action!==undefined")
        stopped()
        choose('full')
        wait('moves.length>=1')
        page.keyboard.press('Escape')
        stopped()
        assert read('turn===1 && moves.length<5')
        choose('moves')
        wait("document.querySelector('#bz-hints').shadowRoot.querySelector('#status').textContent.includes('请手动确认')")
        assert read('turn===1 && hist.length>=1 && !modal.open')
        page.click('#undo')
        stopped()
        choose('full')
        wait('turn===2')
        assert read('t===1 && !modal.open && moves.length===0')
        page.wait_for_timeout(1400)
        assert read('turn===2 && moves.length===0')
        confirm()
        wait('turn===3 && moves.length>0')
        page.click('#bz-hints #stop')
        stopped()
        print('Manual, Esc, semi-auto, undo, confirm and side lock OK',flush=True)
        choose('full')
        start(2)
        stopped()
        choose('full')
        page.click('#rules')
        page.wait_for_timeout(1450)
        assert read('modal.open && !hist.length')
        page.keyboard.press('Escape')
        stopped()
        print('New game reset and unrelated dialog OK',flush=True)
        if read('typeof draftStep==="function"'):
            page.evaluate('()=>{act(225);act(226);render()}')
            choose('full')
            wait("document.querySelector('#bz-hints').shadowRoot.querySelector('#auto').value==='manual'")
            assert read('!s.end && !modal.open && turn===1')
            print('Losing draft stopped before confirmation',flush=True)
        start(2)
        page.evaluate('()=>{s.p=[112,113];render()}')
        wait("Number(document.querySelector('#bz-layer').dataset.action)>=225")
        page.set_viewport_size({'width':390,'height':844})
        choose('full')
        wait('!!s.end')
        assert read("s.end[0]>s.end[1] && hist.length===4 && hist.every(z=>z.a>=225)")
        page.wait_for_timeout(300)
        assert switch.input_value()=='manual'
        assert read('document.documentElement.scrollWidth<=innerWidth')
        print('Mobile walls and end OK',flush=True)
        page.set_viewport_size({'width':1366,'height':850})
        start(0)
        choose('full')
        wait('turn===2 && !mine()')
        wait('turn===3 && moves.length>0',timeout=18000)
        page.click('#bz-hints #stop')
        stopped()
        assert read('!online && t===0 && human===0')
        assert not errors,errors
        print('Auto vs computer resumed on next turn OK',url)
    except Exception:
        print(read("""()=>[turn,t,hist.length,document.querySelector('#bz-hints')?.shadowRoot.textContent.slice(-350),document.querySelector('#bz-hints')?.shadowRoot.querySelector('#auto').value,modal.open,modal.querySelector('h2')?.textContent]"""),errors,flush=True)
        raise
    finally:
        browser.close()
