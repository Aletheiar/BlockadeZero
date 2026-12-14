"""Browser integration test. Only navigates the unranked, local two-player UI."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

url = ('https://blockade-grid15.zhangshunhan2536.chatgpt.site/' if '--site' in sys.argv
       else Path('BlockadeZero.html').resolve().as_uri())
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='msedge')
    page=browser.new_page(viewport={'width':1366,'height':850})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(url,wait_until='domcontentloaded',timeout=40000)
    page.add_script_tag(path='BlockadeZero.user.js')
    page.set_default_timeout(8000)
    page.click('[data-open=local]')
    page.click('#ok')
    assert page.evaluate('!online && human===2')
    def suggestion():
        page.wait_for_function("""()=> document.querySelector('#bz-layer')?.dataset.action!==undefined""")
        return page.evaluate("""()=>+document.querySelector('#bz-layer').dataset.action""")
    def click_move(m):
        r=page.locator('#board').bounding_box()
        cell=m if m<225 else (m-225)//2
        x=60+50*(cell%15)+25*(m>=225 and m%2==1)
        y=60+50*(cell//15)+25*(m>=225 and m%2==0)
        page.mouse.click(r['x']+x*r['width']/820,r['y']+y*r['height']/820)
    def aligned():
        return page.evaluate("""()=>{const r=board.getBoundingClientRect(),q=document.querySelector('#bz-layer').getBoundingClientRect();
            return ['x','y','width','height'].every(k=>Math.abs(r[k]-q[k])<1)}""")
    m=suggestion()
    assert page.evaluate('legal(s,t).includes('+str(m)+') && moves.length===0')
    assert aligned()
    click_move(m)
    page.wait_for_function('moves.length===1')
    page.wait_for_timeout(300)
    assert page.evaluate('hist[0].a')==m
    assert page.locator('#bz-hints ol li').count()<=4
    page.click('#undo')
    page.wait_for_timeout(250)
    assert suggestion()==m
    # Deliberately make another legal choice, then check the new AP budget.
    alt=page.evaluate('legal(s,t).find(a=>a!=='+str(m)+' && a<225)')
    click_move(alt)
    page.wait_for_function('moves.length===1')
    page.wait_for_timeout(600)
    other=suggestion()
    assert page.evaluate(f'legal(s,t).includes({other})')
    assert page.locator('#bz-hints ol li').count()<=4
    page.click('#bz-hints #toggle')
    assert page.is_hidden('#bz-layer')
    page.click('#bz-hints #toggle')
    assert suggestion()==other
    page.click('#plan')
    page.wait_for_function("document.querySelector('#bz-hints').hidden")
    page.click('#plan')
    suggestion()
    # A reproducible legal sequence from the corner. Two walls isolate A.
    page.click('#undo')
    page.wait_for_function('moves.length===0')
    click_move(225)
    page.wait_for_function('moves.length===1')
    page.wait_for_timeout(300)
    click_move(226)
    page.wait_for_function("moves.length===2")
    if page.evaluate('typeof draftStep==="function"'):
        page.wait_for_function("document.querySelector('#bz-hints').shadowRoot.querySelector('#suggest').textContent.includes('悔棋')")
        assert page.evaluate('!online && human===2')
        page.click('#done')
        page.click('#ok')
    page.wait_for_function('!!s.end')
    page.wait_for_function("document.querySelector('#bz-hints').shadowRoot.querySelector('#toggle').textContent==='赛后复盘'")
    page.click('#bz-hints #toggle')
    page.wait_for_selector('#bz-hints #nav')
    page.wait_for_function("document.querySelector('#bz-hints').shadowRoot.querySelector('#suggest').textContent!=='正在计算…'")
    assert page.evaluate("s.end.join()==='1,224'")
    page.click('#bz-hints #prev')
    page.wait_for_timeout(600)
    assert aligned()
    page.click('#bz-hints #toggle')
    assert page.is_hidden('#bz-layer') and page.evaluate('!!s.end')
    print('Local two-player OK.',url,'first',m,'alternative',alt,'reply',other,flush=True)
    # Use an isolated local position to exercise the exact wall marker.
    page.reload(wait_until='domcontentloaded')
    page.add_script_tag(path='BlockadeZero.user.js')
    page.click('[data-open=local]')
    page.click('#ok')
    page.evaluate("""()=>{if(online||human!==2) throw Error('Expected local practice');s.p=[112,113];render()}""")
    page.wait_for_timeout(700)
    assert suggestion()>=225
    page.set_viewport_size({'width':390,'height':844})
    page.wait_for_timeout(450)
    assert aligned() and page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    for i in range(4):
        m=suggestion()
        assert m>=225 and page.evaluate(f'legal(s,t).includes({m})')
        click_move(m)
        page.wait_for_timeout(250)
    if page.evaluate('typeof draftStep==="function"'):
        page.wait_for_function("document.querySelector('#bz-hints').shadowRoot.querySelector('#suggest').textContent.includes('可胜')")
        assert page.evaluate('!online && human===2')
        page.click('#done')
        page.click('#ok')
    assert page.evaluate('s.end[0]>s.end[1]')
    assert not errors, errors
    print('Wall, partial AP, undo, overlay, end and review OK')
    browser.close()
