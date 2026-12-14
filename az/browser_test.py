"""Optional local test. Requires Playwright and an installed Edge browser."""
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel='msedge', headless=True)
    for human in [1, 0]:
        page = browser.new_page()
        errors = []
        page.on('pageerror',lambda exc: errors.append(str(exc)))
        page.goto(Path('BlockadeZero.html').resolve().as_uri())
        page.click('[data-open=cpu]')
        assert page.eval_on_selector('#difficulty','el=>el.selectedIndex') == 3
        page.select_option('#side',index=human)
        page.click('#ok')
        assert 'BlockadeZero' in page.inner_text('#mode')
        if not human:
            b = page.locator('#board').bounding_box()
            page.mouse.click(b['x']+110*b['width']/820,b['y']+60*b['height']/820)
            assert page.evaluate('moves.length===1')
            page.click('#done')
            page.click('#ok')
        page.wait_for_function('() => turn>=2 && mine() && hist.length>=2',timeout=15000)
        print(page.evaluate('({human,turn,positions:s.p,actions:hist.length})'))
        assert not errors, errors
        page.close()
    for width,height in [(1280,850),(390,844)]:
        page=browser.new_page(viewport={'width':width,'height':height})
        errors=[]
        page.on('pageerror',lambda exc: errors.append(str(exc)))
        page.goto(Path('PlayZero.html').resolve().as_uri())
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        b=page.locator('#board').bounding_box()
        def click(x,y):
            page.mouse.click(b['x']+x*b['width']/15,b['y']+y*b['height']/15)
        click(1,0.5)
        assert page.evaluate('stack.length===1 && s.w[225]===1')
        page.click('#undo')
        click(1.5,0.5)
        page.click('#finish')
        page.wait_for_function('() => mine() && history.length===3',timeout=15000)
        page.select_option('#side',value='1')
        page.click('#restart')
        page.wait_for_function('() => mine() && history.length===2',timeout=15000)
        if page.is_visible('#watch'):
            current=page.evaluate('JSON.stringify(s)')
            page.click('#watch')
            count=page.locator('#games option').count()
            assert count==page.evaluate('matches.length') and count>0
            assert page.evaluate('preview.end.join()===matches[0].area.join()')
            page.select_option('#games',index=count-1)
            assert page.evaluate('JSON.stringify(preview.end)===JSON.stringify(matches.at(-1).area)')
            page.click('#prev')
            assert page.evaluate('!preview.end')
            page.click('#next')
            page.click('#play')
            page.wait_for_function('() => +slider.value>0 && !preview.end')
            page.click('#back')
            assert page.evaluate('JSON.stringify(s)')==current
            assert page.evaluate('!reviewing && mine() && !timer')
        assert not errors,errors
        print('Standalone',width,page.inner_text('#title'))
        page.close()
    browser.close()
