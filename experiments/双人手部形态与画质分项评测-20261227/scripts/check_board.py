"""Local file:// report smoke and exhaustive image/slot consistency checks in Chromium."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

base=Path(__file__).resolve().parents[1]
uri=(base/'report/双人手部质量复核.html').as_uri()
errors=[]
with sync_playwright() as p:
    b=p.chromium.launch()
    t=b.new_page(viewport={'width':1440,'height':1000})
    t.set_default_timeout(6000)
    t.on('pageerror',lambda e:errors.append(str(e)))
    t.on('request',lambda q:errors.append(q.url) if not q.url.startswith(('file:', 'blob:')) else None)
    t.goto(uri)
    t.wait_for_selector('.hrow')
    assert t.locator('#case option').count()==80
    checks=t.evaluate("""()=>{
      let n=0;
      for(let split of ['pilot','all','rest','strict']){
       $('split').value=split;
       for(let variant of ['space','bgr']){
        $('color').value=variant;setMethods();
        for(let m of ['default','pilot']){
         $('mode').value=m; summary();
         for(let a of arms()){
          let q=totals(pool(),a),r=stats.split[split][a][m];
          if(q.tp!==r.tp||q.fp!==r.fp||q.ua!==r.unknown_alert||q.covered!==r.found||q.p!==r.p||q.n!==r.n||q.u!==r.u)throw Error(a+split+m);
          n++
         }
        }
       }
      }
      return n}""")
    assert checks==80
    t.reload()
    t.wait_for_selector('.hrow')
    n=t.evaluate("""async()=>{
      let total=0;
      for(let e of frames) {
       current=e.id;
       await draw(e,++job);
       if(document.querySelectorAll('.hrow').length!==4||document.querySelectorAll('canvas').length!==(e.refs.target_gt_b?25:24))throw Error(e.id);
       total+=4;
      }
      return total
    }""")
    assert n==320
    t.locator('[data-jump="Task_002/C01"]').click()
    t.wait_for_function("document.querySelector('#picture h3').innerText==='Task_002/C01'")
    t.locator('.hrow figure button').first.click()
    t.locator('#actual').click()
    assert t.locator('dialog[open] #zoom.big canvas').count()==1
    t.keyboard.press('Escape')
    t.select_option('#status','FN')
    assert '20 个' in t.inner_text('#pos')
    t.select_option('#status','TP')
    assert '2 个' in t.inner_text('#pos')
    with t.expect_download() as dl:
        t.click('#csv')
    assert len(dl.value.path().read_text(encoding='utf-8-sig').splitlines())==3
    t.select_option('#arm','spaceB')
    assert '没有符合' in t.inner_text('#picture')
    t.select_option('#arm','spaceA')
    t.select_option('#status','')
    t.select_option('#split','strict')
    assert t.locator('#case option').count()==56
    t.select_option('#color','bgr')
    t.select_option('#sort','high')
    t.fill('#threshold','0.95')
    t.locator('#threshold').press('Tab')
    assert t.input_value('#mode')=='manual'
    assert '0.95' in t.inner_text('#metrics')
    t.click('#kind')
    assert 'ROC' in t.inner_text('#kind')
    t.check('#faint')
    t.check('#roi')
    t.uncheck('#boxes')
    t.check('#boxes')
    t.select_option('#label','fused_fingers')
    assert '1 个' in t.inner_text('#pos')
    t.reload()
    t.wait_for_selector('canvas')
    t.screenshot(path=str(base/'logs/overview.png'))
    t.locator('.hrow').nth(1).screenshot(path=str(base/'logs/example.png'))
    for width in (1366,960,390):
        t.set_viewport_size(dict(width=width,height=850))
        assert t.evaluate("document.documentElement.scrollWidth<=innerWidth"),width
    assert not errors,errors
    b.close()
print('80 summary comparisons, 80 frames, 320 slots, 4 viewport widths, filters, threshold, CSV, zoom, offline OK')
