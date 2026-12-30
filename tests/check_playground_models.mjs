// SPDX-License-Identifier: AGPL-3.0-only
// Validate the actual release weights and graph plan shipped by the playground.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { runInNewContext } from 'node:vm';
import { parseModel, compilePlan } from '../runtime/loader.js';
const site = process.argv[2];
assert.ok(site, 'usage: node tests/check_playground_models.mjs <site>');
const info = JSON.parse(fs.readFileSync(path.join(site,'demo-info.json'),'utf8'));
assert.equal(info.schema,1);
assert.equal(info.models.length,2);
for (const entry of info.models) assert.equal(entry.task,'sr');
for (const entry of info.models) {
  const dir=path.join(site,'models',entry.id);
  const model=parseModel(
    fs.readFileSync(path.join(dir,'graph.json'),'utf8'),
    fs.readFileSync(path.join(dir,'model.json'),'utf8'),
    fs.readFileSync(path.join(dir,'model.bin'))
  );
  const meta=model.info();
  assert.equal(meta.name,entry.label);
  assert.equal(meta.task,entry.task);
  assert.equal(meta.params,entry.parameters);
  for (const [w,h] of [[192,128],[320,192],[480,288]]) {
    const plan=compilePlan(model,w,h,entry.task==='sr'?1:meta.defaultK);
    assert.ok(plan.pairSteps.length>0);
    if(entry.task==='sr'){
      assert.equal(plan.task,'sr');
      assert.equal(meta.scale,2);
      assert.deepEqual(plan.tensorMeta.get(plan.finalIds.render),{c:3,h:h*2,w:w*2});
      assert.equal(plan.midSteps.length,0);
    }else{
      assert.ok(plan.midSteps.length>0);
      assert.ok(plan.finalIds.flow_tq&&plan.finalIds.vis_tq&&plan.finalIds.R_t);
    }
  }
  console.log(entry.label,'release graph and all three input sizes validated');
}

// Historical documentation entries must remain fixed-origin and work without JS.
const redirects = {
  'docs/index.html': 'https://docs.cbnv.me/frameflow/docs/',
  'en/index.html': 'https://docs.cbnv.me/frameflow/en/',
  'en/docs/index.html': 'https://docs.cbnv.me/frameflow/en/docs/',
};
for (const [file, target] of Object.entries(redirects)) {
  const html = fs.readFileSync(path.join(site, file), 'utf8');
  assert.equal(html.match(/<link rel="canonical" href="([^"]+)">/)?.[1], target);
  assert.equal(html.match(/<a id="destination" href="([^"]+)">/)?.[1], target);
  assert.equal(html.match(/<noscript><meta http-equiv="refresh" content="0; url=([^"]+)"><\/noscript>/)?.[1], target);
  assert.ok(fs.statSync(path.join(site, 'anti-claude.js')).isFile(), 'anti-claude.js must be packaged alongside redirects');
  const extScripts = [...html.matchAll(/<script\b[^>]*\bsrc\s*=[^>]*><\/script>/gi)];
  assert.equal(extScripts.length, 1, 'redirects must only load the first-party anti-claude guard');
  assert.equal(extScripts[0][0], '<script src="/anti-claude.js" data-anti-claude="1"></script>');
  assert.doesNotMatch(html.replace(extScripts[0][0], ''), /<script\b[^>]*\bsrc\s*=/i, 'redirects must not load any other external script');
  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.equal(scripts.length, 1);
  for (const [search, hash] of [
    ['', ''],
    ['?q=a%2Bb&redirect=https%3A%2F%2Fexample.invalid%2F&value=%26', '#overview-scope-boundaries'],
  ]) {
    const link = { href: target };
    const replaced = [];
    runInNewContext(scripts[0][1], {
      URL,
      location: { search, hash, replace: url => replaced.push(url) },
      document: { getElementById: id => {
        assert.equal(id, 'destination');
        return link;
      } },
    }, { timeout: 1000 });
    assert.deepEqual(replaced, [target + search + hash]);
    assert.equal(link.href, replaced[0]);
    assert.equal(new URL(link.href).origin, 'https://docs.cbnv.me');
  }
}
console.log('All three documentation redirects, canonical links, no-JS targets and query/hash handling validated');
