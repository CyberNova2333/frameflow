// SPDX-License-Identifier: AGPL-3.0-only
// Validate the actual release weights and graph plan shipped by the playground.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { parseModel, compilePlan } from '../runtime/loader.js';
const site = process.argv[2];
assert.ok(site, 'usage: node tests/check_playground_models.mjs <site>');
const info = JSON.parse(fs.readFileSync(path.join(site,'demo-info.json'),'utf8'));
assert.equal(info.schema,1);
assert.equal(info.models.length,4);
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
