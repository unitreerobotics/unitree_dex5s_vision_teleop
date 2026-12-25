// Keep live polling from overwriting an in-progress brightness drag.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '../showcase/static/index.html'), 'utf8');
const code = fs.readFileSync(path.join(__dirname, '../showcase/static/js/preferences.js'), 'utf8') + '\n' + html.match(/<script>([\s\S]*?)<\/script>/)[1].split('function updateCamera(state)')[0];
const nodes = new Map();
const node = id => {
  if (!nodes.has(id)) {
    let value = '';
    const element = { disabled: true, textContent: '', classList: { toggle() {} } };
    Object.defineProperty(element, 'value', { get: () => value, set: v => value = String(v) });
    nodes.set(id, element);
  }
  return nodes.get(id);
};
const requests = [];
const sandbox = { document: { getElementById: node }, fetch: async (url, options) => {
  const payload = JSON.parse(options.body); requests.push(payload);
  return { ok: true, json: async () => ({ camera: '4', supported: true, writable: true,
    min: -64, max: 64, step: 1, default: 0, value: payload.action === 'reset' ? 0 : payload.value }) };
}};
vm.createContext(sandbox);
vm.runInContext(code + `
cameraInput={active:'4',enabled:true,status:'ready'};
cameraBrightness={camera:'4',supported:true,writable:true,min:-64,max:64,step:1,default:0,value:0};
updateBrightness();`, sandbox);
const slider = node('camera-brightness');
assert.equal(slider.value, '0');
slider.value = '12'; slider.oninput();
vm.runInContext('updateBrightness()', sandbox);
assert.equal(slider.value, '12', 'Polling must preserve the dragged value');
assert.equal(String(node('brightness-value').textContent), '12');
(async () => {
  await slider.onchange();
  assert.equal(requests[0].value, 12);
  assert.equal(slider.value, '12');
  await node('brightness-reset').onclick();
  assert.equal(requests[1].action, 'reset');
  assert.equal(slider.value, '0');
  vm.runInContext("cameraBrightness={camera:'4',supported:false};updateBrightness()", sandbox);
  assert.equal(slider.disabled, true);
  assert.equal(node('brightness-reset').disabled, true);
  console.log('Brightness UI drag, apply, reset and unsupported-device checks passed.');
})().catch(error => { console.error(error); process.exitCode = 1; });
