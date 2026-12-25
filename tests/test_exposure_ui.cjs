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
    const element = { disabled: true, checked: false, textContent: '', checkValidity: () => true, classList: { toggle() {} } };
    Object.defineProperty(element, 'value', { get: () => value, set: v => value = String(v) });
    nodes.set(id, element);
  }
  return nodes.get(id);
};
const state = { camera: '6', supported: true, min: 1, max: 10000, step: 1,
  value: 166, default: 166, unit_ms: .1, auto_enabled: true,
  auto_toggle_available: true, writable: false, resettable: true };
const requests = [];
const sandbox = { document: { getElementById: node }, fetch: async (url, options) => {
  const payload = JSON.parse(options.body); requests.push(payload);
  if (payload.action === 'auto') state.auto_enabled = payload.enabled;
  if (payload.action === 'set') state.value = payload.value;
  if (payload.action === 'reset') { state.value = 166; state.auto_enabled = true; }
  state.writable = !state.auto_enabled;
  return { ok: true, json: async () => ({ ...state }) };
}, initial: { ...state } };
vm.createContext(sandbox);
vm.runInContext(code + "cameraInput={active:'6',enabled:true,status:'ready'};cameraExposure=initial;updateExposure();", sandbox);
assert.equal(node('camera-exposure').disabled, true);
assert.equal(node('exposure-number').value, '16.6');
(async () => {
  node('exposure-auto').checked = false;
  await node('exposure-auto').onchange();
  assert.equal(requests[0].enabled, false);
  assert.equal(node('camera-exposure').disabled, false);
  node('camera-exposure').value = '100'; node('camera-exposure').oninput();
  vm.runInContext('updateExposure()', sandbox);
  assert.equal(node('camera-exposure').value, '100');
  assert.equal(node('exposure-number').value, '10');
  await node('camera-exposure').onchange();
  assert.equal(requests[1].value, 100);
  node('exposure-number').value = '12.3'; node('exposure-number').oninput();
  await node('exposure-number').onchange();
  assert.equal(requests[2].value, 123);
  const count = requests.length;
  node('exposure-number').value = '12.35'; node('exposure-number').oninput();
  await node('exposure-number').onchange();
  assert.equal(requests.length, count, 'Invalid time must not send a request');
  await node('exposure-reset').onclick();
  assert.equal(node('exposure-auto').checked, true);
  assert.equal(node('camera-exposure').disabled, true);
  assert.equal(node('exposure-number').value, '16.6');
  vm.runInContext("cameraExposure={camera:'6',supported:false};updateExposure()", sandbox);
  assert.equal(node('exposure-auto').disabled, true);
  assert.equal(node('exposure-reset').disabled, true);
  console.log('Exposure UI automatic/manual toggle, drag, ms entry, validation and reset checks passed.');
})().catch(error => { console.error(error); process.exitCode = 1; });
