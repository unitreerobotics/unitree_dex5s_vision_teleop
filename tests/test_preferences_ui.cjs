const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const code = fs.readFileSync('showcase/static/js/preferences.js', 'utf8');
const saved = new Map();

function openConsole(storage) {
  const root = {dataset: {}};
  const buttons = {'language-toggle': {}, 'theme-toggle': {}};
  const title = {data: '手部标定'};
  const context = vm.createContext({
    localStorage: storage, NodeFilter: {SHOW_TEXT: 4}, Event,
    window: {dispatchEvent() {}},
    document: {
      documentElement: root, getElementById: id => buttons[id],
      querySelectorAll: () => [],
      createTreeWalker: () => ({
        currentNode: null,
        nextNode() { return !this.currentNode && (this.currentNode = title); },
      }),
    },
  });
  vm.runInContext(code + '\ninitPreferences()', context);
  return {root, title, context, language: buttons['language-toggle'], theme: buttons['theme-toggle']};
}

const storage = {getItem: key => saved.get(key), setItem: (key, value) => saved.set(key, value)};
const ui = openConsole(storage);
assert.equal(ui.root.lang, 'zh-CN');
assert.equal(ui.root.dataset.theme, 'dark');
const status = {};
ui.context.setLabel(status, '已识别到手，正在跟随控制', ' · 设备反馈 ', 12, ' ms');
ui.language.onclick();
assert.equal(ui.title.data, 'Calibrate hand');
assert.equal(status.textContent, 'Following detected hand. · Feedback age 12 ms');
assert.equal(ui.root.dataset.theme, 'dark');
ui.theme.onclick();
assert.equal(ui.root.lang, 'en');
assert.equal(ui.root.dataset.theme, 'light');
assert.equal(ui.context.translate('正在采集 2/5 食指对指，请保持姿势稳定…'), 'Capturing 2/5 Index pinch. Hold still…');
const next = openConsole(storage);
assert.equal(next.root.lang, 'en');
assert.equal(next.root.dataset.theme, 'light');
ui.language.onclick();
assert.equal(status.textContent, '已识别到手，正在跟随控制 · 设备反馈 12 ms');
assert.equal(ui.title.data, '手部标定');
const blocked = openConsole(null);
blocked.theme.onclick();
assert.equal(blocked.root.dataset.theme, 'light');
console.log('Language, theme, live messages and storage fallback passed.');
