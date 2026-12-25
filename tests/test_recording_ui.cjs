// Exercise the recording lifecycle without screen permissions or hardware.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const nodes = {};
const track = {
  addEventListener(event, handler) { this[event] = handler; },
  stop() { this.stopped = true; },
};
const stream = {getTracks: () => [track], getVideoTracks: () => [track]};
const mediaDevices = {
  async getDisplayMedia(options) {
    assert.equal(options.audio, false);
    return stream;
  },
};
class MediaRecorder {
  static isTypeSupported(type) { return type.startsWith('video/webm'); }
  constructor(source, options) {
    assert.equal(source, stream);
    this.mimeType = options.mimeType;
  }
  start() { this.state = 'recording'; }
  stop() {
    this.state = 'inactive';
    this.ondataavailable({data: new Blob(['last frame'], {type: this.mimeType})});
    this.onstop();
  }
}
const context = {
  navigator: {mediaDevices}, MediaRecorder, Blob, URL, performance, setInterval, clearInterval,
  window: {MediaRecorder, addEventListener() {}, removeEventListener() {}},
  document: {getElementById: id => nodes[id] ??= {
    setAttribute(name, value) { this[name] = value; },
    removeAttribute(name) { delete this[name]; },
    click() { this.clicked = true; },
  }},
  setLabel(node, value) { node.textContent = value; },
};
vm.runInNewContext(fs.readFileSync('showcase/static/js/recording.js', 'utf8'), context);

(async () => {
  const button = nodes.record;
  const download = nodes['record-download'];
  for (const endFromBrowser of [true, false]) {
    track.stopped = download.clicked = false;
    await button.onclick();
    assert.equal(button['aria-pressed'], 'true');
    if (endFromBrowser) track.ended();
    else await button.onclick();
    assert.equal(track.stopped, true);
    assert.equal(button['aria-pressed'], 'false');
    assert.equal(download.clicked, true);
    assert.match(download.download, /\.webm$/);
    assert.equal(await (await fetch(download.href)).text(), 'last frame');
    nodes['record-dismiss'].onclick();
    assert.equal(download.href, undefined);
  }
  mediaDevices.getDisplayMedia = async () => { throw new DOMException('', 'NotAllowedError'); };
  await button.onclick();
  assert.equal(button.disabled, false);
  assert.match(nodes['record-message'].textContent, /取消/);
  delete mediaDevices.getDisplayMedia;
  await button.onclick();
  assert.match(nodes['record-message'].textContent, /不支持/);
  console.log('Recording, external stop, download, cancellation and unsupported browser passed.');
})().catch(error => { console.error(error); process.exit(1); });
