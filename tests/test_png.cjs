const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../static/png.js'), 'utf8');
function capture(options = {}) {
  const renders = [], positions = [], downloads = [];
  const canvas = {
    getContext: () => ({
      fillRect() {},
      drawImage: (_, x, y, w, h) => positions.push([x, y, w, h])
    }),
    toBlob: callback => callback(options.failEncoding ? null : {})
  };
  const link = { click() { downloads.push(this.download); }, remove() {} };
  const context = vm.createContext({
    Plotly: { toImage: async (plot, size) => { renders.push({ plot, size }); return 'data:image/png;base64,'; } },
    Image: class { async decode() {} },
    document: { createElement: tag => tag === 'canvas' ? canvas : link, body: { append() {} } },
    URL: { createObjectURL: () => 'blob:png', revokeObjectURL() {} },
    setTimeout() {}
  });
  vm.runInContext(source, context);
  return { exportPng: context.downloadPlotPng, canvas, renders, positions, downloads };
}
const panel = (width, height) => ({ getBoundingClientRect: () => ({ width, height }) });

test('renders every visible panel in order and downloads one lossless image', async () => {
  const c = capture(), a = panel(300, 120), b = panel(280, 90);
  await c.exportPng([a, b], 'RL:Y1/X1');
  assert.deepEqual(c.renders.map(r => r.plot), [a, b]);
  assert.deepEqual(c.renders.map(r => r.size.format), ['png', 'png']);
  assert.deepEqual([c.canvas.width, c.canvas.height], [600, 420]);
  assert.deepEqual(c.positions, [[0, 0, 600, 240], [0, 240, 560, 180]]);
  assert.deepEqual(c.downloads, ['RL-Y1-X1.png']);
});

test('honors the spectrum dimensions and scales down unusually large reports', async () => {
  const c = capture();
  await c.exportPng([panel(600, 210)], 'spectrum', { width: 1400, height: 650 });
  assert.deepEqual([c.canvas.width, c.canvas.height], [2800, 1300]);
  await c.exportPng(Array.from({ length: 60 }, () => panel(1400, 350)), 'diagnostic');
  assert.ok(c.canvas.height <= 16384);
  const last = c.positions.at(-1);
  assert.equal(last[1] + last[3], c.canvas.height);
});

test('empty and failed exports do not download a file', async () => {
  const c = capture({ failEncoding: true });
  await assert.rejects(c.exportPng([], 'empty'));
  await assert.rejects(c.exportPng([panel(100, 100)], 'failed'));
  assert.equal(c.downloads.length, 0);
});
