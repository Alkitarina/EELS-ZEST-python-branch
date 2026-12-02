'use strict';

// Capture the visible Plotly panels in order, including axes, legends and zoom.
async function downloadPlotPng(panels, filename, size = {}) {
  const plots = Array.from(panels);
  if (!plots.length) throw new Error('当前没有可导出的图表');
  const frames = plots.map(plot => {
    const rect = plot.getBoundingClientRect();
    return {
      width: Math.max(1, Math.round(size.width || rect.width)),
      height: Math.max(1, Math.round(size.height || rect.height))
    };
  });
  const width = Math.max(...frames.map(frame => frame.width));
  const height = frames.reduce((sum, frame) => sum + frame.height, 0);
  // Keep long diagnostic sheets inside browser canvas limits.
  const scale = Math.min(2, 16384 / Math.max(width, height), Math.sqrt(32e6 / (width * height)));
  const canvas = document.createElement('canvas');
  canvas.width = Math.ceil(width * scale);
  canvas.height = Math.ceil(height * scale);
  const context = canvas.getContext('2d');
  context.fillStyle = 'white';
  context.fillRect(0, 0, canvas.width, canvas.height);
  let top = 0;
  for (const [i, plot] of plots.entries()) {
    const frame = frames[i];
    const image = new Image();
    image.src = await Plotly.toImage(plot, {format: 'png', ...frame, scale});
    await image.decode();
    const bottom = Math.round((top + frame.height) * scale);
    context.drawImage(image, 0, Math.round(top * scale), Math.round(frame.width * scale), bottom - Math.round(top * scale));
    top += frame.height;
  }
  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
  if (!blob) throw new Error('浏览器未能生成 PNG');
  const link = document.createElement('a');
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = filename.replace(/[<>:"/\\|?*]/g, '-') + '.png';
  document.body.append(link);
  try { link.click(); } finally { link.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000); }
}
