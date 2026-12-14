// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {formatRelationshipValue} from '../charts/relationship';
import type {ReportData} from './report-data';

const WIDTH = 960;
const MARGIN = 40;
const CONTENT = WIDTH - 2 * MARGIN;
const INK = '#142841';
const MUTED = '#4a6078';
const ACCENT = '#245bc4';
const TRACK = '#eaf0f6';

function setFont(context: CanvasRenderingContext2D, size: number, weight = 450) {
  context.font = weight + ' ' + size + 'px system-ui, sans-serif';
}

function wrap(context: CanvasRenderingContext2D, text: string, width: number) {
  const lines: string[] = [];
  for (const paragraph of text.trim().split(/\n/)) {
    let line = '';
    for (const word of paragraph.split(/\s+/)) {
      const next = line ? line + ' ' + word : word;
      if (context.measureText(next).width <= width) {
        line = next;
        continue;
      }
      if (line) lines.push(line);
      line = '';
      for (const character of word) {
        if (context.measureText(line + character).width > width) {
          lines.push(line);
          line = '';
        }
        line += character;
      }
    }
    lines.push(line);
  }
  return lines;
}

/** Logical dimensions stay the same across export sizes and the preview. */
export function drawReport(
  canvas: HTMLCanvasElement,
  image: HTMLImageElement,
  data: ReportData,
  title: string,
  notes: string,
  scale: number
) {
  const drawing = canvas.getContext('2d');
  if (!drawing) throw new Error('Canvas preview unavailable.');
  const context = drawing;
  if (data.credits.join('').length + data.caption.length > 10000) {
    throw new Error('Too many layer credits for one page. Hide some layers and try again.');
  }

  // Portrait captures can share the page with the legend. Never crop the map or swipe.
  const aspect = image.naturalWidth / image.naturalHeight;
  const alongside = aspect <= 1.24 && data.fields.length === 1 && data.fields[0].summary;
  const mapWidth = Math.min(alongside ? 504 : CONTENT, 900 * aspect);
  const mapHeight = mapWidth / aspect;
  const gap = 30;
  const fieldWidth = alongside
    ? CONTENT - mapWidth - gap
    : data.fields.length === 1
      ? CONTENT
      : (CONTENT - gap) / 2;
  setFont(context, 33, 720);
  const titles = wrap(context, title, CONTENT);
  setFont(context, 15);
  const captions = wrap(context, data.caption, CONTENT);
  const paragraphs = notes.trim() ? wrap(context, notes, CONTENT) : [];
  setFont(context, 13);
  const sources = data.credits.flatMap(item => wrap(context, item, CONTENT));
  const top = 75 + titles.length * 43 + captions.length * 22;
  const legendHeight = Math.max(
    ...data.fields.map(field => 68 + (field.summary ? 52 : 0) + field.classes.length * 26)
  );
  const bodyHeight = alongside ? Math.max(mapHeight, legendHeight) : mapHeight + gap + legendHeight;
  const footer = top + bodyHeight + 16;
  const sourceTop = footer + (paragraphs.length ? 24 + paragraphs.length * 22 : 0);
  const height = Math.ceil(sourceTop + sources.length * 19 + (sources.length ? 63 : 20));
  if (height * scale > 6800) {
    throw new Error(
      'This report is too tall. Shorten your notes, hide layers or choose a smaller size.'
    );
  }

  canvas.width = WIDTH * scale;
  canvas.height = height * scale;
  context.scale(scale, scale);
  function rectangle(x: number, y: number, width: number, blockHeight: number, color: string) {
    context.fillStyle = color;
    context.fillRect(x, y, width, blockHeight);
  }
  function label(
    text: string,
    x: number,
    y: number,
    width: number,
    size: number,
    weight = 450,
    color = INK,
    align: CanvasTextAlign = 'left'
  ) {
    setFont(context, size, weight);
    context.textAlign = align;
    context.fillStyle = color;
    context.fillText(text, x, y, width);
  }
  rectangle(0, 0, WIDTH, height, '#ffffff');
  rectangle(MARGIN, 32, 26, 4, ACCENT);
  label('SPATIAL ANALYSIS', MARGIN + 36, 39, 250, 13, 700, ACCENT);
  const layers = data.layerCount === 1 ? '1 layer' : data.layerCount + ' layers';
  label(
    layers + '   /   Web Mercator   /   North up',
    WIDTH - MARGIN,
    39,
    460,
    13,
    550,
    MUTED,
    'right'
  );
  titles.forEach((line, index) => label(line, MARGIN, 84 + index * 43, CONTENT, 33, 720));
  captions.forEach((line, index) =>
    label(line, MARGIN, 72 + titles.length * 43 + index * 22, CONTENT, 15, 450, MUTED)
  );

  const left = alongside ? MARGIN : (WIDTH - mapWidth) / 2;
  const mapTop = top + (alongside ? (bodyHeight - mapHeight) / 2 : 0);
  context.imageSmoothingQuality = 'high';
  context.drawImage(image, left, mapTop, mapWidth, mapHeight);
  if (data.split !== undefined) {
    const divider = left + data.split * mapWidth;
    rectangle(divider - 2, mapTop, 4, mapHeight, '#142841aa');
    rectangle(divider - 1, mapTop, 2, mapHeight, '#ffffff');
  }

  data.fields.forEach((field, index) => {
    const start = alongside ? left + mapWidth + gap : MARGIN + index * (fieldWidth + gap);
    const end = start + fieldWidth;
    const legendTop = alongside ? top + (bodyHeight - legendHeight) / 2 : top + mapHeight + gap;
    const name = [field.side, field.label].filter(Boolean).join('  /  ');
    label(name, start, legendTop + 19, fieldWidth, 19, 690);
    const method = field.method + (field.summary ? '  ·  Full-layer breaks' : '');
    label(method, start, legendTop + 42, fieldWidth * 0.7, 13, 450, MUTED);
    label('Matches', end, legendTop + 42, fieldWidth * 0.28, 13, 550, MUTED, 'right');
    const peak = Math.max(1, ...field.classes.map(item => item.count));
    field.classes.forEach((item, row) => {
      const position = legendTop + 55 + row * 26;
      const barLeft = start + fieldWidth * 0.49;
      const barWidth = fieldWidth * 0.51 - 70;
      rectangle(start, position, 14, 14, item.color);
      label(item.label, start + 22, position + 12, barLeft - start - 30, 14);
      rectangle(barLeft, position + 2, barWidth, 10, TRACK);
      rectangle(barLeft, position + 2, (item.count / peak) * barWidth, 10, item.color);
      label(item.count.toLocaleString('en-US'), end, position + 12, 65, 14, 600, INK, 'right');
    });
    if (field.summary) {
      const {mean, median, count} = field.summary;
      const baseline = legendTop + 63 + field.classes.length * 26;
      const metrics = [
        ['Mean', mean],
        ['Median', median],
        ['Valid values', count]
      ] as const;
      rectangle(start, baseline - 5, fieldWidth, 1, TRACK);
      metrics.forEach(([name, value], column) => {
        const horizontal = start + (column * fieldWidth) / 3;
        const formatted =
          name === 'Valid values'
            ? value.toLocaleString('en-US')
            : Number.isFinite(value)
              ? formatRelationshipValue(value, 6)
              : '—';
        label(name, horizontal, baseline + 15, fieldWidth / 3 - 8, 13, 450, MUTED);
        label(formatted, horizontal, baseline + 39, fieldWidth / 3 - 8, 18, 650);
      });
    }
  });

  rectangle(MARGIN, footer, CONTENT, 1, '#dbe2ec');
  paragraphs.forEach((line, index) => label(line, MARGIN, footer + 28 + index * 22, CONTENT, 15));
  if (sources.length) label('LAYERS & SOURCES', MARGIN, sourceTop + 28, CONTENT, 12, 680, ACCENT);
  sources.forEach((line, index) =>
    label(line, MARGIN, sourceTop + 51 + index * 19, CONTENT, 13, 450, MUTED)
  );
}
