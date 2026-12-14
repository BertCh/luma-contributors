// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {
  createSyntheticImageRegistration,
  getRegistrationResiduals,
  runImageRegistration,
  type ImageRegistrationResult,
  type PixelPoint,
  type RegistrationImage
} from './index';

const COLORS = {
  inlier: '#78f3cc',
  outlier: '#ffc16a',
  excluded: '#f8a9c9',
  control: '#d7e0ff',
  unclassified: '#ffffff'
};
const example = createSyntheticImageRegistration();
const button = document.querySelector<HTMLButtonElement>('#run')!;
const status = document.querySelector<HTMLElement>('#run-status')!;
const results = document.querySelector<HTMLElement>('#results')!;
const firstCanvas = document.querySelector<HTMLCanvasElement>('#first-image')!;
const secondCanvas = document.querySelector<HTMLCanvasElement>('#second-image')!;

paintImage(firstCanvas, example.first);
paintImage(secondCanvas, example.second);
button.addEventListener('click', async () => {
  button.disabled = true;
  if (!results.hidden) {
    results.hidden = true;
    paintImage(firstCanvas, example.first);
    paintImage(secondCanvas, example.second);
  }
  status.textContent = 'Running the registration graph…';
  try {
    const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
    try {
      renderResults(await runImageRegistration(device, example));
    } finally {
      device.destroy();
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    status.textContent = `Registration failed: ${message}`;
  } finally {
    button.disabled = false;
  }
});

function renderResults(result: ImageRegistrationResult) {
  const diagnostics = getRegistrationResiduals(result, example.controlPoints);
  const first = paintImage(firstCanvas, example.first);
  const second = paintImage(secondCanvas, example.second);
  for (const pair of diagnostics.pairs) {
    const color =
      pair.classification === 'Host inlier'
        ? COLORS.inlier
        : pair.classification === 'Host outlier'
          ? COLORS.outlier
          : COLORS.unclassified;
    drawMarker(first, pair.source, color, 'circle');
    drawMarker(second, pair.observed, color, 'circle');
    if (pair.residual) drawLine(second, pair.residual.recovered, pair.observed, color);
  }
  for (const feature of diagnostics.unmatched) {
    if (feature.point.every(Number.isFinite)) {
      drawMarker(
        feature.image === 'First' ? first : second,
        feature.point,
        COLORS.excluded,
        'cross'
      );
    }
  }
  for (const control of diagnostics.controls) {
    drawMarker(first, control.first, COLORS.control, 'square');
    drawMarker(second, control.second, COLORS.control, 'square');
    if (control.residual) {
      drawLine(second, control.second, control.residual.recovered, COLORS.control);
      drawMarker(second, control.residual.recovered, COLORS.control, 'plus');
    }
  }

  replaceTableRows(
    '#control-rows',
    diagnostics.controls.map(control => [
      formatPoint(control.first),
      formatPoint(control.second),
      control.residual ? formatPoint(control.residual.recovered) : '—',
      formatDistance(control.residual?.distance)
    ])
  );
  replaceTableRows('#match-rows', [
    ...diagnostics.pairs.map(pair => [
      String(pair.leftRow),
      String(pair.rightRow),
      pair.score.toFixed(3),
      formatDistance(pair.residual?.distance),
      pair.classification
    ]),
    ...diagnostics.unmatched.map(feature => [
      feature.image === 'First' ? String(feature.row) : '—',
      feature.image === 'Second' ? String(feature.row) : '—',
      '—',
      '—',
      feature.classification
    ])
  ]);
  document.querySelector('#operator-status')!.textContent = JSON.stringify(
    {
      first: result.first.status,
      second: result.second.status,
      matches: result.matches.status,
      affine: {
        validity: result.affine.validity,
        inlierCount: result.affine.inlierCount,
        coefficients: result.affine.validity ? Array.from(result.affine.coefficients) : undefined,
        status: result.affine.status
      }
    },
    null,
    2
  );
  const count = result.matches.status.count;
  const fit = result.affine.validity
    ? `${result.affine.inlierCount} GPU consensus inliers`
    : 'affine fit unavailable';
  const completeness = result.matches.status.complete ? '' : ' Match output is incomplete.';
  status.textContent = `${count} mutual matches · ${fit}.${completeness}`;
  results.hidden = false;
}

function paintImage(canvas: HTMLCanvasElement, image: RegistrationImage) {
  const source = document.createElement('canvas');
  source.width = image.width;
  source.height = image.height;
  const sourceContext = source.getContext('2d')!;
  const pixels = sourceContext.createImageData(image.width, image.height);
  for (let index = 0; index < image.values.length; index++) {
    const shade = image.values[index] * 255;
    pixels.data.set([shade * 0.89, shade * 0.98, shade, 255], index * 4);
  }
  sourceContext.putImageData(pixels, 0, 0);
  const scale = 5;
  canvas.width = image.width * scale;
  canvas.height = image.height * scale;
  const context = canvas.getContext('2d')!;
  context.scale(scale, scale);
  context.imageSmoothingEnabled = false;
  context.drawImage(source, 0, 0);
  context.translate(0.5, 0.5);
  context.lineWidth = 0.65;
  return context;
}

function drawMarker(
  context: CanvasRenderingContext2D,
  point: PixelPoint,
  color: string,
  shape: 'circle' | 'square' | 'cross' | 'plus'
) {
  const [column, row] = point;
  context.strokeStyle = color;
  context.beginPath();
  switch (shape) {
    case 'circle':
      context.arc(column, row, 1.4, 0, 2 * Math.PI);
      break;
    case 'square':
      context.rect(column - 1.7, row - 1.7, 3.4, 3.4);
      break;
    case 'cross':
      context.moveTo(column - 1.4, row - 1.4);
      context.lineTo(column + 1.4, row + 1.4);
      context.moveTo(column - 1.4, row + 1.4);
      context.lineTo(column + 1.4, row - 1.4);
      break;
    case 'plus':
      context.moveTo(column - 1, row);
      context.lineTo(column + 1, row);
      context.moveTo(column, row - 1);
      context.lineTo(column, row + 1);
      break;
  }
  context.stroke();
}

function drawLine(
  context: CanvasRenderingContext2D,
  start: PixelPoint,
  end: PixelPoint,
  color: string
) {
  context.strokeStyle = color;
  context.beginPath();
  context.moveTo(...start);
  context.lineTo(...end);
  context.stroke();
}

function replaceTableRows(selector: string, rows: readonly (readonly string[])[]) {
  document.querySelector(selector)!.replaceChildren(
    ...rows.map(values => {
      const row = document.createElement('tr');
      for (const value of values) row.insertCell().textContent = value;
      return row;
    })
  );
}

function formatPoint(point: PixelPoint) {
  return `(${point[0].toFixed(2)}, ${point[1].toFixed(2)})`;
}

function formatDistance(distance: number | undefined) {
  if (distance === undefined) return '—';
  return distance > 0 && distance < 0.0005 ? distance.toExponential(2) : distance.toFixed(3);
}
