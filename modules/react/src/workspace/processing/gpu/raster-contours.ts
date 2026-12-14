// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateMaximumCount} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUIsolinesParameterValues,
  GPU_ISOLINES_PARAMETER_LENGTH,
  GPUIsolines
} from '@luma-contributors/analysis/raster-analysis';
import type {ToolImplementation, ToolValues} from '../types';
import {measureContourLengths, packContourSegments, publishContours} from './gr-3-contour-output';
import {
  createRasterOutputCheck,
  getRasterLayout,
  packRasterBand,
  requireRasterDevice,
  runRasterPass,
  validateRasterStorage,
  type RasterDeviceLimits
} from './gr-3-raster';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTORS = ['GPUIsolines', 'GPUGeometryMeasures'] as const;
const MAXIMUM_SEGMENTS = 250_000;
const NO_LINES = 'No contour lines crossed valid cells. Check the level and surface extent.';

export function planContourStorage(
  width: number,
  height: number,
  levelCount: number,
  limits: RasterDeviceLimits
) {
  const cells = (width - 1) * (height - 1);
  const maximumSegments = cells * levelCount * 2;
  validateMaximumCount('GPUIsolines', 'maximum required segments', maximumSegments, 0xffffffff);
  const segmentCapacity = Math.min(maximumSegments, MAXIMUM_SEGMENTS);
  // Two scan planes, conservative scan scratch, inputs, outputs and result staging.
  validateRasterStorage(
    'GPUIsolines',
    limits,
    Math.max(16 * segmentCapacity, 4 * GPU_ISOLINES_PARAMETER_LENGTH, 4 * width * height),
    32 * width * height + 56 * segmentCapacity + 256
  );
  return segmentCapacity;
}

export function packContourLevels(values: ToolValues, minimum: number, maximum: number) {
  if (!(minimum < maximum))
    throw new Error(
      'Choose a grid with a finite range of different float32 values or choose the CPU engine.'
    );
  const range = maximum - minimum;
  if (!Number.isFinite(Math.fround(range)))
    throw new Error(
      'The contour elevation range exceeds float32 interpolation. Choose the CPU engine.'
    );
  const single = values['mode'] === 'single';
  const count = single ? 1 : Number(values['count']);
  validateCapacity('GPUIsolines', 'contour level count', count, 1, 32);
  if (single) {
    const level = Math.fround(Number(values['level']));
    if (!Number.isFinite(level))
      throw new Error('Enter a finite float32 contour threshold or choose the CPU engine.');
    return new Float32Array([level]);
  }
  const levels = Float32Array.from({length: count}, (_, index) =>
    Math.fround(minimum + range * ((index + 1) / (count + 1)))
  );
  for (const [index, level] of levels.entries()) {
    if (!(level > (index === 0 ? minimum : levels[index - 1]) && level < maximum))
      throw new Error(
        'Automatic contour levels coincide at float32 precision. Reduce the number of levels or choose the CPU engine.'
      );
  }
  return levels;
}

const rasterContours: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU uses float32 marching squares with a bilinear saddle rule, so lines and segment counts can differ from the CPU’s fixed triangles. A corner at the level counts as high, and one missing corner excludes the whole square.',
  async run(input) {
    const device = requireRasterDevice(input, 'Raster contours');
    const layout = getRasterLayout(input, 'Raster contours');
    // Each published level has four attributes and may own several disconnected segments.
    const checkOutput = createRasterOutputCheck(input, 4);
    const {width, height} = layout;
    if (width < 2 || height < 2) throw new Error(NO_LINES);
    const {values, minimum, maximum} = packRasterBand(input, layout);
    const levels = packContourLevels(input.values, minimum, maximum);
    const capacity = planContourStorage(width, height, levels.length, device.limits);
    // Interpolate in sample coordinates and place the output on the geographic grid in float64.
    const grid = {
      width,
      height,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'point'
    } as const;
    const packed = await runRasterPass(
      input,
      device,
      'workspace-contours',
      'Tracing contours',
      ({graph, storage}) => {
        const raster = storage('values', 'float32', values);
        const thresholds = storage('levels', 'float32', levels);
        const parameters = storage(
          'parameters',
          'float32',
          getGPUIsolinesParameterValues({levelCount: levels.length}, grid)
        );
        const segments = storage('segments', 'float32x4', capacity);
        const segmentLevels = storage('segment-levels', 'uint32', capacity);
        const segmentEdges = storage('segment-edges', 'uint32x2', capacity);
        const count = storage('segment-count', 'uint32', 1);
        const overflow = storage('segment-overflow', 'uint32', 1);
        graph.add(
          new GPUIsolines({
            grid,
            values: raster.view,
            levels: thresholds.view,
            parameters: parameters.view,
            output: {
              segments: segments.view,
              segmentLevels: segmentLevels.view,
              segmentEdges: segmentEdges.view,
              status: {count: count.view, overflow: overflow.view}
            }
          })
        );
        return {segments, segmentLevels, segmentEdges, count, overflow};
      },
      async outputs => {
        const {signal} = input;
        checkStatusWord(
          await readUint32Buffer(outputs.overflow.buffer, signal, 1),
          'GPUIsolines segment capacity (' +
            capacity.toLocaleString() +
            ' segments). Reduce the number of levels or subset the surface'
        );
        const [count] = await readUint32Buffer(outputs.count.buffer, signal, 1);
        validateCapacity('GPUIsolines', 'published segment count', count, 0, capacity);
        const levelRows = await readUint32Buffer(outputs.segmentLevels.buffer, signal, count);
        const segments = await readFloat32Buffer(outputs.segments.buffer, signal, 4 * count);
        const segmentEdges = await readUint32Buffer(outputs.segmentEdges.buffer, signal, 2 * count);
        return packContourSegments(
          layout,
          values,
          levels,
          {levelRows, segments, segmentEdges},
          checkOutput
        );
      },
      [0.1, 0.45]
    );
    if (!packed.groupIds.length) throw new Error(NO_LINES);
    const lengths = await measureContourLengths(input, device, packed);
    const contours = publishContours(levels, packed.groups, lengths);
    input.progress?.(1, 'Contours ready');
    input.signal.throwIfAborted();
    return {
      name: 'Contours · ' + input.layer.name,
      ...contours,
      source:
        input.layer.name + ' · ' + input.values['field'] + ' · WebGPU · ' + CONTRIBUTORS.join(', '),
      style: {field: 'Level', method: 'equal', palette: 'Viridis', outline: false, size: 1.5}
    };
  }
};

export default rasterContours;
