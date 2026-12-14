// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import {measureDistance, type Coordinate} from '../../map/projection';
import {getFraction} from '../../statistics/numeric';
import {thresholdForValue} from '../threshold';
import {yieldPointWork} from './points-grid';
import {latticeCellCenter, getGrid, getBand} from './raster-grid';
import {bandField, gridRequirement} from './raster-local';
import type {ProcessingTool} from './types';

export const contourTool: ProcessingTool = {
  ...gridRequirement,
  id: 'raster-contours',
  group: 'Terrain',
  name: 'Contour lines',
  question: 'Where does a surface cross a given height or threshold?',
  description:
    'The CPU interpolates within fixed north-west to south-east triangles. WebGPU uses marching squares with a bilinear saddle rule and skips squares with a missing corner. Automatic levels exclude the observed minimum and maximum.',
  output: 'One multipart line per level with total length and segment count.',
  fields: [
    bandField,
    {
      type: 'select',
      key: 'mode',
      label: 'Levels',
      default: 'auto',
      options: [
        {value: 'auto', label: 'Even spacing'},
        {value: 'single', label: 'One threshold'}
      ]
    },
    {
      type: 'number',
      key: 'count',
      label: 'Number of levels',
      default: 10,
      step: 1,
      min: 1,
      max: 32,
      when: {key: 'mode', value: 'auto'}
    },
    {
      type: 'number',
      key: 'level',
      label: 'Threshold',
      default: 0,
      when: {key: 'mode', value: 'single'}
    }
  ],
  async run(input) {
    const grid = getGrid(input);
    const field = String(input.values['field']);
    const band = getBand(input.layer, grid, field);
    let minimum = Infinity;
    let maximum = -Infinity;
    for (const value of band)
      if (Number.isFinite(value)) {
        minimum = Math.min(minimum, value);
        maximum = Math.max(maximum, value);
      }
    if (!(minimum < maximum) || !Number.isFinite(maximum - minimum))
      throw new Error('Choose a grid with a finite range of different values.');
    const single = input.values['mode'] === 'single';
    const limit = Number(input.values['level']);
    // Keep the requested level in the output while tracing float32 ties exactly.
    const offsets = single ? band.map(value => value - thresholdForValue(value, limit)) : undefined;
    const count = single ? 1 : Number(input.values['count']);
    if (!Number.isInteger(count) || count < 1 || count > 32)
      throw new Error('Choose between 1 and 32 contour levels.');
    const features: MapFeature[] = [];
    let segmentCount = 0;
    for (let position = 1; position <= count; position++) {
      await yieldPointWork(input, (position - 1) / count, 'Tracing contours');
      const level = single ? limit : minimum + (maximum - minimum) * (position / (count + 1));
      const offset = (index: number) => (offsets ? offsets[index] : band[index] - level);
      const segments: Coordinate[][] = [];
      const edges = new Set<number>();
      let length = 0;
      function trace(first: number, second: number, third: number) {
        // Edges are half-open at the higher endpoint, to break exact ties.
        const vertices = [first, second, third];
        const ends: Coordinate[] = [];
        for (let side = 0; side < 3; side++) {
          const start = vertices[side];
          const end = vertices[(side + 1) % 3];
          const startOffset = offset(start);
          const endOffset = offset(end);
          if (startOffset > 0 === endOffset > 0) continue;
          const from = latticeCellCenter(grid, start);
          const to = latticeCellCenter(grid, end);
          const fraction = !Number.isFinite(startOffset)
            ? 1
            : !Number.isFinite(endOffset)
              ? 0
              : getFraction(0, startOffset, endOffset);
          ends.push(
            fraction === 0
              ? from
              : fraction === 1
                ? to
                : [from[0] + (to[0] - from[0]) * fraction, from[1] + (to[1] - from[1]) * fraction]
          );
        }
        if (ends.length !== 2) return;
        const distance = measureDistance(ends);
        if (distance === 0) return;
        // A level edge with higher ground on both sides occurs in two triangles.
        const exact = vertices.filter(index => offset(index) === 0);
        if (exact.length === 2) {
          const key = Math.min(...exact) * band.length + Math.max(...exact);
          if (edges.has(key)) return;
          edges.add(key);
        }
        if (++segmentCount > 250000)
          throw new Error(
            'Contour count exceeds 250,000 segments. Reduce the number of levels or subset the surface.'
          );
        length += distance;
        segments.push(ends);
      }
      for (let row = 0; row < grid.height - 1; row++) {
        for (let column = 0; column < grid.width - 1; column++) {
          const first = row * grid.width + column;
          const last = first + grid.width + 1;
          if (!Number.isFinite(band[first]) || !Number.isFinite(band[last])) continue;
          if (Number.isFinite(band[first + 1])) trace(first, first + 1, last);
          if (Number.isFinite(band[last - 1])) trace(first, last, last - 1);
        }
      }
      if (segments.length)
        features.push({
          type: 'Feature',
          geometry: {type: 'MultiLineString', coordinates: segments},
          properties: {
            name: 'Contour ' + Number(level.toPrecision(6)),
            Level: level,
            'Length (m)': length,
            Segments: segments.length
          }
        });
    }
    if (!features.length)
      throw new Error('No contour lines crossed valid cells. Check the level and surface extent.');
    return {
      name: 'Contours · ' + input.layer.name,
      features,
      source:
        input.layer.name +
        ' · ' +
        input.values['field'] +
        ' · linear interpolation on grid triangles',
      style: {field: 'Level', method: 'equal', palette: 'Viridis', outline: false, size: 1.5}
    };
  }
};
