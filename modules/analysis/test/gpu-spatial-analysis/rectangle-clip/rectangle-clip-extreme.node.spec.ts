// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPURectangleClip} from '../../../src/gpu-spatial-analysis/rectangle-clip/gpu-rectangle-clip';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  EXTREME_LINE_FIXTURES,
  EXTREME_POLYGON_FIXTURES,
  reverseClipCoordinates
} from './rectangle-clip-extreme-fixtures';
import {
  clipLineRational,
  clipRingRational,
  getFloat32Words
} from './rectangle-clip-rational-reference';

it.each(EXTREME_LINE_FIXTURES)('agrees with the hand-derived line result for $name', fixture => {
  expect(clipLineRational(fixture.positions, fixture.bounds)).toEqual(
    fixture.pieces.map(getFloat32Words)
  );
  expect(clipLineRational(reverseClipCoordinates(fixture.positions), fixture.bounds)).toEqual(
    [...fixture.pieces].reverse().map(piece => getFloat32Words(reverseClipCoordinates(piece)))
  );
});

it.each(EXTREME_POLYGON_FIXTURES)('agrees with the hand-derived ring result for $name', fixture => {
  expect(clipRingRational(fixture.positions, fixture.bounds)).toEqual(
    getFloat32Words(fixture.forward)
  );
  expect(clipRingRational(reverseClipCoordinates(fixture.positions), fixture.bounds)).toEqual(
    getFloat32Words(fixture.reverse)
  );
});

it('retains the named parameter and output limits at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      geometryType: 'lines' as const,
      positions: createTransientView(graph, 'input-positions', 'float32x2', 2),
      lineOffsets: createTransientView(graph, 'input-offsets', 'uint32', 2),
      parameters: createTransientView(graph, 'bounds', 'float32', 4),
      output: {
        positions: createTransientView(graph, 'output-positions', 'float32x2', 2),
        lineOffsets: createTransientView(graph, 'output-offsets', 'uint32', 2),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1)
        }
      }
    };
    expect(() => new GPURectangleClip(props)).not.toThrow();
    const shortBounds = createTransientView(graph, 'short-bounds', 'float32', 3);
    expect(() => new GPURectangleClip({...props, parameters: shortBounds})).toThrow(
      /^rectangle-clip parameters must hold 4 float32 values/
    );
    expect(
      () =>
        new GPURectangleClip({
          ...props,
          output: {...props.output, status: {...props.output.status, count: undefined as never}}
        })
    ).toThrow(/^rectangle-clip output\.status\.count is required/);
  } finally {
    device.destroy();
  }
});
