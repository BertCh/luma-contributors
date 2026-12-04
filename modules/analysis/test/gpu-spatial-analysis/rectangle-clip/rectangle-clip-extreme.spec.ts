// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {getCoreDefaultBuffer} from '../../../src/analysis-core/contracts/network-topology';
import {GPURectangleClip} from '../../../src/gpu-spatial-analysis/rectangle-clip/gpu-rectangle-clip';
import {GPU_LINE_NO_SOURCE} from '../../../src/gpu-spatial-analysis/line-segmentize/line-segmentize-types';
import {requireTestDevice} from '../../utils/require-test-device';
import {RecipeTestFixture} from '../recipes/recipe-harness';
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

const LINE_CAPACITY = 6;
const VERTEX_CAPACITY = 24;
const OUTPUT_SENTINEL = 93;

function createPrefilledWords(fixture: RecipeTestFixture, name: string, length: number) {
  const output = fixture.output(name, 'uint32', length);
  output.buffer.write(new Uint32Array(length).fill(OUTPUT_SENTINEL));
  return output;
}

function createStatus(fixture: RecipeTestFixture) {
  const count = createPrefilledWords(fixture, 'count', 1);
  const requiredCount = createPrefilledWords(fixture, 'required-count', 1);
  const vertexCount = createPrefilledWords(fixture, 'vertex-count', 1);
  const requiredVertexCount = createPrefilledWords(fixture, 'required-vertex-count', 1);
  const overflow = createPrefilledWords(fixture, 'overflow', 1);
  return {
    views: {
      count: count.view,
      requiredCount: requiredCount.view,
      vertexCount: vertexCount.view,
      requiredVertexCount: requiredVertexCount.view,
      overflow: overflow.view
    },
    async read() {
      const words = await Promise.all(
        [count, requiredCount, vertexCount, requiredVertexCount, overflow].map(output =>
          fixture.readUint32(output, 1)
        )
      );
      return words.flat();
    }
  };
}

it.each(EXTREME_LINE_FIXTURES)('publishes rational line crossings for $name', async clip => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'rectangle-clip-extreme-line');
  try {
    const reversed = reverseClipCoordinates(clip.positions);
    const expected = [
      clipLineRational(clip.positions, clip.bounds),
      clipLineRational(reversed, clip.bounds)
    ];
    const packed = Float32Array.from([...clip.positions, ...reversed]);
    const inputVertexCount = clip.positions.length / 2;
    const positions = fixture.output('output-positions', 'float32x2', VERTEX_CAPACITY);
    const offsets = createPrefilledWords(fixture, 'output-offsets', LINE_CAPACITY + 1);
    const sources = createPrefilledWords(fixture, 'source-lines', LINE_CAPACITY);
    const status = createStatus(fixture);
    fixture.graph.add(
      new GPURectangleClip({
        geometryType: 'lines',
        positions: fixture.input('positions', packed, 'float32x2', packed.length / 2),
        lineOffsets: fixture.input(
          'line-offsets',
          Uint32Array.of(0, inputVertexCount, 2 * inputVertexCount),
          'uint32',
          3
        ),
        parameters: fixture.parameters('bounds', 'float32', Float32Array.from(clip.bounds)),
        output: {
          positions: positions.view,
          lineOffsets: offsets.view,
          sourceLineIndices: sources.view,
          status: status.views
        }
      })
    );
    fixture.run();

    const expectedOffsets = [0];
    const expectedSources: number[] = [];
    let vertexCount = 0;
    expected.forEach((pieces, sourceLine) => {
      for (const piece of pieces) {
        vertexCount += piece.length / 2;
        expectedOffsets.push(vertexCount);
        expectedSources.push(sourceLine);
      }
    });
    const lineCount = expectedSources.length;
    expect(await status.read()).toEqual([lineCount, lineCount, vertexCount, vertexCount, 0]);
    expect(await fixture.readUint32(offsets, LINE_CAPACITY + 1)).toEqual([
      ...expectedOffsets,
      ...Array<number>(LINE_CAPACITY - lineCount).fill(vertexCount)
    ]);
    expect(await fixture.readUint32(sources, LINE_CAPACITY)).toEqual([
      ...expectedSources,
      ...Array<number>(LINE_CAPACITY - lineCount).fill(GPU_LINE_NO_SOURCE)
    ]);
    if (vertexCount > 0) {
      expect(await fixture.readUint32(positions, vertexCount * 2)).toEqual(expected.flat(2));
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  ...EXTREME_POLYGON_FIXTURES,
  {
    name: 'ordinary in-bounds triangle',
    positions: [-0.4, -0.125, 0.9, 0.25, 0.6, -0.5],
    bounds: [-1, -1, 1, 1]
  }
])('publishes rational crossings in both windings for $name', async clip => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'rectangle-clip-extreme-polygon');
  try {
    const reversed = reverseClipCoordinates(clip.positions);
    const forwardWords = clipRingRational(clip.positions, clip.bounds);
    const reverseWords = clipRingRational(reversed, clip.bounds);
    const vertexCount = (forwardWords.length + reverseWords.length) / 2;
    const positions = fixture.output('output-positions', 'float32x2', VERTEX_CAPACITY);
    const offsets = createPrefilledWords(fixture, 'output-offsets', 3);
    const status = createStatus(fixture);
    const input = fixture.input(
      'positions',
      Float32Array.from([...clip.positions, ...reversed]),
      'float32x2',
      6
    );
    fixture.graph.add(
      new GPURectangleClip({
        geometryType: 'polygons',
        positions: input,
        ringOffsets: fixture.input('rings', Uint32Array.of(0, 3, 6), 'uint32', 3),
        polygonOffsets: fixture.input('polygons', Uint32Array.of(0, 1, 2), 'uint32', 3),
        featureOffsets: fixture.input('features', Uint32Array.of(0, 1, 2), 'uint32', 3),
        parameters: fixture.parameters('bounds', 'float32', Float32Array.from(clip.bounds)),
        output: {positions: positions.view, lineOffsets: offsets.view, status: status.views}
      })
    );
    fixture.run();

    expect(await status.read()).toEqual([2, 2, vertexCount, vertexCount, 0]);
    expect(await fixture.readUint32(offsets, 3)).toEqual([0, forwardWords.length / 2, vertexCount]);
    if (vertexCount > 0) {
      expect(await fixture.readUint32(positions, vertexCount * 2)).toEqual([
        ...forwardWords,
        ...reverseWords
      ]);
    }
    if (!clip.positions.every(Number.isFinite)) {
      // Repair just the first ring. The second ring must still retain an empty slot.
      const repaired = [-1, -1, 0, 1, 1, -1];
      getCoreDefaultBuffer(input.buffer.defaultBuffer!).write(Float32Array.from(repaired));
      fixture.run();
      expect(await status.read()).toEqual([2, 2, 3, 3, 0]);
      expect(await fixture.readUint32(offsets, 3)).toEqual([0, 3, 3]);
      expect(await fixture.readUint32(positions, 6)).toEqual(getFloat32Words(repaired));
    }
  } finally {
    fixture.destroy();
  }
});

it('copies ordinary in-bounds vertices bit for bit and preserves the line layout', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'rectangle-clip-ordinary-bits');
  try {
    const coordinates = [0.1, -0, 0.5, 1 + 2 ** -23, 1.3, -0.3];
    const positions = fixture.output('output-positions', 'float32x2', 4);
    const offsets = createPrefilledWords(fixture, 'output-offsets', 3);
    const status = createStatus(fixture);
    fixture.graph.add(
      new GPURectangleClip({
        geometryType: 'lines',
        positions: fixture.input('positions', Float32Array.from(coordinates), 'float32x2', 3),
        lineOffsets: fixture.input('line-offsets', Uint32Array.of(0, 3), 'uint32', 2),
        parameters: fixture.parameters('bounds', 'float32', Float32Array.of(0, -1, 2, 2)),
        output: {positions: positions.view, lineOffsets: offsets.view, status: status.views}
      })
    );
    fixture.run();

    expect(await status.read()).toEqual([1, 1, 3, 3, 0]);
    expect(await fixture.readUint32(offsets, 3)).toEqual([0, 3, 3]);
    expect(await fixture.readUint32(positions, 6)).toEqual(getFloat32Words(coordinates));
  } finally {
    fixture.destroy();
  }
});
