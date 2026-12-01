// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPUSplatCoverage
} from '@luma-contributors/analysis/splat-analysis';
import {
  getSplatCompositeNodes,
  prepareSplatComposite
} from '../../src/splat-analysis/operations/splat-composite-nodes';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {expectCoverageValue, uploadCoverageFrame} from './gpu-splat-coverage-test-utils';
import {SPLAT_TEST_PERSPECTIVE_CAMERA} from './reference/splat-test-scenes';

it('evaluates exact positions, publishes results outside the image, and preserves global overflow when queries move', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = uploadCoverageFrame(
      fixture,
      {
        width: 4,
        height: 1,
        tileSize: 2,
        records: new Float32Array([0.5, 0.5, 2, 4, 0, 4, 0.75, 1, 0.5, 0.5, 5, 4, 0, 4, 0.9, 1]),
        tileOffsets: new Uint32Array([0, 2, 2]),
        sceneRows: new Uint32Array([0, 1]),
        count: 2,
        requiredCount: 2,
        overflow: 0
      },
      SPLAT_TEST_PERSPECTIVE_CAMERA
    );
    const opacity = fixture.view('float32', new Float32Array(4));
    const imageStatus = fixture.view('uint32', new Uint32Array(1));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: source.port,
        maximumTileSplats: 1,
        output: {opacity: opacity.view, status: {candidateOverflow: imageStatus.view}}
      })
    );

    const queryWords = fixture.view(
      'float32',
      new Float32Array([0.5, 0.5, 0.75, 0.5, 4, 0.5, Number.NaN, 0.5]),
      8
    );
    const queryPositions = fixture.graph.createDataView(queryWords.view.buffer, {
      format: 'float32x2',
      length: 4,
      byteOffset: 8
    });
    const queryOutput = fixture.view('float32x3', new Float32Array(12).fill(Number.NaN));
    const queryStatus = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const plan = prepareSplatComposite({
      id: 'query',
      frame: source.port,
      dispatch: {kind: 'positions', positions: queryPositions},
      maximumTileSplats: 1,
      outputs: {samples: queryOutput.view},
      candidateOverflow: queryStatus.view,
      initialize: 'var sampledDepth = 0.0;',
      visit: 'sampledDepth = depth;',
      finish: 'writeSamples(index, vec3f(opacity, sampledDepth, select(0.0, 1.0, outside)));'
    });
    for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
    await fixture.run();
    const values = await readFloats(queryOutput.buffer);
    expectCoverageValue(
      values[0],
      (await readFloats(opacity.buffer))[0],
      'query at centre matches image'
    );
    expectCoverageValue(values[0], 0.75, 'centre alpha equals the first record amplitude');
    // Rounding to the containing pixel centre would return 0.75 here.
    expectCoverageValue(values[3], 0.75 * Math.exp(-0.125), 'subpixel opacity');
    expect(values.slice(1, 3), 'first query depth and outside flag').toEqual([2, 0]);
    expect(values.slice(4), 'second query metadata, right edge and nonfinite position').toEqual([
      2, 0, 0, 0, 1, 0, 0, 1
    ]);
    expect(await readIntegers(queryStatus.buffer)).toEqual([1]);
    expect(await readIntegers(imageStatus.buffer)).toEqual([1]);

    queryWords.buffer.write(new Float32Array([2.5, 0.5, 3.5, 0.5, -1, 0.5, 0.5, 1]), 8);
    await fixture.run();
    expect(
      await readFloats(queryOutput.buffer),
      'empty tile and outside positions on replay'
    ).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1]);
    // Moving the queries leaves the first tile over cap.
    expect(await readIntegers(queryStatus.buffer)).toEqual([1]);
    expect(await readIntegers(imageStatus.buffer)).toEqual([1]);

    source.tileOffsets.buffer.write(new Uint32Array([0, 1, 1]), 8);
    source.count.buffer.write(new Uint32Array([1]));
    source.requiredCount.buffer.write(new Uint32Array([1]));
    await fixture.run();
    expect(await readIntegers(queryStatus.buffer)).toEqual([0]);
    expect(await readIntegers(imageStatus.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('publishes ordered and unordered weights and includes only the requested stop row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = uploadCoverageFrame(
      fixture,
      {
        width: 1,
        height: 1,
        tileSize: 1,
        records: new Float32Array([0.5, 0.5, 1, 1, 0, 1, 0.25, 3, 0.5, 0.5, 2, 1, 0, 1, 0.5, 3]),
        tileOffsets: new Uint32Array([0, 2]),
        sceneRows: new Uint32Array([0, 1]),
        count: 2,
        requiredCount: 2,
        overflow: 0
      },
      SPLAT_TEST_PERSPECTIVE_CAMERA
    );
    const cases = [
      {id: 'break-before', walk: 'ordered', stop: 'break;', expected: [0.75, 0.375, 1, 0.25]},
      {id: 'stop-after', walk: 'ordered', stop: 'stop = true;', expected: [0.75, 0.375, 2, 0.625]},
      {id: 'unordered', walk: 'unordered', stop: '', expected: [1, 0.5, 2, 0.625]}
    ] as const;
    const samples = cases.map(({id, walk, stop}) => {
      const words = fixture.view('float32', new Float32Array(4).fill(Number.NaN));
      const values = fixture.graph.createDataView(words.view.buffer, {
        format: 'float32x4',
        length: 1
      });
      const overflow = fixture.view('uint32', new Uint32Array(1));
      const plan = prepareSplatComposite({
        id,
        frame: source.port,
        walk,
        outputs: {samples: values},
        candidateOverflow: overflow.view,
        initialize: 'var incomingAndWeight = vec2f(0.0);',
        visit: `if (row == 1u) { incomingAndWeight = vec2f(transmittance, weight); ${stop} }`,
        finish: 'writeSamples(index, vec4f(incomingAndWeight, f32(contributionCount), opacity));'
      });
      for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
      return words.buffer;
    });
    await fixture.run();
    for (const [caseIndex, {id, expected}] of cases.entries()) {
      expect(
        await readFloats(samples[caseIndex]),
        `${id}: incoming T, weight, count and opacity`
      ).toEqual(expected);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'an omitted sheet at the target after no visit',
    amplitudes: [0, 0.5],
    targetDepth: 5,
    cap: 1,
    expected: [1, 0, 5, 1]
  },
  {
    name: 'an omitted sheet in front of the target after no visit',
    amplitudes: [0, 0.5],
    targetDepth: 6,
    cap: 1,
    expected: [1, 0, 5, 0]
  },
  {
    name: 'a hook break before reaching the cap',
    amplitudes: [0.5, 0.5, 0.5],
    targetDepth: 2,
    cap: 2,
    expected: [1, 0, 5, 1]
  }
])('publishes first omitted depth for $name', async ({amplitudes, targetDepth, cap, expected}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const depths = [2, 5, 8];
    const count = amplitudes.length;
    const source = uploadCoverageFrame(
      fixture,
      {
        width: 1,
        height: 1,
        tileSize: 1,
        records: new Float32Array(
          amplitudes.flatMap((amplitude, row) => [0.5, 0.5, depths[row], 1, 0, 1, amplitude, 3])
        ),
        tileOffsets: new Uint32Array([0, count]),
        sceneRows: Uint32Array.from({length: count}, (_, row) => row),
        count,
        requiredCount: count,
        overflow: 0
      },
      SPLAT_TEST_PERSPECTIVE_CAMERA
    );
    const query = fixture.view('float32', new Float32Array([0.5, 0.5]));
    const positions = fixture.graph.createDataView(query.view.buffer, {
      format: 'float32x2',
      length: 1
    });
    const settings = fixture.view(
      'float32',
      new Float32Array([GPU_SPLAT_DEFAULT_MINIMUM_ALPHA, targetDepth])
    );
    const result = fixture.view('float32', new Float32Array(4).fill(Number.NaN));
    const samples = fixture.graph.createDataView(result.view.buffer, {
      format: 'float32x4',
      length: 1
    });
    const overflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const plan = prepareSplatComposite({
      id: 'omitted-depth-query',
      frame: source.port,
      dispatch: {kind: 'positions', positions},
      parameters: settings.view,
      maximumTileSplats: cap,
      includeFirstOmittedDepth: true,
      outputs: {samples},
      candidateOverflow: overflow.view,
      initialize: 'let targetDepth = readParameters(1u);',
      visit: 'if (depth >= targetDepth) { break; }',
      finish: /* wgsl */ `
var boundaryDepth = 0.0;
var complete = !truncated;
if (truncated) {
  boundaryDepth = firstOmittedDepth;
  complete = isSplatFinite(boundaryDepth) && boundaryDepth >= targetDepth;
}
let visible = !outside && complete && transmittance >= 0.5;
writeSamples(index, vec4f(transmittance, f32(contributionCount), boundaryDepth, select(0.0, 1.0, visible)));`
    });
    for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
    await fixture.run();
    expect(
      await readFloats(result.buffer),
      'transmittance, count, omitted depth, visibility'
    ).toEqual(expected);
    expect(await readIntegers(overflow.buffer), 'tile overflow remains global').toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('supports value, row and address bindings and uploads distinct literal alpha cutoffs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = uploadCoverageFrame(
      fixture,
      {
        width: 1,
        height: 1,
        tileSize: 1,
        records: new Float32Array([0.5, 0.5, 1, 1, 0, 1, 0.375, 3]),
        tileOffsets: new Uint32Array([0, 1]),
        sceneRows: new Uint32Array([0]),
        count: 1,
        requiredCount: 1,
        overflow: 0
      },
      SPLAT_TEST_PERSPECTIVE_CAMERA
    );
    const row = fixture.view('float32', new Float32Array([0.125]));
    const address = fixture.view('float32', new Float32Array([0.25]));
    const cases = [
      [0.25, 0.75],
      [0.5, 0.375]
    ] as const;
    const results = cases.map(([minimumAlpha], index) => {
      const value = fixture.view('float32', new Float32Array([Number.NaN]));
      const overflow = fixture.view('uint32', new Uint32Array(1));
      const plan = prepareSplatComposite({
        id: `accessor-${index}`,
        frame: source.port,
        minimumAlpha,
        inputs: {row: row.view, address: address.view},
        outputs: {value: value.view},
        candidateOverflow: overflow.view,
        finish: 'writeValue(index, opacity + readRow(index) + readAddress(index));'
      });
      for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
      return value.buffer;
    });
    await fixture.run();
    for (const [index, [minimumAlpha, expected]] of cases.entries()) {
      expect(await readFloats(results[index]), `literal minimumAlpha ${minimumAlpha}`).toEqual([
        expected
      ]);
    }
  } finally {
    fixture.destroy();
  }
});
