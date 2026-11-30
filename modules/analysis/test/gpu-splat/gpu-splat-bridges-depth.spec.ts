// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getSplatNadirCamera,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatDepthVariance,
  GPUSplatSimplify,
  GPUSplatVoxelMerge
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addBridgeFrame,
  addBridgeFrameWithPairCapacity,
  bridgeFloat,
  bridgeUint,
  expectBridgeNear,
  makeBridgeScene
} from './gpu-splat-bridges-fixture';

it.each([
  3, 1
])('fans out three sheets to coverage, depth, and dispersion with pair capacity %i', async pairCapacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {graph} = fixture;
    const camera = getSplatNadirCamera(
      {width: 1, height: 1, westEdge: 0, northEdge: 1, cellSize: 1},
      {topElevation: 12, bottomElevation: 0}
    );
    const {scene, mask} = makeBridgeScene(fixture, {
      // Upload rear, front, middle. Only a correctly depth-sorted frame has the expected weights.
      positions: [0.5, 0.5, 2, 0.5, 0.5, 9, 0.5, 0.5, 6],
      scales: [4, 4, 0.01, 4, 4, 0.01, 4, 4, 0.01],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.5, 0.3, 0.75]
    });
    const {frame, overflow: frameOverflow} = addBridgeFrameWithPairCapacity(
      fixture,
      scene,
      camera,
      1,
      1,
      pairCapacity
    );
    const opacity = bridgeFloat(fixture, 1);
    const coverageValidity = bridgeUint(fixture);
    const coverageOverflow = bridgeUint(fixture);
    graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        output: {
          opacity: opacity.view,
          validity: coverageValidity.view,
          status: {candidateOverflow: coverageOverflow.view}
        }
      })
    );
    const mean = bridgeFloat(fixture, 1);
    const median = bridgeFloat(fixture, 1);
    const meanValidity = bridgeUint(fixture);
    const medianValidity = bridgeUint(fixture);
    const depthOverflow = bridgeUint(fixture);
    graph.add(
      new GPUSplatDepth({
        frame: frame.port,
        output: {
          expected: {depth: mean.view, validity: meanValidity.view},
          median: {depth: median.view, validity: medianValidity.view},
          status: {candidateOverflow: depthOverflow.view}
        }
      })
    );
    const deviation = bridgeFloat(fixture, 1);
    const varianceValidity = bridgeUint(fixture);
    const ambiguousCount = bridgeUint(fixture);
    const varianceOverflow = bridgeUint(fixture);
    const dispersion = new GPUSplatDepthVariance({
      frame: frame.port,
      output: {
        standardDeviation: deviation.view,
        validity: varianceValidity.view,
        status: {ambiguousCount: ambiguousCount.view, candidateOverflow: varianceOverflow.view}
      }
    });
    expect(
      dispersion.port.variance,
      'a deviation-only result marks its variance as unavailable'
    ).toBeNull();
    graph.add(dispersion);
    const diagnostics = [frameOverflow, coverageOverflow, depthOverflow, varianceOverflow];
    const validity = [coverageValidity, meanValidity, medianValidity, varianceValidity];
    const results = [opacity, mean, median, deviation];
    await fixture.run();
    // Increasing depths 3, 6 and 10 give w = (0.3000, 0.70·0.75 = 0.5250,
    // 0.70·0.25·0.50 = 0.08750). Opacity = Σw = 0.9125; E[d] = 4.925/0.9125 = 5.3973.
    // The cumulative opacity first exceeds 0.5 at 6.000, after reaching 0.8250.
    // SD = sqrt((0.3000·3² + 0.5250·6² + 0.08750·10²)/0.9125 - E[d]²) = 2.0322.
    // Using raw alpha weights, composing in upload order, or using sample variance fails.
    const expected = [0.9125, 4.925 / 0.9125, 6, Math.sqrt(30.35 / 0.9125 - (4.925 / 0.9125) ** 2)];
    if (pairCapacity === 3) {
      for (const [index, result] of results.entries()) {
        const names = ['opacity', 'expected depth', 'median depth', 'population deviation'];
        const tolerances = [2e-6, 2e-5, 0, 2e-5];
        expectBridgeNear(
          (await readFloats(result.buffer))[0],
          expected[index],
          tolerances[index],
          names[index]
        );
      }
      for (const port of validity)
        expect(await readIntegers(port.buffer), 'valid centre pixel').toEqual([1]);
    }
    const expectedOverflow = Number(pairCapacity < 3);
    for (const [index, port] of diagnostics.entries()) {
      const names = [
        'frame pair loss',
        'coverage candidate loss',
        'depth candidate loss',
        'dispersion candidate loss'
      ];
      expect(await readIntegers(port.buffer), names[index]).toEqual([expectedOverflow]);
    }

    expect(await readIntegers(ambiguousCount.buffer), 'ambiguity within the retained walk').toEqual(
      [Number(pairCapacity === 3)]
    );

    mask.buffer.write(Uint32Array.of(0, 0, 0));
    await fixture.run();
    for (const port of results)
      expect(await readFloats(port.buffer), 'empty replay clears products').toEqual([0]);
    for (const port of [...validity, ...diagnostics, ambiguousCount]) {
      expect(await readIntegers(port.buffer), 'empty replay clears status').toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  'voxel merge',
  'simplify'
] as const)('uses the %s scene mask through coverage replay', async compactor => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const outputCapacity = 2;
    const grid = {width: 2, height: 1, cellSize: 1, westEdge: 0, northEdge: 1};
    const camera = getSplatNadirCamera(grid, {topElevation: 2, bottomElevation: 0});
    const {scene, mask} = makeBridgeScene(fixture, {
      positions: [0.5, 0.5, 1, 1.5, 0.5, 1],
      scales: Array(6).fill(0.125),
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.5, 0.75]
    });
    const count = bridgeUint(fixture);
    const requiredCount = bridgeUint(fixture);
    const compactMask = bridgeUint(fixture, outputCapacity);
    const compactOverflow = bridgeUint(fixture);
    const compactLoss = bridgeUint(fixture);
    const complete = bridgeUint(fixture);
    const positions = fixture.view('float32x3', new Float32Array(3 * outputCapacity));
    const output = {
      positions: positions.view,
      scales: fixture.view('float32x3', new Float32Array(3 * outputCapacity)).view,
      rotations: fixture.graph.createDataView(
        bridgeFloat(fixture, 4 * outputCapacity).view.buffer,
        {
          format: 'float32x4',
          length: outputCapacity
        }
      ),
      opacities: bridgeFloat(fixture, outputCapacity).view,
      sourceCounts: bridgeUint(fixture, outputCapacity).view,
      mask: compactMask.view,
      rowStatus: bridgeUint(fixture, outputCapacity).view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: compactOverflow.view,
        candidateOverflow: compactLoss.view,
        invalidCount: bridgeUint(fixture).view,
        approximation: bridgeUint(fixture).view,
        complete: complete.view
      }
    };
    fixture.graph.add(
      compactor === 'voxel merge'
        ? new GPUSplatVoxelMerge({
            scene,
            outputCapacity,
            output,
            grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 1, 2]}
          })
        : new GPUSplatSimplify({
            scene,
            outputCapacity,
            output,
            groupIds: fixture.view('uint32', Uint32Array.of(0, 1)).view
          })
    );
    const {frame, overflow: frameOverflow} = addBridgeFrame(fixture, output, camera, 2, 1);
    const opacity = bridgeFloat(fixture, 2);
    const validity = bridgeUint(fixture, 2);
    const coverageLoss = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        output: {
          opacity: opacity.view,
          validity: validity.view,
          status: {candidateOverflow: coverageLoss.view}
        }
      })
    );

    for (const activeRows of [
      [1, 1],
      [1, 0],
      [0, 0]
    ]) {
      mask.buffer.write(Uint32Array.from(activeRows));
      await fixture.run();
      const liveCount = activeRows[0] + activeRows[1];
      expect((await readFloats(positions.buffer)).slice(3 * liveCount)).toEqual(
        Array(3 * (outputCapacity - liveCount)).fill(NaN)
      );
      expect(await readIntegers(count.buffer), 'compact live count').toEqual([liveCount]);
      expect(await readIntegers(requiredCount.buffer), 'occupied groups').toEqual([liveCount]);
      expect(
        await readIntegers(compactMask.buffer),
        'compactor rewrites its full destination mask'
      ).toEqual(activeRows);
      expect(await readIntegers(validity.buffer), 'frame skips the stale compact tail').toEqual(
        activeRows
      );
      expect(await readIntegers(complete.buffer), 'compactor complete').toEqual([1]);
      for (const loss of [compactOverflow, compactLoss, frameOverflow, coverageLoss]) {
        expect(await readIntegers(loss.buffer), 'no loss at this stage').toEqual([0]);
      }
      // A singleton preserves its opacity. The other cell centre is outside its support.
      const actualOpacity = await readFloats(opacity.buffer);
      for (const [pixel, expectedOpacity] of [
        0.5 * activeRows[0],
        0.75 * activeRows[1]
      ].entries()) {
        expectBridgeNear(
          actualOpacity[pixel],
          expectedOpacity,
          2e-6,
          `pixel ${pixel} with mask ${activeRows}`
        );
      }
    }
  } finally {
    fixture.destroy();
  }
});
