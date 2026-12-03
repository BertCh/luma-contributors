// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUImageHeightSurface} from '../../../src/raster-analysis/image-height-surface/gpu-image-height-surface';
import {
  getGPUImageHeightSurfaceBandParameterValues,
  getGPUImageHeightSurfaceParameterValues,
  GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH
} from '../../../src/raster-analysis/image-height-surface/image-height-surface-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeNadirReference,
  computeObliqueReference,
  HEIGHT_SURFACE_TEST_ANCHORS,
  HEIGHT_SURFACE_TEST_CAMERA,
  HEIGHT_SURFACE_TEST_DEPTH,
  HEIGHT_SURFACE_TEST_GRID,
  HEIGHT_SURFACE_TEST_IMAGE,
  HEIGHT_SURFACE_TEST_IMAGE_VALIDITY,
  HEIGHT_SURFACE_TEST_INVERSE,
  HEIGHT_SURFACE_TEST_TERRAIN,
  HEIGHT_SURFACE_TEST_TERRAIN_VALIDITY,
  UPHILL_HEIGHT_SURFACE_ANCHORS,
  UPHILL_HEIGHT_SURFACE_PREDICTIONS,
  UPHILL_HEIGHT_SURFACE_SCENE
} from './image-height-surface-reference';

function createFixture(device: Device, cellCount: number) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const inputBuffer = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const outputBuffer = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  const band = (name: string, values: Float32Array, validity: Uint32Array) => ({
    id: name,
    format: 'float32' as const,
    storage: {
      kind: 'buffer' as const,
      values: importGraphBuffer(graph, name, inputBuffer(values), 'float32')
    },
    validity: importGraphBuffer(graph, `${name}-validity`, inputBuffer(validity), 'uint32')
  });
  const heights = outputBuffer(cellCount);
  const validity = outputBuffer(cellCount);
  const complete = outputBuffer(1);
  const approximation = outputBuffer(1);
  approximation.write(Uint32Array.of(7));
  const output = {
    heights: importGraphBuffer(graph, 'height-out', heights, 'float32'),
    validity: importGraphBuffer(graph, 'height-validity', validity, 'uint32'),
    status: {
      complete: importGraphBuffer(graph, 'height-complete', complete, 'uint32'),
      approximation: importGraphBuffer(graph, 'height-approximation', approximation, 'uint32')
    }
  };
  const certificate = inputBuffer(Uint32Array.of(1));
  return {
    graph,
    inputBuffer,
    band,
    output,
    certificate,
    inputComplete: importGraphBuffer(graph, 'input-complete', certificate, 'uint32'),
    async verify(expected: ReturnType<typeof computeObliqueReference>, absoluteTolerance: number) {
      expect(await readUint32(complete)).toEqual([expected.complete]);
      expect(await readUint32(approximation)).toEqual([expected.approximation]);
      expect(await readUint32(validity)).toEqual(expected.validity);
      const actual = await readFloat32(heights);
      expect(actual).toHaveLength(expected.heights.length);
      for (const [index, height] of expected.heights.entries()) {
        if (Number.isNaN(height)) {
          expect(actual[index], `cell ${index}`).toBeNaN();
        } else {
          expect(Number.isFinite(actual[index]), `cell ${index}`).toBe(true);
          expect(Math.abs(actual[index] - height), `cell ${index}`).toBeLessThanOrEqual(
            absoluteTolerance
          );
        }
      }
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('replays nadir calibration, raw nodata, and exact completeness on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...HEIGHT_SURFACE_TEST_GRID, width: 4};
  const fixture = createFixture(device, 8);
  const {graph, band, inputBuffer, output, inputComplete} = fixture;
  const raw = Float32Array.of(3, 1, -501, 4, NaN, Infinity, 0.1, 5);
  const validity = Uint32Array.of(1, 1, 1, 0, 1, 1, 1, 7);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const calibration = inputBuffer(
      getGPUImageHeightSurfaceBandParameterValues({scale: 2, noDataValue: 0.1})
    );
    const prediction = {
      ...band('regression-head', raw, validity),
      calibration: importGraphBuffer(graph, 'head-calibration', calibration, 'float32')
    };
    graph.add(new GPUImageHeightSurface({mode: 'nadir', grid, prediction, output, inputComplete}));
    compiled = graph.compile();
    submitGraph(device, compiled);
    const before = computeNadirReference(raw, validity, 2, 0, 0.1);
    expect(before.heights[0]).toBe(6);
    expect(before.heights[6]).toBeNaN();
    await fixture.verify(before, 0);

    calibration.write(getGPUImageHeightSurfaceBandParameterValues({scale: 4, noDataValue: 0.1}));
    submitGraph(device, compiled);
    const after = computeNadirReference(raw, validity, 4, 0, 0.1);
    expect(after.heights[0]).toBe(12);
    await fixture.verify(after, 0);

    calibration.write(
      getGPUImageHeightSurfaceBandParameterValues({scale: 4, offset: 2, noDataValue: 1})
    );
    submitGraph(device, compiled);
    await fixture.verify(computeNadirReference(raw, validity, 4, 2, 1), 1e-6);

    fixture.certificate.write(Uint32Array.of(2));
    submitGraph(device, compiled);
    await fixture.verify(computeNadirReference(raw, validity, 4, 2, 1, 2), 0);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it.each([
  'relative-inverse-z',
  'metric-z'
] as const)('georeferences oblique %s with a tilted pose, large rotated grid, maximum collisions and holes', async depthKind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = HEIGHT_SURFACE_TEST_GRID;
  const fixture = createFixture(device, 10);
  const {graph, inputBuffer, band, output, inputComplete} = fixture;
  let parameters: GPUParameterBuffer<'float32'> | undefined;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const values = getGPUImageHeightSurfaceParameterValues(HEIGHT_SURFACE_TEST_CAMERA, grid);
    parameters = new GPUParameterBuffer(device, {
      id: 'camera-parameters',
      format: 'float32',
      length: GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH,
      values
    });
    const relative = depthKind === 'relative-inverse-z';
    const predictions = relative ? HEIGHT_SURFACE_TEST_INVERSE : HEIGHT_SURFACE_TEST_DEPTH;
    const anchors = relative ? HEIGHT_SURFACE_TEST_ANCHORS : undefined;
    // A sentinel word before the first pair catches indexing in rows rather than words.
    const anchorBuffer = anchors ? inputBuffer(Uint32Array.of(0xffffffff, ...anchors)) : undefined;
    const anchorView =
      anchorBuffer && anchors
        ? graph.createDataView(importGraphBuffer(graph, 'anchors', anchorBuffer, 'uint32').buffer, {
            format: 'uint32x2',
            byteOffset: Uint32Array.BYTES_PER_ELEMENT,
            length: anchors.length / 2
          })
        : undefined;
    const oblique = {
      mode: 'oblique' as const,
      grid,
      imageGrid: HEIGHT_SURFACE_TEST_IMAGE,
      depth: band('monocular-depth', predictions, HEIGHT_SURFACE_TEST_IMAGE_VALIDITY),
      terrain: band(
        'bare-earth',
        HEIGHT_SURFACE_TEST_TERRAIN,
        HEIGHT_SURFACE_TEST_TERRAIN_VALIDITY
      ),
      parameters: parameters.importToGraph(graph),
      output,
      inputComplete
    };
    graph.add(
      new GPUImageHeightSurface(
        anchorView
          ? {...oblique, depthKind: 'relative-inverse-z', anchors: anchorView}
          : {...oblique, depthKind: 'metric-z'}
      )
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    // Differences come from float32 camera/fit arithmetic; the oracle uses world-space float64.
    const toleranceMetres = 2e-5;
    await fixture.verify(computeObliqueReference({predictions, anchors}), toleranceMetres);

    if (anchorBuffer) {
      // Both surviving correspondences describe the same pixel: the fit is rank-deficient.
      const repeated = Uint32Array.of(1, 6, 1, 6, 5, 5, 6, 7, 0xffffffff, 1);
      anchorBuffer.write(repeated, Uint32Array.BYTES_PER_ELEMENT);
      submitGraph(device, compiled);
      await fixture.verify(
        computeObliqueReference({predictions, anchors: repeated}),
        toleranceMetres
      );
      anchorBuffer.write(HEIGHT_SURFACE_TEST_ANCHORS, Uint32Array.BYTES_PER_ELEMENT);
    } else {
      parameters.write(Float32Array.of(3), 14);
      submitGraph(device, compiled);
      await fixture.verify(computeObliqueReference({predictions, near: 3}), toleranceMetres);
      // Reuse the compiled graph with a malformed near/far interval.
      parameters.write(Float32Array.of(15), 14);
      submitGraph(device, compiled);
      await fixture.verify(computeObliqueReference({predictions, complete: 0}), toleranceMetres);
      parameters.write(values);
      // Valid finite eye and clipping fields cannot certify a frame with no ray basis.
      const degenerate = values.slice();
      degenerate.set([0.5, 0.5, 20]);
      degenerate.fill(0, 3, 12);
      degenerate.set([1, 100], 14);
      parameters.write(degenerate);
      submitGraph(device, compiled);
      await fixture.verify(computeObliqueReference({predictions, complete: 0}), toleranceMetres);
      parameters.write(values);
    }
    submitGraph(device, compiled);
    await fixture.verify(computeObliqueReference({predictions, anchors}), toleranceMetres);

    fixture.certificate.write(Uint32Array.of(2));
    submitGraph(device, compiled);
    await fixture.verify(
      computeObliqueReference({predictions, anchors, complete: 2}),
      toleranceMetres
    );
  } finally {
    compiled?.destroy();
    parameters?.destroy();
    fixture.destroy();
  }
});

it('fits three uphill ground controls, including signed and offset-equivalent predictors', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = UPHILL_HEIGHT_SURFACE_SCENE;
  const {grid, imageGrid, camera, terrain, terrainValidity, imageValidity} = scene;
  const fixture = createFixture(device, terrain.length);
  const {graph, inputBuffer, band, output} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const predictions = UPHILL_HEIGHT_SURFACE_PREDICTIONS;
    const anchors = UPHILL_HEIGHT_SURFACE_ANCHORS;
    const predictionBuffer = inputBuffer(predictions);
    const depth = {
      id: 'relative-depth',
      format: 'float32' as const,
      storage: {
        kind: 'buffer' as const,
        values: importGraphBuffer(graph, 'relative-values', predictionBuffer, 'float32')
      },
      validity: importGraphBuffer(graph, 'relative-validity', inputBuffer(imageValidity), 'uint32')
    };
    graph.add(
      new GPUImageHeightSurface({
        mode: 'oblique',
        depthKind: 'relative-inverse-z',
        grid,
        imageGrid,
        depth,
        terrain: band('uphill-dem', terrain, terrainValidity),
        parameters: importGraphBuffer(
          graph,
          'uphill-camera',
          inputBuffer(getGPUImageHeightSurfaceParameterValues(camera, grid)),
          'float32'
        ),
        anchors: importGraphBuffer(graph, 'uphill-anchors', inputBuffer(anchors), 'uint32x2'),
        output
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    const expected = computeObliqueReference({scene, predictions, anchors});
    // With all three controls the observation in DEM cell 4 is 27/11 m, versus 2 m with two.
    expect(expected.heights[4]).toBeCloseTo(27 / 11, 12);
    await fixture.verify(expected, 2e-5);

    const shifted = predictions.map(value => value + 65537);
    predictionBuffer.write(shifted);
    submitGraph(device, compiled);
    await fixture.verify(expected, 2e-5);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
