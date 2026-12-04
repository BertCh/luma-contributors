// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUImageHeightSurface} from '../../../src/raster-analysis/image-height-surface/gpu-image-height-surface';
import {getGPUImageHeightSurfaceControlParameterValues} from '../../../src/raster-analysis/image-height-surface/image-height-control-parameters';
import {getGPUImageHeightSurfaceParameterValues} from '../../../src/raster-analysis/image-height-surface/image-height-surface-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeHeightControlReference,
  EXPECTED_HEIGHT_CONTROL_PAIRS,
  HEIGHT_CONTROL_INPUTS,
  HEIGHT_CONTROL_SCENE,
  HEIGHT_CONTROL_TILES
} from './image-height-control-reference';
import {addFrozenSuppliedHeightSurface} from './image-height-control-supplied-baseline-wgsl';

it.each([
  512, 4
])('discovers ground controls and recovers canopy heights with a %i-cell ray budget', async maximumSteps => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'image-height-control-test'});
  const {grid, imageGrid, camera, terrain, terrainValidity, imageValidity} = HEIGHT_CONTROL_SCENE;
  const {mask, confidence, predictions} = HEIGHT_CONTROL_INPUTS;
  const cellCount = terrain.length;
  const buffers: Buffer[] = [];
  const input = (data: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return buffer;
  };
  const destination = (words: number) => {
    const buffer = createOutputBuffer(device, words);
    buffers.push(buffer);
    return buffer;
  };
  const makeBand = (name: string, values: Float32Array, validity: Buffer) => ({
    id: name,
    format: 'float32' as const,
    storage: {
      kind: 'buffer' as const,
      values: importGraphBuffer(graph, name, input(values), 'float32')
    },
    validity: importGraphBuffer(graph, `${name}-validity`, validity, 'uint32')
  });
  const makeSurfaceOutput = (name: string) => {
    const heights = destination(cellCount);
    const validity = destination(cellCount);
    const complete = destination(1);
    const approximation = destination(1);
    return {
      heights,
      validity,
      complete,
      approximation,
      output: {
        heights: importGraphBuffer(graph, `${name}-heights`, heights, 'float32'),
        validity: importGraphBuffer(graph, `${name}-validity`, validity, 'uint32'),
        status: {
          complete: importGraphBuffer(graph, `${name}-complete`, complete, 'uint32'),
          approximation: importGraphBuffer(graph, `${name}-approximation`, approximation, 'uint32')
        }
      }
    };
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const discovered = makeSurfaceOutput('discovered');
    const supplied = makeSurfaceOutput('supplied');
    const frozen = makeSurfaceOutput('pre-discovery');
    const parameterValues = getGPUImageHeightSurfaceControlParameterValues();
    const controlParameters = input(parameterValues);
    const certificate = input(Uint32Array.of(1));
    const groundMask = input(mask);
    const terrainMask = input(terrainValidity);
    const unresolvedCount = destination(1);
    const anchors = destination(2 * cellCount + 2);
    const sentinel = 0xdecafbad;
    anchors.write(Uint32Array.of(sentinel), 0);
    anchors.write(Uint32Array.of(sentinel), (2 * cellCount + 1) * Uint32Array.BYTES_PER_ELEMENT);
    const anchorHandle = importGraphBuffer(
      graph,
      'discovered-anchor-words',
      anchors,
      'uint32'
    ).buffer;
    const anchorView = graph.createDataView(anchorHandle, {
      format: 'uint32x2',
      byteOffset: Uint32Array.BYTES_PER_ELEMENT,
      length: cellCount
    });
    const oblique = {
      mode: 'oblique' as const,
      depthKind: 'relative-inverse-z' as const,
      grid,
      imageGrid,
      terrain: makeBand('sloped-dem', terrain, terrainMask),
      depth: makeBand('relative-depth', predictions, input(imageValidity)),
      parameters: importGraphBuffer(
        graph,
        'camera',
        input(getGPUImageHeightSurfaceParameterValues(camera, grid)),
        'float32'
      ),
      inputComplete: importGraphBuffer(graph, 'input-complete', certificate, 'uint32')
    };
    graph.add(
      new GPUImageHeightSurface({
        ...oblique,
        id: 'discovered-surface',
        output: discovered.output,
        groundControls: {
          ...HEIGHT_CONTROL_TILES,
          maximumSteps,
          mask: importGraphBuffer(graph, 'ground-eligibility', groundMask, 'uint32'),
          confidence: importGraphBuffer(graph, 'ground-confidence', input(confidence), 'float32'),
          parameters: importGraphBuffer(graph, 'control-parameters', controlParameters, 'float32'),
          output: {
            anchors: anchorView,
            status: {
              unresolvedCount: importGraphBuffer(
                graph,
                'unresolved-rays',
                unresolvedCount,
                'uint32'
              )
            }
          }
        }
      })
    );
    const suppliedAnchors = importGraphBuffer(
      graph,
      'supplied-anchors',
      input(EXPECTED_HEIGHT_CONTROL_PAIRS),
      'uint32x2'
    );
    graph.add(
      new GPUImageHeightSurface({
        ...oblique,
        id: 'supplied-surface',
        output: supplied.output,
        anchors: suppliedAnchors
      })
    );
    addFrozenSuppliedHeightSurface(graph, {
      imageWidth: imageGrid.width,
      gridWidth: grid.width,
      gridHeight: grid.height,
      parameters: oblique.parameters,
      anchors: suppliedAnchors,
      inputComplete: oblique.inputComplete,
      depth: oblique.depth.storage.values,
      depthValidity: oblique.depth.validity,
      terrain: oblique.terrain.storage.values,
      terrainValidity: oblique.terrain.validity,
      output: frozen.output
    });
    compiled = graph.compile();
    const verifySuppliedCompatibility = async () => {
      for (const field of ['heights', 'validity', 'complete', 'approximation'] as const) {
        expect(await readUint32(supplied[field]), field).toEqual(await readUint32(frozen[field]));
      }
    };
    const verify = async (expected: ReturnType<typeof computeHeightControlReference>) => {
      const [actualAnchors, actualUnresolved, complete, approximation, validity, heights] =
        await Promise.all([
          readUint32(anchors),
          readUint32(unresolvedCount),
          readUint32(discovered.complete),
          readUint32(discovered.approximation),
          readUint32(discovered.validity),
          readFloat32(discovered.heights)
        ]);
      expect(actualAnchors).toEqual([sentinel, ...expected.anchors, sentinel]);
      expect(actualUnresolved).toEqual([expected.unresolvedCount]);
      expect(complete).toEqual([expected.complete]);
      expect(approximation).toEqual([expected.approximation]);
      expect(validity).toEqual(expected.validity);
      for (const [cell, height] of expected.heights.entries()) {
        if (Number.isNaN(height)) {
          expect(heights[cell], `cell ${cell}`).toBeNaN();
        } else {
          expect(Number.isFinite(heights[cell]), `cell ${cell}`).toBe(true);
          // The oracle projects and fits in float64; allow 30 micrometres of float32 error.
          expect(Math.abs(heights[cell] - height), `cell ${cell}`).toBeLessThanOrEqual(3e-5);
        }
      }
    };

    submitGraph(device, compiled);
    const normal = computeHeightControlReference({maximumSteps});
    await verify(normal);
    await verifySuppliedCompatibility();
    const suppliedWords = await readUint32(supplied.heights);
    expect(await readFloat32(supplied.heights, 15).then(values => values[14])).toBeCloseTo(3.8, 4);
    expect(await readUint32(supplied.complete)).toEqual([1]);

    controlParameters.write(
      getGPUImageHeightSurfaceControlParameterValues({minimumConfidence: 0.3})
    );
    submitGraph(device, compiled);
    const lowered = computeHeightControlReference({maximumSteps, minimumConfidence: 0.3});
    expect(Array.from(lowered.anchors.slice(28, 30))).toEqual([8, 14]);
    await verify(lowered);
    expect(await readUint32(supplied.heights)).toEqual(suppliedWords);

    controlParameters.write(getGPUImageHeightSurfaceControlParameterValues({minimumConfidence: 1}));
    submitGraph(device, compiled);
    const empty = computeHeightControlReference({maximumSteps, minimumConfidence: 1});
    await verify(empty);

    controlParameters.write(parameterValues);
    groundMask.write(new Uint32Array(mask.length));
    submitGraph(device, compiled);
    await verify(empty);
    groundMask.write(mask);

    const hole = terrainValidity.slice();
    hole[1] = 0; // Visibility through the ridge cell is unknown, so only its crossing is unresolved.
    terrainMask.write(hole);
    submitGraph(device, compiled);
    const incompleteTerrain = computeHeightControlReference({maximumSteps, terrainValidity: hole});
    expect(incompleteTerrain.unresolvedCount).toBe(normal.unresolvedCount + 1);
    await verify(incompleteTerrain);
    terrainMask.write(terrainValidity);

    for (const [minimumConfidence, relativeDepthTolerance] of [
      [0.5, NaN],
      [NaN, 0.02],
      [0.5, 0.6]
    ]) {
      controlParameters.write(Float32Array.of(minimumConfidence, relativeDepthTolerance));
      submitGraph(device, compiled);
      await verify(
        computeHeightControlReference({maximumSteps, minimumConfidence, relativeDepthTolerance})
      );
    }

    controlParameters.write(parameterValues);
    certificate.write(Uint32Array.of(0));
    submitGraph(device, compiled);
    await verify(computeHeightControlReference({maximumSteps, inputComplete: 0}));
    await verifySuppliedCompatibility();

    certificate.write(Uint32Array.of(1));
    submitGraph(device, compiled);
    await verify(normal);
    await verifySuppliedCompatibility();
    expect(await readUint32(supplied.heights)).toEqual(suppliedWords);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
