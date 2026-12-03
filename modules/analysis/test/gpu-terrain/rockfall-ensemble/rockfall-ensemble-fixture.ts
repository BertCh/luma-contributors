// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import type {GPUTerrainRockfallEnsembleProps} from '../../../src/gpu-terrain/rockfall-ensemble/index';
import {createOutputBuffer, readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';

// A flipped, sheared affine with a large world translation. The solver sees local meters.
export const ROCKFALL_TEST_GRID: GPURasterMetadata = {
  width: 7,
  height: 4,
  affine: [0.5, 2, 6_250_000, 1, 0, 4_125_000],
  pixelInterpretation: 'area'
};

export function makeRockfallFixture(device: Device, grid = ROCKFALL_TEST_GRID) {
  const graph = new GPUCommandGraph(device, {id: 'rockfall-test'});
  const buffers: Buffer[] = [];
  const cellCount = grid.width * grid.height;
  const makePort = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    const view = importGraphBuffer(graph, name, buffer, format, length);
    return {
      view,
      write: (words: readonly number[]) =>
        buffer.write(format === 'float32' ? Float32Array.from(words) : Uint32Array.from(words)),
      read: () => (format === 'float32' ? readFloat32(buffer, length) : readUint32(buffer, length))
    };
  };

  const elevation = makePort('elevation', 'float32', cellCount);
  const mask = makePort('mask', 'uint32', cellCount);
  const reach = makePort('reach', 'float32', cellCount);
  const energy = makePort('energy', 'float32', cellCount);
  const passage = makePort('passage', 'uint32', cellCount);
  const stopping = makePort('stopping', 'uint32', cellCount);
  const validity = makePort('validity', 'uint32', cellCount);
  const complete = makePort('complete', 'uint32', 1);
  const converged = makePort('converged', 'uint32', 1);
  const iterationCount = makePort('iteration-count', 'uint32', 1);
  const iterationLimitReached = makePort('iteration-limit-reached', 'uint32', 1);
  const unresolvedCount = makePort('unresolved-count', 'uint32', 1);
  const invalidCount = makePort('invalid-count', 'uint32', 1);
  const approximation = makePort('approximation', 'uint32', 1);
  const status = {
    complete,
    converged,
    iterationCount,
    iterationLimitReached,
    unresolvedCount,
    invalidCount,
    approximation
  };
  const props: GPUTerrainRockfallEnsembleProps = {
    grid: {...grid},
    elevation: {
      id: 'dem',
      format: 'float32',
      storage: {kind: 'buffer', values: elevation.view},
      validity: mask.view
    },
    maximumIterations: 3,
    releaseZones: [
      {cells: [grid.width + 1], realizationCount: 1},
      {cells: [grid.width + 3], realizationCount: 1}
    ],
    settings: {
      radius: 0.125,
      mass: 2,
      releaseHeight: 1,
      timeStep: 0.25,
      gravity: 0,
      initialVelocity: [1.25, 2.5, 0],
      damping: 0,
      seed: 91257
    },
    output: {
      reachProbability: reach.view,
      maximumKineticEnergy: energy.view,
      passageCounts: passage.view,
      stoppingCounts: stopping.view,
      validity: validity.view,
      status: {
        complete: complete.view,
        converged: converged.view,
        iterationCount: iterationCount.view,
        iterationLimitReached: iterationLimitReached.view,
        unresolvedCount: unresolvedCount.view,
        invalidCount: invalidCount.view,
        approximation: approximation.view
      }
    }
  };
  return {
    graph,
    props,
    elevation,
    mask,
    async read() {
      const [
        reachProbability,
        maximumKineticEnergy,
        passageCounts,
        stoppingCounts,
        resultValidity,
        flags
      ] = await Promise.all([
        reach.read(),
        energy.read(),
        passage.read(),
        stopping.read(),
        validity.read(),
        Promise.all(Object.values(status).map(async view => (await view.read())[0]))
      ]);
      return {
        reachProbability,
        maximumKineticEnergy,
        passageCounts,
        stoppingCounts,
        validity: resultValidity,
        status: {
          complete: flags[0],
          converged: flags[1],
          iterationCount: flags[2],
          iterationLimitReached: flags[3],
          unresolvedCount: flags[4],
          invalidCount: flags[5],
          approximation: flags[6]
        }
      };
    },
    poison() {
      for (const port of [reach, energy, passage, stopping, validity]) {
        port.write(Array<number>(cellCount).fill(99));
      }
      for (const port of Object.values(status)) port.write([99]);
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}
