// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPUSegmentationTopologyCleanup,
  GPUSegmentationTopologyCleanupOperation
} from '../../../src/raster-analysis/segmentation-topology-cleanup/index';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  adjacencyScene,
  componentScene,
  holeScene,
  incompatibleHoleScene,
  reopenedHoleScene,
  twoDonorScene
} from './segmentation-topology-cleanup-fixtures';
import {
  computeTopologyCleanupOracle,
  MISSING,
  type CleanupOracleInput
} from './segmentation-topology-cleanup-oracle';

type CleanupFrame = CleanupOracleInput & {
  expected?: {classes: number[]; instanceIds: number[]; validity: number[]};
  status?: {
    iterationCount: number;
    converged: number;
    iterationLimitReached: number;
    complete: number;
  };
  expectedCells?: readonly (readonly [cell: number, classValue: number, instance: number])[];
};

async function checkFrames(
  device: Device,
  frames: readonly CleanupFrame[],
  {maximumIterations = 32, shareValidity = false} = {}
) {
  const [first] = frames;
  const {width, height, instanceCount, rules, noDataValue} = first;
  const cellCount = width * height;
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  function view<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    allocationLength = length
  ) {
    const buffer = createOutputBuffer(device, allocationLength);
    const result = importGraphBuffer(graph, name, buffer, format, length);
    buffers.set(result, buffer);
    return result;
  }
  const getBuffer = (source: GraphDataView) => buffers.get(source)!;
  const readPlane = async (source: GraphDataView) => {
    const start = source.byteOffset / Uint32Array.BYTES_PER_ELEMENT;
    const words = await readUint32(getBuffer(source), start + source.length);
    return words.slice(start);
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const probabilities = view('probabilities', 'float32', cellCount);
    const inputValidity = view('input-validity', 'uint32', cellCount);
    const classes = view('proposed-classes', 'uint32', cellCount);
    const instanceIds = view('proposed-instances', 'uint32', cellCount);
    const parameters = view('parameters', 'float32', 2);
    const outputClasses = view(
      'classes',
      'uint32',
      cellCount,
      shareValidity ? 2 * cellCount : cellCount
    );
    const outputValidity = shareValidity
      ? graph.createDataView(outputClasses.buffer, {
          format: 'uint32',
          length: cellCount,
          byteOffset: cellCount * Uint32Array.BYTES_PER_ELEMENT
        })
      : view('validity', 'uint32', cellCount);
    if (shareValidity) buffers.set(outputValidity, getBuffer(outputClasses));
    const output = {
      classes: outputClasses,
      instanceIds: view('instances', 'uint32', cellCount),
      validity: outputValidity,
      status: {
        iterationCount: view('iteration-count', 'uint32', 1),
        converged: view('converged', 'uint32', 1),
        iterationLimitReached: view('iteration-limit-reached', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    };
    const grid = makeGPURasterMetadata({width, height});
    grid.affine = [2, 0.5, 100, 0, -3, 200];
    graph.add(
      new GPUSegmentationTopologyCleanup({
        grid,
        probability: {
          id: 'probability',
          format: 'float32',
          storage: {kind: 'buffer', values: probabilities},
          validity: inputValidity,
          noDataValue
        },
        classes,
        instanceIds,
        instanceCount,
        maximumIterations,
        forbiddenAdjacencies: rules,
        parameters,
        output
      })
    );
    compiled = graph.compile();
    for (const frame of frames) {
      getBuffer(probabilities).write(new Float32Array(frame.probabilities));
      getBuffer(inputValidity).write(
        frame.validity ? new Uint32Array(frame.validity) : new Uint32Array(cellCount).fill(1)
      );
      getBuffer(classes).write(new Uint32Array(frame.classes));
      getBuffer(instanceIds).write(new Uint32Array(frame.instances));
      getBuffer(parameters).write(
        new Float32Array([frame.probabilityThreshold ?? 0.5, frame.persistenceThreshold ?? 0])
      );
      submitGraph(device, compiled, undefined);
      const oracle = frame.expected ?? computeTopologyCleanupOracle(frame);
      const [
        actualClasses,
        actualInstances,
        actualValidity,
        iteration,
        converged,
        limit,
        complete
      ] = await Promise.all([
        readPlane(output.classes),
        readPlane(output.instanceIds),
        readPlane(output.validity),
        readPlane(output.status.iterationCount),
        readPlane(output.status.converged),
        readPlane(output.status.iterationLimitReached),
        readPlane(output.status.complete)
      ]);
      expect(actualClasses).toEqual(oracle.classes);
      expect(actualInstances).toEqual(oracle.instanceIds);
      expect(actualValidity).toEqual(oracle.validity);
      for (const [cell, classValue, instance] of frame.expectedCells ?? []) {
        expect([actualClasses[cell], actualInstances[cell]]).toEqual([classValue, instance]);
      }
      if (frame.status) {
        const expected = frame.status;
        expect([iteration[0], converged[0], limit[0], complete[0]]).toEqual([
          expected.iterationCount,
          expected.converged,
          expected.iterationLimitReached,
          expected.complete
        ]);
      } else {
        expect(converged).toEqual([1]);
        expect(limit).toEqual([0]);
        expect(complete).toEqual(['complete' in oracle && oracle.complete ? 1 : 0]);
        expect(iteration[0]).toBeGreaterThanOrEqual(1);
        expect(iteration[0]).toBeLessThanOrEqual(maximumIterations);
      }
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of new Set(buffers.values())) buffer.destroy();
    }
  }
}

it('replays persistence cutoffs and malformed inputs without stale labels or status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {...componentScene, noDataValue: 0.125};
  await checkFrames(device, [
    {...scene, persistenceThreshold: 0.25},
    {...scene, persistenceThreshold: 0.375},
    {
      ...scene,
      persistenceThreshold: NaN,
      status: {iterationCount: 0, converged: 0, iterationLimitReached: 0, complete: 0}
    },
    {
      ...scene,
      probabilities: [NaN, -0.25, 1.25, 0.125, 0.75, 0.75, 0.25, 0.875, 0.875],
      instances: [0, 0, 0, 0, 4, 3, 0, 1, 1]
    },
    {...scene, persistenceThreshold: 0.25}
  ]);
});

it('fills shallow holes, retains the exterior, and respects diagonal and nodata openings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const diagonalOpening = [...holeScene.probabilities];
  diagonalOpening[8] = 0.375;
  const validity = Array<number>(35).fill(1);
  validity[12] = 0;
  const scene = {
    ...holeScene,
    instanceCount: 2,
    rules: [{name: 'row boundary', firstClass: 10, secondClass: 20}]
  };
  const conflictingHoleClasses = [...scene.classes];
  conflictingHoleClasses[9] = 10; // The earliest foreground contact for the shallow hole.
  conflictingHoleClasses[17] = 20; // The filled cell loses this new contact at its original score.
  const boundaryProbabilities = Array<number>(35).fill(0);
  const boundaryClasses = Array<number>(35).fill(0);
  const boundaryInstances = Array<number>(35).fill(0);
  boundaryProbabilities[6] = 0.875;
  boundaryProbabilities[7] = 0.625;
  boundaryClasses[6] = 10;
  boundaryClasses[7] = 20;
  boundaryInstances[6] = 1;
  boundaryInstances[7] = 2;
  await checkFrames(device, [
    {...scene, persistenceThreshold: 0.375},
    {...scene, persistenceThreshold: 0.75},
    {...scene, persistenceThreshold: 0.75, probabilities: diagonalOpening, validity},
    {
      ...scene,
      persistenceThreshold: 0.75,
      classes: conflictingHoleClasses,
      expectedCells: [[16, 7, 1]]
    },
    {
      ...scene,
      classes: incompatibleHoleScene.classes,
      persistenceThreshold: 0.375,
      expectedCells: [[16, 0, 0]]
    },
    {
      ...scene,
      probabilities: boundaryProbabilities,
      classes: boundaryClasses,
      instances: boundaryInstances
    }
  ]);
});

it('resolves adjacency and instance ties through logical graph value ports', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height, instanceCount, rules, probabilities, classes, instances} = adjacencyScene;
  const status = {
    iterationCount: 'rounds',
    converged: 'converged',
    iterationLimitReached: 'iterationLimitReached',
    complete: 'complete'
  };
  const operation = new GPUSegmentationTopologyCleanupOperation({
    grid: makeGPURasterMetadata({width, height}),
    probability: {
      id: 'probability',
      format: 'float32',
      storage: {kind: 'buffer', values: 'probability'}
    },
    classes: 'inputClasses',
    instanceIds: 'inputInstances',
    instanceCount,
    forbiddenAdjacencies: rules,
    parameters: 'settings',
    output: {classes: 'classes', instanceIds: 'instances', validity: 'validity', status}
  });
  const result = await runOperationGraph(device, {
    operations: [operation],
    inputs: {
      probability: {format: 'float32', values: new Float32Array(probabilities)},
      inputClasses: {format: 'uint32', values: new Uint32Array(classes)},
      inputInstances: {format: 'uint32', values: new Uint32Array(instances)},
      settings: {format: 'float32', values: new Float32Array([0.5, 0])}
    },
    outputs: ['classes', 'instances', 'validity', ...Object.values(status)]
  });
  const oracle = computeTopologyCleanupOracle(adjacencyScene);
  expect(result['classes']).toEqual(new Uint32Array(oracle.classes));
  expect(result['instances']).toEqual(new Uint32Array(oracle.instanceIds));
  expect(result['validity']).toEqual(new Uint32Array(oracle.validity));
  expect(result['complete']).toEqual(new Uint32Array([1]));
  expect(result['converged']).toEqual(new Uint32Array([1]));
  expect(result['iterationLimitReached']).toEqual(new Uint32Array([0]));
  expect(result['rounds']?.[0]).toBeGreaterThanOrEqual(2);
  expect(result['rounds']?.[0]).toBeLessThanOrEqual(32);
});

it('repairs holes using surviving, compatible donors and publishes both donor labels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkFrames(device, [
    {
      ...reopenedHoleScene,
      expectedCells: [
        [9, 1, 1],
        [16, 1, 1],
        [13, 1, 2]
      ]
    },
    {...twoDonorScene, expectedCells: [[16, 10, 2]]}
  ]);
});

it('prunes isolated instance fragments even when one round exhausts the exterior solve', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The two foreground endpoints and their same-ID instance pieces are isolated. Both
  // converge in one round. The halo has real edges and cannot stabilize in its first round.
  await checkFrames(
    device,
    [
      {
        width: 3,
        height: 1,
        probabilities: [0.875, 0, 0.875],
        classes: [1, 0, 1],
        instances: [1, 0, 1],
        instanceCount: 1,
        expected: {classes: [1, 0, 0], instanceIds: [1, 0, 0], validity: [1, 1, 1]},
        status: {iterationCount: 1, converged: 0, iterationLimitReached: 1, complete: 0}
      }
    ],
    {maximumIterations: 1}
  );
});

it('publishes the same snapshot-round fallback on repeated two-round replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The first snapshot links cells 6 and 7 to different roots. The second joins those
  // roots and records a change. There is no third round to certify the foreground cut.
  const labels = [1, 0, 2, 0, 3, 4, 5, 6, 0, 0];
  const frame: CleanupFrame = {
    width: 5,
    height: 2,
    probabilities: [0.875, 0, 0.875, 0.375, 0.625, 0.875, 0.875, 0.875, 0.375, 0.375],
    classes: labels,
    instances: labels,
    instanceCount: 6,
    persistenceThreshold: 0.375,
    expected: {classes: labels, instanceIds: labels, validity: Array<number>(10).fill(1)},
    status: {iterationCount: 2, converged: 0, iterationLimitReached: 1, complete: 0}
  };
  await checkFrames(device, [frame, frame, frame], {maximumIterations: 2});
});

it('replays a changing inclusive probability cut', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame: CleanupFrame = {
    width: 3,
    height: 1,
    probabilities: [0.25, 0.5, 0.75],
    classes: [1, 2, 3],
    instances: [1, 2, 3],
    instanceCount: 3
  };
  await checkFrames(device, [
    {
      ...frame,
      probabilityThreshold: 0.5,
      expectedCells: [
        [0, 0, 0],
        [1, 2, 2],
        [2, 3, 3]
      ]
    },
    {
      ...frame,
      probabilityThreshold: 0.75,
      expectedCells: [
        [0, 0, 0],
        [1, 0, 0],
        [2, 3, 3]
      ]
    }
  ]);
});

it('rejects subnormal samples and accepts both signed zeros in packed output words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame: CleanupFrame = {
    width: 1,
    height: 1,
    probabilities: [0],
    classes: [7],
    instances: [1],
    instanceCount: 1,
    probabilityThreshold: 0,
    noDataValue: 2 ** -149
  };
  await checkFrames(
    device,
    [
      {...frame, probabilities: [-(2 ** -149)], expectedCells: [[0, MISSING, MISSING]]},
      {...frame, probabilities: [2 ** -149], expectedCells: [[0, MISSING, MISSING]]},
      {...frame, probabilities: [-0], expectedCells: [[0, 7, 1]]},
      {...frame, expectedCells: [[0, 7, 1]]}
    ],
    {shareValidity: true}
  );
});
