// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {MERGE_TREE_SPLICE_MAXIMUM_ENDPOINT_STEPS} from '../../../src/analysis-core/kernels/parallel-merge-tree';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {GPUScalarFieldPersistence} from '../../../src/raster-analysis/scalar-field-persistence/gpu-scalar-field-persistence';
import {GPUScalarFieldPersistenceOperation} from '../../../src/raster-analysis/scalar-field-persistence/gpu-scalar-field-persistence-operation';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computePersistenceOracle,
  getDisconnectedLabelCells,
  MAXIMUM_FINITE_FLOAT32,
  type PersistenceOracleInput
} from './scalar-field-persistence-oracle';

type Frame = Pick<PersistenceOracleInput, 'values' | 'validity' | 'threshold'> & {
  expected?: ReturnType<typeof computePersistenceOracle>;
};

/** Replays the same compiled graph, matching every output word and the untouched pair tail. */
async function checkFrames(
  device: Device,
  configuration: Omit<PersistenceOracleInput, keyof Frame>,
  frames: readonly Frame[],
  options: {storageKind?: 'texture'; preSplicedEdges?: number} = {}
) {
  const {width, height, capacity, connectivity, filtration} = configuration;
  const {storageKind, preSplicedEdges} = options;
  const cellCount = width * height;
  const graph = new GPUCommandGraph(device);
  const grid = makeGPURasterMetadata({width, height});
  const resources: {destroy(): void}[] = [];
  const track = <Resource extends {destroy(): void}>(resource: Resource): Resource => {
    resources.push(resource);
    return resource;
  };
  const outputBuffer = (length: number) => track(createOutputBuffer(device, length));
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const field =
      storageKind === 'texture'
        ? track(
            device.createTexture({
              format: 'r32float',
              width,
              height,
              usage: Texture.SAMPLE | Texture.COPY_DST
            })
          )
        : track(createInputBuffer(device, new Float32Array(cellCount)));
    const validity = track(createInputBuffer(device, new Uint32Array(cellCount)));
    const band = {
      id: 'samples',
      format: 'float32' as const,
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', cellCount)
    };
    const scalarField =
      field instanceof Texture
        ? {
            ...band,
            storage: {
              kind: 'texture' as const,
              view: graph.createTextureView(
                graph.importTexture(
                  {id: 'field', format: 'r32float', width, height, usage: field.props.usage},
                  field
                )
              )
            }
          }
        : {
            ...band,
            storage: {
              kind: 'buffer' as const,
              values: importGraphBuffer(graph, 'field', field, 'float32', cellCount)
            }
          };
    const parameters = track(createInputBuffer(device, new Float32Array(1)));
    const birthCells = outputBuffer(capacity || 2);
    const deathCells = capacity === 0 ? birthCells : outputBuffer(capacity);
    const pairValues = capacity === 0 ? birthCells : outputBuffer(2 * capacity);
    const labels = outputBuffer(cellCount);
    const packedStatus = outputBuffer(2);
    const requiredCount = outputBuffer(1);
    const overflow = outputBuffer(1);
    const expectedBirths = Array<number>(capacity).fill(0xaaaaaaaa);
    const expectedDeaths = Array<number>(capacity).fill(0xbbbbbbbb);
    const expectedValues = Array<number>(2 * capacity).fill(-12345);
    if (capacity > 0) {
      birthCells.write(new Uint32Array(expectedBirths));
      deathCells.write(new Uint32Array(expectedDeaths));
      pairValues.write(new Float32Array(expectedValues));
    }

    const births = importGraphBuffer(graph, 'birth', birthCells, 'uint32', capacity);
    const count = importGraphBuffer(graph, 'count-and-complete', packedStatus, 'uint32', 1);
    const contributor = new GPUScalarFieldPersistence({
      grid,
      connectivity,
      filtration,
      scalarField,
      parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32', 1),
      output: {
        labels: importGraphBuffer(graph, 'labels', labels, 'uint32', cellCount),
        pairs: {
          ids: births,
          deathCells:
            capacity === 0
              ? births
              : importGraphBuffer(graph, 'death', deathCells, 'uint32', capacity),
          values:
            capacity === 0
              ? graph.createDataView(births.buffer, {format: 'float32x2', length: 0})
              : importGraphBuffer(graph, 'values', pairValues, 'float32x2', capacity),
          status: {
            count,
            requiredCount: importGraphBuffer(graph, 'required', requiredCount, 'uint32', 1),
            overflow: importGraphBuffer(graph, 'overflow', overflow, 'uint32', 1),
            complete: graph.createDataView(count.buffer, {
              format: 'uint32',
              length: 1,
              byteOffset: Uint32Array.BYTES_PER_ELEMENT
            })
          }
        }
      }
    });
    const trace = preSplicedEdges === undefined ? undefined : outputBuffer(2);
    if (trace && preSplicedEdges !== undefined) {
      recordWGSLKernelNodes(graph);
      graph.add(
        controlSpliceSchedule(
          graph,
          contributor,
          preSplicedEdges,
          cellCount,
          importGraphBuffer(graph, 'pending-by-round', trace, 'uint32', 2)
        )
      );
    } else {
      graph.add(contributor);
    }

    compiled = graph.compile();
    for (const frame of frames) {
      if (field instanceof Texture) field.writeData(frame.values);
      else field.write(frame.values);
      validity.write(frame.validity ?? new Uint32Array(cellCount).fill(1));
      parameters.write(new Float32Array([frame.threshold ?? 0]));
      const oracle = computePersistenceOracle({...configuration, ...frame});
      if (frame.expected) expect(oracle).toEqual(frame.expected);
      const expected = frame.expected ?? oracle;
      submitGraph(device, compiled, undefined);

      if (trace) expect(await readUint32(trace, 2)).toEqual([1, 0]);
      const [packedWords, requiredCountWord, overflowWord] = await Promise.all([
        readUint32(packedStatus, 2),
        readUint32(requiredCount, 1),
        readUint32(overflow, 1)
      ]);
      expect(packedWords).toEqual([expected.status.count, expected.status.complete]);
      expect(requiredCountWord).toEqual([expected.status.requiredCount]);
      expect(overflowWord).toEqual([expected.status.overflow]);
      const actualLabels = await readUint32(labels, cellCount);
      expect(getDisconnectedLabelCells(actualLabels, width, height, connectivity)).toEqual([]);
      expect(actualLabels).toEqual(expected.labels);
      if (capacity > 0) {
        for (const [row, pair] of expected.pairs.entries()) {
          expectedBirths[row] = pair.birthCell;
          expectedDeaths[row] = pair.deathCell;
          expectedValues[row * 2] = pair.birthValue;
          expectedValues[row * 2 + 1] = pair.deathValue;
        }
        expect(await readUint32(birthCells, capacity)).toEqual(expectedBirths);
        expect(await readUint32(deathCells, capacity)).toEqual(expectedDeaths);
        // Endpoint values are source float32 samples or signed infinity. Exact match rejects NaN.
        expect(await readFloat32(pairValues, 2 * capacity)).toEqual(expectedValues);
      }
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const resource of resources) resource.destroy();
    }
  }
}

/**
 * Resume a legal serial prefix of the shared tree builder. Prefix edge i joins cells i+2
 * and i+3 into edge node CELL_COUNT+i. Only the two edges incident to cell 1 remain
 * unprocessed. Reaching cell 2's previous component root takes more than one round.
 */
function controlSpliceSchedule(
  graph: GPUCommandGraph,
  contributor: GPUScalarFieldPersistence,
  prefixEdges: number,
  cellCount: number,
  trace: GraphDataView<'uint32'>
): GPUCommandNode[] {
  const nodes = contributor.getCommandNodes(graph);
  const treeId = `${contributor.id}-tree`;
  const firstRound = getWGSLKernelNodeRecord(graph, `${treeId}-splice-round-0`);
  function binding(name: string) {
    const view = firstRound?.bindings.find(binding => binding.name === name)?.view;
    if (!view) throw new Error(`missing splice binding ${name}`);
    return view;
  }
  const initialState = createWGSLKernelNode(graph, {
    id: 'controlled-splice-prefix',
    operation: 'GPUScalarFieldPersistence',
    invocationCount: prefixEdges,
    bindings: [
      getWGSLKernelBinding('parents', binding('parents'), 'read_write'),
      getWGSLKernelBinding('firstTasks', binding('firstTasks'), 'read_write'),
      getWGSLKernelBinding('secondTasks', binding('secondTasks'), 'read_write')
    ],
    body: `
  let edge = ${cellCount}u + index;
  parents[parentsOffset + index + 3u] = edge;
  if (index == 0u) { parents[parentsOffset + 2u] = edge; }
  else { parents[parentsOffset + edge - 1u] = edge; }
  firstTasks[firstTasksOffset + 2u * index] = 0xffffffffu;
  secondTasks[secondTasksOffset + 2u * index] = 0xffffffffu;`
  });
  const traceRound = (round: number) =>
    createWGSLKernelNode(graph, {
      id: `read-pending-splice-${round}`,
      operation: 'GPUScalarFieldPersistence',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('pending', binding('pending')),
        getWGSLKernelBinding('trace', trace, 'read_write')
      ],
      body: `trace[traceOffset + ${round}u] = pending[pendingOffset];`
    });
  const insertAfter = new Map([
    [`${treeId}-splice-seed`, initialState],
    [`${treeId}-splice-round-0`, traceRound(0)],
    [`${treeId}-splice-round-1`, traceRound(1)]
  ]);
  return nodes.flatMap(node => {
    const insertion = insertAfter.get(node.id);
    return insertion ? [node, insertion] : [node];
  });
}

it('reports exact sublevel pairs and labels across threshold, mask, and invalid-parameter replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = new Float32Array([0, 5, 2, 6, 1]);
  await checkFrames(device, {width: 5, height: 1, capacity: 2}, [
    {values, threshold: 3}, // Exact threshold equality, with an overflowing compact list.
    {values, threshold: 4}, // Count fits while some labels reference a canceled birth.
    {values, threshold: NaN},
    {values, validity: new Uint32Array(5)},
    {values: new Float32Array([0, 8, 2, 5, 3]), threshold: 7},
    {values, threshold: 3}
  ]);
});

it('handles diagonal edges, signed-zero plateaus, and simultaneous elder-rule merges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plateau = {
    values: new Float32Array([0, 0, -0, -0, 0, 0]),
    validity: new Uint32Array([1, 0, 1, 1, 1, 1])
  };
  for (const connectivity of [4, 8] as const) {
    await checkFrames(device, {width: 3, height: 2, capacity: 6, connectivity}, [
      plateau,
      {...plateau, threshold: 0.25},
      {values: new Float32Array([0, 2, NaN, 2, 0, NaN])}
    ]);
  }
  await checkFrames(device, {width: 3, height: 3, capacity: 5}, [
    {values: new Float32Array([NaN, 3, NaN, 2, 4, 1, NaN, 0, NaN]), threshold: 1.5}
  ]);
});

it('preserves essential maxima across no-data barriers and with zero pair capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const capacity of [0, 5]) {
    await checkFrames(device, {width: 5, height: 1, filtration: 'superlevel', capacity}, [
      {values: new Float32Array([7, 2, 9, 1, 8]), threshold: 5},
      {values: new Float32Array([2, NaN, -1, Infinity, 0])}
    ]);
  }
});

it('matches a fixed masked cyclic raster in both threshold frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 33;
  const height = 17;
  const values = Float32Array.from(
    {length: width * height},
    (_, cell) => ((cell * 317) % 113) - 56
  );
  const validity = Uint32Array.from(values, (_, cell) => Number(cell % 19 !== 0));
  await checkFrames(
    device,
    {width, height, filtration: 'superlevel', connectivity: 8, capacity: 96},
    [
      {values, validity},
      {values, validity, threshold: 21}
    ]
  );
});

it('keeps each basin connected to its retained birth and joins across the canceled saddle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = new Float32Array([0, 5, 1, 6]);
  const essential = {birthCell: 0, deathCell: 0xffffffff, birthValue: 0, deathValue: Infinity};
  await checkFrames(device, {width: 4, height: 1, capacity: 2}, [
    {
      values,
      expected: {
        pairs: [essential, {birthCell: 2, deathCell: 1, birthValue: 1, deathValue: 5}],
        labels: [0, 0, 2, 2],
        status: {count: 2, requiredCount: 2, overflow: 0, complete: 1}
      }
    },
    {
      values,
      threshold: 5,
      expected: {
        pairs: [essential],
        labels: [0, 0, 0, 0],
        status: {count: 1, requiredCount: 1, overflow: 0, complete: 1}
      }
    }
  ]);
});

it.each([
  'sublevel',
  'superlevel'
] as const)('retains a persistence beyond the f32 range in %s', async filtration => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximum = MAXIMUM_FINITE_FLOAT32;
  const birthValue = filtration === 'sublevel' ? -maximum : maximum;
  await checkFrames(device, {width: 3, height: 1, filtration, capacity: 2}, [
    {
      values: new Float32Array([birthValue, -birthValue, birthValue]),
      threshold: maximum,
      expected: {
        pairs: [
          {
            birthCell: 0,
            deathCell: 0xffffffff,
            birthValue,
            deathValue: filtration === 'sublevel' ? Infinity : -Infinity
          },
          {birthCell: 2, deathCell: 1, birthValue, deathValue: -birthValue}
        ],
        labels: [0, 0, 2],
        status: {count: 2, requiredCount: 2, overflow: 0, complete: 1}
      }
    }
  ]);
});

it('resumes a splice left pending after the first dispatch and publishes the resulting pairs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prefixEdges = MERGE_TREE_SPLICE_MAXIMUM_ENDPOINT_STEPS + 2;
  const width = prefixEdges + 3;
  const saddle = prefixEdges + 1;
  const values = Float32Array.from({length: width}, (_, cell) =>
    cell === 0 ? 1 : cell === 1 ? saddle : cell - 2
  );
  const frame = {
    values,
    expected: {
      pairs: [
        {birthCell: 0, deathCell: 1, birthValue: 1, deathValue: saddle},
        {birthCell: 2, deathCell: 0xffffffff, birthValue: 0, deathValue: Infinity}
      ],
      labels: [0, 0, ...Array<number>(prefixEdges + 1).fill(2)],
      status: {count: 2, requiredCount: 2, overflow: 0, complete: 1}
    }
  };
  await checkFrames(device, {width, height: 1, capacity: 2}, [frame, frame], {
    preSplicedEdges: prefixEdges
  });
});

it('reads a texture-backed field and labels an isolated valid cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkFrames(
    device,
    {width: 1, height: 1, capacity: 1, connectivity: 8},
    [
      {values: new Float32Array([-7]), threshold: 10},
      {values: new Float32Array([-7]), validity: new Uint32Array([0])}
    ],
    {storageKind: 'texture'}
  );
});

it('runs the buffer operation with calibrated integer samples and raw-domain no-data', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 7, height: 1});
  const status = {
    count: 'count',
    requiredCount: 'required',
    overflow: 'overflow',
    complete: 'complete'
  };
  const operation = new GPUScalarFieldPersistenceOperation({
    grid,
    scalarField: {
      id: 'encoded',
      format: 'sint32',
      storage: {kind: 'buffer', values: 'field'},
      noDataValue: -99,
      scale: 0.5,
      offset: -2
    },
    parameters: 'settings',
    pairCapacity: 3,
    output: {
      labels: 'labels',
      pairs: {ids: 'birthCells', deathCells: 'deathCells', values: 'pairValues', status}
    }
  });
  const output = await runOperationGraph(device, {
    operations: [operation],
    inputs: {
      field: {format: 'sint32', values: new Int32Array([4, 14, 8, 16, -99, 6, 12])},
      settings: {format: 'float32', values: new Float32Array([2])}
    },
    outputs: ['labels', 'birthCells', 'deathCells', 'pairValues', ...Object.values(status)]
  });
  const reference = computePersistenceOracle({
    width: 7,
    height: 1,
    capacity: 3,
    threshold: 2,
    values: new Float32Array([0, 5, 2, 6, NaN, 1, 4])
  });
  expect(output['labels']).toEqual(new Uint32Array(reference.labels));
  expect(output['birthCells']).toEqual(Uint32Array.from(reference.pairs, pair => pair.birthCell));
  expect(output['deathCells']).toEqual(Uint32Array.from(reference.pairs, pair => pair.deathCell));
  expect(output['pairValues']).toEqual(
    new Float32Array(reference.pairs.flatMap(pair => [pair.birthValue, pair.deathValue]))
  );
  for (const [key, name] of Object.entries(status) as [keyof typeof status, string][]) {
    expect(output[name]).toEqual(new Uint32Array([reference.status[key]]));
  }
});

it('checks the raw uint32 nodata sentinel before rounding samples to float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sentinel = 16_777_216;
  const status = {
    count: 'count',
    requiredCount: 'requiredCount',
    overflow: 'overflow',
    complete: 'complete'
  };
  const operation = new GPUScalarFieldPersistenceOperation({
    grid: makeGPURasterMetadata({width: 3, height: 1}),
    scalarField: {
      id: 'encoded',
      format: 'uint32',
      storage: {kind: 'buffer', values: 'field'},
      noDataValue: sentinel
    },
    parameters: 'settings',
    pairCapacity: 2,
    output: {
      labels: 'labels',
      pairs: {ids: 'birthCells', deathCells: 'deathCells', values: 'pairValues', status}
    }
  });
  const output = await runOperationGraph(device, {
    operations: [operation],
    inputs: {
      field: {
        format: 'uint32',
        values: new Uint32Array([sentinel + 1, sentinel, sentinel + 1])
      },
      settings: {format: 'float32', values: new Float32Array([0])}
    },
    outputs: ['labels', 'birthCells', 'deathCells', 'pairValues', 'count', 'complete']
  });
  expect(output['count']).toEqual(new Uint32Array([2]));
  expect(output['complete']).toEqual(new Uint32Array([1]));
  expect(output['birthCells']).toEqual(new Uint32Array([0, 2]));
  expect(output['labels']).toEqual(new Uint32Array([0, 0xffffffff, 2]));
  expect(output['deathCells']).toEqual(new Uint32Array([0xffffffff, 0xffffffff]));
  expect(output['pairValues']).toEqual(new Float32Array([sentinel, Infinity, sentinel, Infinity]));
});
