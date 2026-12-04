// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  GPUGraph,
  gpuGraph,
  type CompiledGPUCommandGraph
} from '@luma.gl/graph/gpu-core';
import {CPUVector} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPUMultimodalAnalogueSearchOperation} from '../../../src/gpu-spatial-analysis/analogue-search/cpu-multimodal-analogue-search-operation';
import {GPUMultimodalAnalogueSearchOperation} from '../../../src/gpu-spatial-analysis/analogue-search/gpu-multimodal-analogue-search-operation';
import {GPUMultimodalAnalogueSearch} from '../../../src/gpu-spatial-analysis/analogue-search/gpu-multimodal-analogue-search';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  getCPUVectorRows,
  makeCPUVector,
  runOperationGraph,
  type OperationGraphInput
} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createEuclideanUnderflowCase,
  createGeographicCase,
  createMultimodalCase,
  type AnalogueSearchCase
} from './analogue-search-reference';
import {
  createSearchOperationProps,
  createWeightedAnalogueCase,
  expectSearchOutputs,
  getSearchOperationOracle,
  SEARCH_OUTPUT_NAMES
} from './analogue-search-operation-fixture';

/** GPU/reference tolerance at the score scale of these fixtures. Integers and NaNs are exact. */
const DISTANCE_TOLERANCE = 2e-5;

async function runDirectSearch(
  device: Device,
  fixture: AnalogueSearchCase,
  parameters: Float32Array
) {
  const props = createSearchOperationProps(fixture);
  const graph = new GPUCommandGraph<undefined>(device);
  const buffers: Buffer[] = [];
  const outputBuffers: Record<string, Buffer> = {};
  const importInput = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, format);
  };
  const importOutput = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    buffer.write(new Uint32Array(length).fill(0xdeadc0de));
    outputBuffers[name] = buffer;
    return importGraphBuffer(graph, name, buffer, format);
  };
  const slotCount = props.queryCount * props.resultCapacity;
  let compiled: CompiledGPUCommandGraph<undefined> | undefined;
  try {
    graph.add(
      new GPUMultimodalAnalogueSearch({
        id: props.id,
        values: importInput(props.values, 'float32', fixture.values),
        queryIds: importInput(props.queryIds, 'uint32', fixture.queryIds),
        blockMask: fixture.blockMask && importInput(props.blockMask!, 'uint32', fixture.blockMask),
        mask: fixture.mask && importInput(props.mask!, 'uint32', fixture.mask),
        regionMask:
          fixture.regionMask && importInput(props.regionMask!, 'uint32', fixture.regionMask),
        positions:
          fixture.positions && importInput(props.positions!, 'float32x2', fixture.positions),
        parameters: importInput(props.parameters, 'float32', parameters),
        blocks: props.blocks,
        resultCapacity: props.resultCapacity,
        maximumPairCount: props.maximumPairCount,
        spatialContext: props.spatialContext,
        output: {
          topIds: importOutput(props.output.topIds, 'uint32', slotCount),
          distances: importOutput(props.output.distances, 'float32', slotCount),
          validity: importOutput(props.output.validity, 'uint32', slotCount),
          counts: importOutput(props.output.counts, 'uint32', props.queryCount),
          contributions: importOutput(
            props.output.contributions,
            'float32',
            slotCount * props.blocks.length
          ),
          status: {complete: importOutput(props.output.status.complete, 'uint32', 1)}
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    // Read raw words so signed zero, unfilled NaN payloads and every other bit are checked.
    return Object.fromEntries(
      await Promise.all(
        Object.entries(outputBuffers).map(
          async ([name, buffer]) => [name, await readUint32(buffer)] as const
        )
      )
    );
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

async function checkOperations(
  device: Device,
  fixture: AnalogueSearchCase,
  parameters: Float32Array
) {
  const props = createSearchOperationProps(fixture);
  props.blocks = props.blocks.map(block => ({...block}));
  const inputs: Record<string, OperationGraphInput> = {
    [props.values]: {format: 'float32', values: fixture.values},
    [props.queryIds]: {format: 'uint32', values: fixture.queryIds},
    [props.parameters]: {format: 'float32', values: parameters}
  };
  if (props.blockMask && fixture.blockMask)
    inputs[props.blockMask] = {format: 'uint32', values: fixture.blockMask};
  if (props.mask && fixture.mask) inputs[props.mask] = {format: 'uint32', values: fixture.mask};
  if (props.regionMask && fixture.regionMask)
    inputs[props.regionMask] = {format: 'uint32', values: fixture.regionMask};
  if (props.positions && fixture.positions)
    inputs[props.positions] = {format: 'float32x2', values: fixture.positions};

  const gpuOperation = new GPUMultimodalAnalogueSearchOperation(props);
  const cpuOperation = new CPUMultimodalAnalogueSearchOperation(props);
  const outputs = Object.values(gpuOperation.outputs).map(output => output.value);
  const complete = props.output.status.complete;
  // Deferred lowering and CPU execution must retain the construction-time snapshots.
  props.rowCount += 1;
  props.blocks[0].columnCount += 1;
  props.queryIds = 'changed-query-port';
  props.output.status.complete = 'changed-status-port';
  if (props.spatialContext) props.spatialContext.sphereRadius = 1;

  const direct = await runDirectSearch(device, fixture, parameters);
  const gpu = await runOperationGraph(device, {inputs, operations: [gpuOperation], outputs});
  const cpu = await runOperationGraph(device, {inputs, operations: [cpuOperation], outputs});
  for (const name of outputs) {
    const values = gpu[name];
    const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
    expect([...words], name).toEqual(direct[name]);
  }
  return {gpu, cpu, complete};
}

it.each([
  {
    name: 'multimodal ranking with masks and inclusive planar exclusion',
    fixture: createWeightedAnalogueCase(),
    parameters: Float32Array.of(2, 3, 1)
  },
  {
    name: 'great-circle exclusion across the antimeridian',
    fixture: createGeographicCase(),
    parameters: Float32Array.of(20, 1)
  },
  {
    name: 'a malformed control word',
    fixture: createWeightedAnalogueCase(),
    parameters: Float32Array.of(2, -1, 1)
  },
  {
    name: 'a positive radius without positions',
    fixture: {...createWeightedAnalogueCase(), positions: undefined},
    parameters: Float32Array.of(2, 3, 1)
  }
])('matches direct GPU bytes and the weighted CPU oracle for $name', async ({
  fixture,
  parameters
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {gpu, cpu} = await checkOperations(device, fixture, parameters);
  const oracle = getSearchOperationOracle(fixture, parameters);
  expectSearchOutputs(cpu, oracle, DISTANCE_TOLERANCE);
  expectSearchOutputs(gpu, oracle, DISTANCE_TOLERANCE);
  expectSearchOutputs(gpu, cpu, DISTANCE_TOLERANCE);
});

it.each([
  {backend: 'GPU', Operation: GPUMultimodalAnalogueSearchOperation},
  {backend: 'CPU', Operation: CPUMultimodalAnalogueSearchOperation}
])('uses updated query IDs and controls on the same compiled $backend graph', async ({
  Operation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {values, blocks} = createMultimodalCase();
  const fixture = {values, blocks, queryIds: Uint32Array.of(0), resultCapacity: 2};
  const props = createSearchOperationProps(fixture);
  const {output} = props;
  const outputNames = [
    output.topIds,
    output.distances,
    output.validity,
    output.counts,
    output.contributions,
    output.status.complete
  ];
  const activeParameters = Float32Array.of(0, 1, 0, 0);
  // Row 0's embedding ties rows 1 and 2 at zero. Row 6's zero embedding first matches row 8,
  // then ties all usable nonzero embeddings at one and chooses the first source row (row 0).
  const frames = [
    {
      queryRow: 0,
      parameters: activeParameters,
      topIds: [1, 2],
      distances: [0, 0],
      contributions: [0, NaN, NaN, 0, NaN, NaN],
      validity: [1, 1],
      count: 2,
      complete: 1
    },
    {
      queryRow: 6,
      parameters: activeParameters,
      topIds: [8, 0],
      distances: [0, 1],
      contributions: [0, NaN, NaN, 1, NaN, NaN],
      validity: [1, 1],
      count: 2,
      complete: 1
    },
    {
      queryRow: 6,
      parameters: Float32Array.of(0, -1, 0, 0),
      topIds: [0xffffffff, 0xffffffff],
      distances: [NaN, NaN],
      contributions: [NaN, NaN, NaN, NaN, NaN, NaN],
      validity: [0, 0],
      count: 0,
      complete: 0
    }
  ];
  const graph = new GPUGraph({id: 'analogue-operation-replay'});
  graph.addInput(props.values, gpuGraph.vector('float32', {length: values.length}));
  graph.addInput(props.queryIds, gpuGraph.vector('uint32', {length: props.queryCount}));
  graph.addInput(props.parameters, gpuGraph.vector('float32', {length: activeParameters.length}));
  const operation = new Operation(props);
  graph.add(operation);
  const compiled = graph.compile<Record<string, CPUVector>>(device, {
    outputs: outputNames,
    outputLocations: Object.fromEntries(outputNames.map(name => [name, 'cpu' as const]))
  });
  try {
    const featureRows = makeCPUVector('float32', values);
    for (const [frameIndex, frame] of frames.entries()) {
      const results = await compiled.run({
        inputs: {
          [props.values]: featureRows,
          [props.queryIds]: makeCPUVector('uint32', Uint32Array.of(frame.queryRow)),
          [props.parameters]: makeCPUVector('float32', frame.parameters)
        }
      });
      const expected = {
        [output.topIds]: frame.topIds,
        [output.distances]: frame.distances,
        [output.validity]: frame.validity,
        [output.counts]: [frame.count],
        [output.contributions]: frame.contributions,
        [output.status.complete]: [frame.complete]
      };
      for (const [name, rows] of Object.entries(expected)) {
        expect(results[name]).toBeInstanceOf(CPUVector);
        expect([...getCPUVectorRows(results[name])], `frame ${frameIndex}, ${name}`).toEqual(rows);
      }
    }
  } finally {
    compiled.destroy();
    if (operation instanceof GPUMultimodalAnalogueSearchOperation) operation.destroy();
  }
});

it('retains raw GPU underflow status and lets the float64 CPU run certify its result', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {...createEuclideanUnderflowCase(), resultCapacity: 2};
  const parameters = Float32Array.of(0, 1);
  const {gpu, cpu, complete} = await checkOperations(device, fixture, parameters);
  expect([...gpu[complete]]).toEqual([0]);
  expect([...cpu[complete]]).toEqual([1]);
  expectSearchOutputs(cpu, getSearchOperationOracle(fixture, parameters), DISTANCE_TOLERANCE);
  // The second-ranked place has a positive float32 result even though its squared norm
  // underflows in float32. A fixture-scale absolute tolerance would accept an erroneous zero.
  const tinyDistance = Math.fround((2 ** -80 * 4) / Math.sqrt(3));
  expect(cpu[SEARCH_OUTPUT_NAMES.distances][1]).toBe(tinyDistance);
  expect(cpu[SEARCH_OUTPUT_NAMES.contributions][1]).toBe(tinyDistance);
});
