// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUGather,
  GPUHashIndex,
  GPUHashIndexQuery,
  GPU_HASH_INDEX_STATISTICS_LENGTH,
  GPU_HASH_QUERY_STATISTICS_LENGTH
} from '@luma.gl/graph/gpu-primitives';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUMinimumCountSuppressionParameters,
  GPUMinimumCountSuppression
} from '../../../src/dataframe-analysis/disclosure-control/index';
import {GPUFlowAggregation} from '../../../src/gpu-network/flow-aggregation/index';
import {GPUCellAggregation} from '../../../src/gpu-spatial-analysis/cell-aggregation/index';
import {
  getGPUDotDensityParameterValues,
  GPUDotDensity
} from '../../../src/gpu-spatial-analysis/dot-density/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {countAndMaskFixture, createDisclosureFixture} from './minimum-count-suppression-oracle';

type Format = 'float32' | 'uint32' | 'float32x2' | 'uint32x2';

function createGraphFixture(device: Device, id?: string) {
  const graph = new GPUCommandGraph(device, {id});
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  function input<StorageFormat extends Format>(
    name: string,
    format: StorageFormat,
    data: Float32Array | Uint32Array
  ) {
    const buffer = data.length ? createInputBuffer(device, data) : createOutputBuffer(device, 1);
    buffers.push(buffer);
    const length = data.length / (format.endsWith('x2') ? 2 : 1);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }
  function output<StorageFormat extends Format>(
    name: string,
    format: StorageFormat,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length * (format.endsWith('x2') ? 2 : 1));
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }
  function suppressionOutput<StorageFormat extends Format>(
    name: string,
    format: StorageFormat,
    length: number
  ) {
    const values = output(`${name}-values`, format, length);
    const validity = output(`${name}-validity`, 'uint32', length);
    const rowStatus = output(`${name}-row-status`, 'uint32', length);
    const complete = output(`${name}-complete`, 'uint32', 1);
    const invalidCount = output(`${name}-invalid-count`, 'uint32', 1);
    const overflow = output(`${name}-overflow`, 'uint32', 1);
    return {
      output: {
        values: values.view,
        validity: validity.view,
        rowStatus: rowStatus.view,
        status: {complete: complete.view, invalidCount: invalidCount.view, overflow: overflow.view}
      },
      values: values.buffer,
      validity: validity.buffer,
      rowStatus: rowStatus.buffer,
      complete: complete.buffer,
      invalidCount: invalidCount.buffer,
      overflow: overflow.buffer
    };
  }
  const compile = () => (compiled ??= graph.compile());
  return {
    graph,
    input,
    output,
    suppressionOutput,
    compile,
    submit() {
      submitGraph(device, compile());
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('matches the Arrow count-and-mask oracle and clears stale releases on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createGraphFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'disclosure-parameters',
    format: 'uint32',
    length: 1,
    values: getGPUMinimumCountSuppressionParameters(2).values
  });
  try {
    const {graph, input, suppressionOutput} = harness;
    const fixture = createDisclosureFixture();
    const {contributions, groups, liveGroupCount} = fixture;
    const personIds = input('people', 'uint32', contributions.getChild('personId')!.toArray());
    const groupRows = input('groups', 'uint32', contributions.getChild('groupRow')!.toArray());
    const mask = input('contribution-mask', 'uint32', contributions.getChild('include')!.toArray());
    const values = input('values', 'float32', groups.getChild('value')!.toArray());
    const aggregateValidity = input(
      'value-mask',
      'uint32',
      groups.getChild('aggregateValidity')!.toArray()
    );
    const geometryMask = input(
      'geometry-mask',
      'uint32',
      groups.getChild('geometryMask')!.toArray()
    );
    const count = input('source-count', 'uint32', Uint32Array.of(liveGroupCount));
    const complete = input('source-complete', 'uint32', Uint32Array.of(1));
    const overflow = input('source-overflow', 'uint32', Uint32Array.of(0));
    const candidateOverflow = input('source-candidate-overflow', 'uint32', Uint32Array.of(0));
    const pairOverflow = input('source-pair-overflow', 'uint32', Uint32Array.of(0));
    const sumOverflow = input('source-sum-overflow', 'uint32', Uint32Array.of(0));
    const result = suppressionOutput('released', 'float32', groups.numRows);
    const contributor = new GPUMinimumCountSuppression({
      values: values.view,
      groupRows: groupRows.view,
      personIds: personIds.view,
      mask: mask.view,
      aggregateValidity: aggregateValidity.view,
      geometryMask: geometryMask.view,
      parameters: parameters.importToGraph(graph),
      sourceStatus: {
        count: count.view,
        complete: complete.view,
        overflow: overflow.view,
        candidateOverflow: candidateOverflow.view,
        pairOverflow: pairOverflow.view,
        sumOverflow: sumOverflow.view
      },
      output: result.output
    });
    graph.add(contributor);
    const submitWithRecord = contributor.createRecordedSubmission(harness.compile(), parameters);
    const codes: Readonly<Record<string, number>> = {
      absent: 0,
      invalid: 1,
      suppressed: 2,
      published: 3
    };
    async function compare(
      expected: ReturnType<typeof countAndMaskFixture>,
      recordedThreshold?: number,
      expectedOverflow = 0
    ) {
      const record =
        recordedThreshold === undefined
          ? undefined
          : submitWithRecord({
              minimumPersonCount: recordedThreshold,
              encodeOptions: {parameters: undefined, buffers: {[parameters.id]: complete.buffer}},
              record: {
                id: 'arrow-disclosure',
                domains: ['dataframe-analysis'],
                parameters: {'minimum-count-suppression.minimumPersonCount': 1}
              }
            });
      if (!record) harness.submit();
      const actualValues = await readFloat32(result.values);
      expect(actualValues.every(Number.isFinite)).toBe(true);
      expect(actualValues).toEqual(expected.values);
      expect(await readUint32(result.rowStatus)).toEqual(
        expected.states.map(state => codes[state])
      );
      expect(await readUint32(result.validity)).toEqual(
        expected.states.map(state => Number(state === 'published'))
      );
      expect(await readUint32(result.complete)).toEqual([Number(expected.complete)]);
      expect(await readUint32(result.invalidCount)).toEqual([expected.invalidCount]);
      expect(await readUint32(result.overflow)).toEqual([expectedOverflow]);
      if (record) {
        expect(record.parameters?.['minimum-count-suppression.minimumPersonCount']).toBe(
          recordedThreshold
        );
        expect(record.parameters?.['minimum-count-suppression.countBasis']).toBe(
          'distinct-contributing-persons-per-group'
        );
        expect(record.parameters?.['minimum-count-suppression.sourceOverflowPolicy']).toBe(
          'withhold'
        );
        expect(record.graphs[0].nodes.map(node => node.id)).toContain(
          'minimum-count-suppression-internal-publish-values'
        );
      }
      return record;
    }
    const first = await compare(countAndMaskFixture(fixture, 2), 2);
    const second = await compare(countAndMaskFixture(fixture, 3), 3);
    const third = await compare(countAndMaskFixture(fixture, 4), 4);
    expect(new Set([first!.runId, second!.runId, third!.runId]).size).toBe(3);
    parameters.write(getGPUMinimumCountSuppressionParameters(2).values);
    for (const {buffer} of [overflow, candidateOverflow, pairOverflow, sumOverflow]) {
      buffer.write(Uint32Array.of(1));
      await compare(
        countAndMaskFixture(fixture, 2, false),
        undefined,
        Number(buffer === overflow.buffer)
      );
      buffer.write(Uint32Array.of(0));
    }
    complete.buffer.write(Uint32Array.of(0));
    await compare(countAndMaskFixture(fixture, 2, false));
    complete.buffer.write(Uint32Array.of(1));
    parameters.write(Uint32Array.of(0));
    await compare(countAndMaskFixture(fixture, 0));
    parameters.write(getGPUMinimumCountSuppressionParameters(2).values);
    count.buffer.write(Uint32Array.of(9));
    await compare(countAndMaskFixture({...fixture, liveGroupCount: 9}, 2));
    count.buffer.write(Uint32Array.of(liveGroupCount));

    // Two malformed rows, one with both fields invalid, count as exactly two.
    personIds.buffer.write(Uint32Array.of(0xffffffff, 0xffffffff));
    groupRows.buffer.write(Uint32Array.of(7));
    const modified = {
      ...fixture,
      contributions: createDisclosureFixture().contributions
    };
    modified.contributions.getChild('personId')!.set(0, 0xffffffff);
    modified.contributions.getChild('personId')!.set(1, 0xffffffff);
    modified.contributions.getChild('groupRow')!.set(0, 7);
    const malformed = countAndMaskFixture(modified, 2);
    expect(malformed.invalidCount).toBe(2);
    await compare(malformed);
    personIds.buffer.write(Uint32Array.of(7, 42));
    groupRows.buffer.write(Uint32Array.of(1));
    await compare(countAndMaskFixture(fixture, 2));
  } finally {
    harness.destroy();
    parameters.destroy();
  }
});

it('rejects a compiled revision with the same resource IDs and a different overflow policy', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const withholdGraph = createGraphFixture(device, 'flow-release');
  const retainedGraph = createGraphFixture(device, 'flow-release');
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'release-threshold',
    format: 'uint32',
    length: 1
  });
  try {
    function buildRevision(
      harness: ReturnType<typeof createGraphFixture>,
      sourceOverflowPolicy: 'withhold' | 'retain-exact-rows'
    ) {
      const {graph, input, suppressionOutput} = harness;
      const result = suppressionOutput('release', 'float32', 1);
      const contributor = new GPUMinimumCountSuppression({
        id: 'publish-flow',
        values: input('retained-flow-weight', 'float32', Float32Array.of(7)).view,
        groupRows: input('group-rows', 'uint32', Uint32Array.of(0, 0)).view,
        personIds: input('people', 'uint32', Uint32Array.of(1, 2)).view,
        parameters: parameterBuffer.importToGraph(graph),
        sourceStatus: {
          count: input('source-count', 'uint32', Uint32Array.of(1)).view,
          overflow: input('source-overflow', 'uint32', Uint32Array.of(1)).view,
          pairOverflow: input('source-pair-overflow', 'uint32', Uint32Array.of(0)).view
        },
        sourceOverflowPolicy,
        output: result.output
      });
      graph.add(contributor);
      return {contributor, result, compiled: harness.compile()};
    }
    const withhold = buildRevision(withholdGraph, 'withhold');
    const retained = buildRevision(retainedGraph, 'retain-exact-rows');
    expect(() =>
      withhold.contributor.createRecordedSubmission(retained.compiled, parameterBuffer)
    ).toThrow(
      /publish-flow compiled graph sourceOverflowPolicy must be 'withhold', received retain-exact-rows/
    );
    expect(() =>
      retained.contributor.createRecordedSubmission(withhold.compiled, parameterBuffer)
    ).toThrow(
      /publish-flow compiled graph sourceOverflowPolicy must be 'retain-exact-rows', received withhold/
    );

    const request = {
      minimumPersonCount: 2,
      encodeOptions: {parameters: undefined},
      record: {id: 'flow-release', domains: ['dataframe-analysis']}
    };
    const submitWithhold = withhold.contributor.createRecordedSubmission(
      withhold.compiled,
      parameterBuffer
    );
    const withholdRecord = submitWithhold(request);
    expect(withholdRecord.parameters?.['publish-flow.sourceOverflowPolicy']).toBe('withhold');
    expect(await readFloat32(withhold.result.values)).toEqual([0]);
    expect(await readUint32(withhold.result.rowStatus)).toEqual([1]);

    const submitRetained = retained.contributor.createRecordedSubmission(
      retained.compiled,
      parameterBuffer
    );
    const retainedRecord = submitRetained(request);
    expect(retainedRecord.parameters?.['publish-flow.sourceOverflowPolicy']).toBe(
      'retain-exact-rows'
    );
    expect(await readFloat32(retained.result.values)).toEqual([7]);
    expect(await readUint32(retained.result.rowStatus)).toEqual([3]);
    expect(await readUint32(retained.result.complete)).toEqual([0]);
    expect(retainedRecord.runId).not.toBe(withholdRecord.runId);
  } finally {
    retainedGraph.destroy();
    withholdGraph.destroy();
    parameterBuffer.destroy();
  }
});

it('preserves both words of an eligible cell sum and deduplicates across radix workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createGraphFixture(device);
  try {
    const {graph, input, suppressionOutput} = harness;
    const contributionCount = 520;
    const personIds = Uint32Array.from({length: contributionCount}, (_, row) =>
      row % 4 === 3 ? 0 : 0xfffffffe
    );
    const groupRows = Uint32Array.from({length: contributionCount}, (_, row) => row % 2);
    const source = input(
      'fixed-point-storage',
      'uint32x2',
      Uint32Array.of(11, 22, 654321, 0, 0xffff0000, 0xffffffff)
    );
    const sums = graph.createDataView(source.view.buffer, {
      format: 'uint32x2',
      length: 2,
      byteOffset: 8
    });
    const result = suppressionOutput('released', 'uint32x2', 2);
    graph.add(
      new GPUMinimumCountSuppression({
        values: sums,
        groupRows: input('groups', 'uint32', groupRows).view,
        personIds: input('people', 'uint32', personIds).view,
        parameters: input('parameters', 'uint32', getGPUMinimumCountSuppressionParameters(2).values)
          .view,
        output: result.output
      })
    );
    harness.submit();
    // Even rows share one person. Odd rows alternate two people, including the largest valid ID
    // also used by group zero. The published group sum encodes signed -65536.
    expect(await readUint32(result.values)).toEqual([0, 0, 0xffff0000, 0xffffffff]);
    expect(await readUint32(result.rowStatus)).toEqual([2, 3]);
    expect(await readUint32(result.validity)).toEqual([0, 1]);
    expect(await readUint32(result.complete)).toEqual([1]);
    expect(await readUint32(result.invalidCount)).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

/** Join each contribution to the current producer rank, including after weights change. */
function addFlowHandoff(
  {graph, input, output}: ReturnType<typeof createGraphFixture>,
  flowCapacity: number,
  pairCapacity: number
) {
  const destinationZones = Uint32Array.of(1, 2, 1, 2, 1);
  const flowIds = output('flow-ids', 'uint32', flowCapacity);
  const flowCounts = output('flow-counts', 'uint32', flowCapacity);
  const flowWeights = output('flow-weights', 'float32', flowCapacity);
  const flowOverflow = output('flow-overflow', 'uint32', 1);
  const pairOverflow = output('flow-pair-overflow', 'uint32', 1);
  const sourceStatus = {
    count: output('flow-count', 'uint32', 1).view,
    overflow: flowOverflow.view,
    candidateOverflow: output('flow-candidate-overflow', 'uint32', 1).view,
    pairOverflow: pairOverflow.view
  };
  const weights = input('movement-weights', 'float32', Float32Array.of(1, 1, 1, 1, 1));
  graph.add(
    new GPUFlowAggregation({
      zones: {kind: 'ids', zoneCount: 3},
      originZoneIds: input('origin-zones', 'uint32', new Uint32Array(5)).view,
      destinationZoneIds: input('destination-zones', 'uint32', destinationZones).view,
      weights: weights.view,
      pairCapacity,
      output: {
        ids: flowIds.view,
        flowCounts: flowCounts.view,
        flowWeights: flowWeights.view,
        status: sourceStatus
      }
    })
  );
  const rankIndex = new GPUHashIndex({
    id: 'current-flow-ranks',
    keys: flowIds.view,
    tableKeys: output('rank-index-keys', 'uint32', 8).view,
    tableValues: output('rank-index-values', 'uint32', 8).view,
    statistics: output('rank-index-status', 'uint32', GPU_HASH_INDEX_STATISTICS_LENGTH).view
  });
  graph.add(rankIndex);
  const groupRows = output('group-rows', 'uint32', 5).view;
  const mask = output('retained-pair-mask', 'uint32', 5).view;
  // In this fixture origin is always 0, so origin * zoneCount + destination is destination.
  graph.add(
    new GPUHashIndexQuery({
      id: 'look-up-current-flow-ranks',
      index: rankIndex,
      keys: input('contribution-pair-ids', 'uint32', destinationZones).view,
      values: groupRows,
      found: mask,
      probes: output('rank-lookup-probes', 'uint32', 5).view,
      statistics: output('rank-lookup-status', 'uint32', GPU_HASH_QUERY_STATISTICS_LENGTH).view
    })
  );
  return {
    flowIds,
    flowCounts,
    flowWeights,
    flowOverflow,
    pairOverflow,
    sourceStatus,
    weights,
    groupRows,
    mask,
    rankIndex
  };
}

it('keeps the released pair on the same polygon through a weight-driven rank swap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createGraphFixture(device);
  try {
    const {graph, input, output, suppressionOutput} = harness;
    const flow = addFlowHandoff(harness, 2, 8);
    const policy = input(
      'threshold',
      'uint32',
      getGPUMinimumCountSuppressionParameters(2).values
    ).view;
    const common = {
      groupRows: flow.groupRows,
      mask: flow.mask,
      personIds: input('person-ids', 'uint32', Uint32Array.of(42, 8, 42, 9, 42)).view,
      sourceStatus: flow.sourceStatus,
      parameters: policy
    };
    const publicWeights = suppressionOutput('public-weights', 'float32', 2);
    const publicCounts = suppressionOutput('public-counts', 'uint32', 2);
    graph.add(
      new GPUMinimumCountSuppression({
        ...common,
        id: 'release-weights',
        values: flow.flowWeights.view,
        output: publicWeights.output
      })
    );
    graph.add(
      new GPUMinimumCountSuppression({
        ...common,
        id: 'release-counts',
        values: flow.flowCounts.view,
        output: publicCounts.output
      })
    );
    // Polygon rows are stable by pair ID. Look up their current flow ranks to gather the weights.
    const polygonRanks = output('polygon-flow-ranks', 'uint32', 2);
    graph.add(
      new GPUHashIndexQuery({
        id: 'look-up-polygon-flow-ranks',
        index: flow.rankIndex,
        keys: input('polygon-pair-ids', 'uint32', Uint32Array.of(1, 2)).view,
        values: polygonRanks.view,
        found: output('polygon-pairs-found', 'uint32', 2).view,
        probes: output('polygon-rank-probes', 'uint32', 2).view,
        statistics: output('polygon-rank-lookup-status', 'uint32', GPU_HASH_QUERY_STATISTICS_LENGTH)
          .view
      })
    );
    const polygonWeights = output('polygon-weights', 'float32', 2);
    graph.add(
      new GPUGather({
        id: 'gather-released-weights-by-polygon',
        source: publicWeights.output.values,
        indices: polygonRanks.view,
        output: polygonWeights.view
      })
    );
    const dotCount = output('dot-count', 'uint32', 1);
    const dotIds = output('dot-ids', 'uint32', 32);
    const dotPositions = output('dot-positions', 'float32x2', 32);
    const slotCounts = output('slot-counts', 'uint32', 2);
    graph.add(
      new GPUDotDensity({
        positions: input(
          'polygon-positions',
          'float32x2',
          Float32Array.of(0, 0, 2, 0, 0, 2, 0, 0, 10, 0, 12, 0, 10, 2, 10, 0)
        ).view,
        featureOffsets: input('feature-offsets', 'uint32', Uint32Array.of(0, 1, 2)).view,
        polygonOffsets: input('polygon-offsets', 'uint32', Uint32Array.of(0, 1, 2)).view,
        ringOffsets: input('ring-offsets', 'uint32', Uint32Array.of(0, 4, 8)).view,
        parameters: input('dot-parameters', 'uint32', getGPUDotDensityParameterValues({seed: 9}))
          .view,
        values: polygonWeights.view,
        output: {
          positions: dotPositions.view,
          slotCounts: slotCounts.view,
          dots: {
            ids: dotIds.view,
            status: {count: dotCount.view, overflow: output('dot-overflow', 'uint32', 1).view}
          }
        }
      })
    );
    async function expectRelease(rank: number, pairIds: number[], weight: number) {
      harness.submit();
      const rankedIds = await readUint32(flow.flowIds.buffer);
      const validity = await readUint32(publicWeights.validity);
      expect(rankedIds).toEqual(pairIds);
      expect(rankedIds.filter((_, row) => validity[row] === 1)).toEqual([2]);
      expect(await readUint32(flow.flowCounts.buffer)).toEqual(rank === 1 ? [3, 2] : [2, 3]);
      expect(await readUint32(publicCounts.values)).toEqual(rank === 1 ? [0, 2] : [2, 0]);
      expect(await readFloat32(publicWeights.values)).toEqual(
        rank === 1 ? [0, weight] : [weight, 0]
      );
      expect(await readUint32(publicWeights.rowStatus)).toEqual(rank === 1 ? [2, 3] : [3, 2]);
      expect(await readFloat32(polygonWeights.buffer)).toEqual([0, weight]);
      expect(await readUint32(slotCounts.buffer)).toEqual([0, weight]);
      expect(await readUint32(dotCount.buffer)).toEqual([weight]);
      expect(await readUint32(dotIds.buffer, weight)).toEqual(new Array<number>(weight).fill(1));
      const positions = await readFloat32(dotPositions.buffer, 2 * weight);
      expect(positions.every(Number.isFinite)).toBe(true);
      for (let dot = 0; dot < weight; dot++) {
        const positionX = positions[2 * dot];
        const positionY = positions[2 * dot + 1];
        expect(positionX).toBeGreaterThanOrEqual(10 - 1e-5);
        expect(positionY).toBeGreaterThanOrEqual(-1e-5);
        expect(positionX + positionY).toBeLessThanOrEqual(12 + 1e-5);
      }
    }
    await expectRelease(1, [1, 2], 2);
    flow.weights.buffer.write(Float32Array.of(1, 10, 1, 10, 1));
    await expectRelease(0, [2, 1], 20);
  } finally {
    harness.destroy();
  }
});

it.each([
  {
    caseName: 'exact retained top-K row',
    pairCapacity: 8,
    truncated: 1,
    pairLoss: 0,
    released: true
  },
  {caseName: 'pair-table loss', pairCapacity: 1, truncated: 0, pairLoss: 1, released: false}
])('applies the retained-row policy to $caseName', async ({
  pairCapacity,
  truncated,
  pairLoss,
  released
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createGraphFixture(device);
  try {
    const {graph, input, suppressionOutput} = harness;
    const flow = addFlowHandoff(harness, 1, pairCapacity);
    const result = suppressionOutput('released', 'float32', 1);
    graph.add(
      new GPUMinimumCountSuppression({
        values: flow.flowWeights.view,
        groupRows: flow.groupRows,
        mask: flow.mask,
        // Either pair meets the threshold, including whichever pair survives a lossy table.
        personIds: input('people', 'uint32', Uint32Array.of(41, 8, 42, 9, 43)).view,
        parameters: input('threshold', 'uint32', Uint32Array.of(2)).view,
        sourceStatus: flow.sourceStatus,
        sourceOverflowPolicy: 'retain-exact-rows',
        output: result.output
      })
    );
    harness.submit();
    expect(await readUint32(flow.flowOverflow.buffer)).toEqual([truncated]);
    expect(await readUint32(flow.pairOverflow.buffer)).toEqual([pairLoss]);
    if (released) expect(await readUint32(flow.flowIds.buffer)).toEqual([1]);
    expect(await readFloat32(result.values)).toEqual([released ? 3 : 0]);
    expect(await readUint32(result.rowStatus)).toEqual([released ? 3 : 1]);
    expect(await readUint32(result.validity)).toEqual([Number(released)]);
    expect(await readUint32(result.complete)).toEqual([0]);
    expect(await readUint32(result.overflow)).toEqual([truncated]);
    expect(await readUint32(result.invalidCount)).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

it('suppresses a live group with zero contribution rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createGraphFixture(device);
  try {
    const {graph, input, suppressionOutput} = harness;
    const result = suppressionOutput('released', 'uint32', 1);
    graph.add(
      new GPUMinimumCountSuppression({
        values: input('values', 'uint32', Uint32Array.of(123)).view,
        groupRows: input('groups', 'uint32', new Uint32Array()).view,
        personIds: input('people', 'uint32', new Uint32Array()).view,
        parameters: input('threshold', 'uint32', Uint32Array.of(1)).view,
        output: result.output
      })
    );
    harness.submit();
    expect(await readUint32(result.values)).toEqual([0]);
    expect(await readUint32(result.rowStatus)).toEqual([2]);
    expect(await readUint32(result.validity)).toEqual([0]);
    expect(await readUint32(result.complete)).toEqual([1]);
    expect(await readUint32(result.invalidCount)).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

it('writes status when no group rows can be addressed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createGraphFixture(device);
  try {
    const {graph, input, suppressionOutput} = harness;
    const result = suppressionOutput('released', 'uint32', 0);
    graph.add(
      new GPUMinimumCountSuppression({
        values: input('values', 'uint32', new Uint32Array()).view,
        groupRows: input('groups', 'uint32', Uint32Array.of(0)).view,
        personIds: input('people', 'uint32', Uint32Array.of(5)).view,
        parameters: input('threshold', 'uint32', Uint32Array.of(1)).view,
        output: result.output
      })
    );
    harness.submit();
    expect(await readUint32(result.complete)).toEqual([0]);
    expect(await readUint32(result.invalidCount)).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('uses the occupied prefix of a cell table and retains an eligible negative fixed-point sum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createGraphFixture(device);
  try {
    const {graph, input, output, suppressionOutput} = harness;
    const sums = output('cell-fixed-point-sums', 'uint32x2', 3);
    const sourceStatus = {
      count: output('cell-count', 'uint32', 1).view,
      overflow: output('cell-overflow', 'uint32', 1).view,
      candidateOverflow: output('cell-candidate-overflow', 'uint32', 1).view,
      sumOverflow: output('cell-sum-overflow', 'uint32', 1).view
    };
    // At resolution 1 the occupied northwest cell precedes the occupied northeast cell.
    graph.add(
      new GPUCellAggregation({
        family: 'quadbin',
        resolution: 1,
        positions: input(
          'positions',
          'float32x2',
          Float32Array.of(-10, 10, 10, 10, -10, 10, 10, 10, -10, 10)
        ).view,
        values: input('cell-observations', 'float32', Float32Array.of(1, -1, 1, 0, 1)).view,
        output: {
          cells: output('cell-keys', 'uint32x2', 3).view,
          rowCount: output('cell-row-counts', 'uint32', 3).view,
          fixedPointSum: sums.view,
          status: sourceStatus
        }
      })
    );
    const result = suppressionOutput('released', 'uint32x2', 3);
    graph.add(
      new GPUMinimumCountSuppression({
        values: sums.view,
        groupRows: input('group-rows', 'uint32', Uint32Array.of(0, 1, 0, 1, 0)).view,
        personIds: input('people', 'uint32', Uint32Array.of(42, 8, 42, 9, 42)).view,
        sourceStatus,
        parameters: input('threshold', 'uint32', getGPUMinimumCountSuppressionParameters(2).values)
          .view,
        output: result.output
      })
    );
    harness.submit();
    expect(await readUint32(sums.buffer)).toEqual([3 * 65536, 0, 0xffff0000, 0xffffffff, 0, 0]);
    expect(await readUint32(result.values)).toEqual([0, 0, 0xffff0000, 0xffffffff, 0, 0]);
    expect(await readUint32(result.rowStatus)).toEqual([2, 3, 0]);
    expect(await readUint32(result.validity)).toEqual([0, 1, 0]);
    expect(await readUint32(result.complete)).toEqual([1]);
  } finally {
    harness.destroy();
  }
});
