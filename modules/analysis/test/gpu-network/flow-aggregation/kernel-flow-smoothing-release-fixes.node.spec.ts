// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {GPUKernelFlowSmoothing} from '../../../src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing';
import {
  GPUMapMatchedEdgeVolumes,
  type GPUMapMatchedEdgeVolumesProps
} from '../../../src/gpu-network/flow-aggregation/gpu-map-matched-edge-volumes';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';

it('requires one combined loss word for a matched transition table', () => {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  const {input, output} = context;
  const status = {count: output('count', 'uint32'), overflow: output('overflow', 'uint32')};
  const edges = input('edges', 'uint32', [0, 1]);
  const counts = input('counts', 'uint32', [2]);
  const edgeVolumes = output('volumes', 'uint32', 2);
  const traversalLoss = output('traversal-loss', 'uint32');
  const ids = output('ids', 'uint32');
  const createContributor = (
    transitionStatus: NonNullable<GPUMapMatchedEdgeVolumesProps['output']['transitions']>['status']
  ) =>
    new GPUMapMatchedEdgeVolumes({
      traversedEdges: {
        edges,
        counts,
        completeness: 'known-complete'
      },
      trackCount: 1,
      traversedEdgeCapacity: 2,
      edgeCount: 2,
      transitionPairCapacity: 4,
      output: {
        edgeVolumes,
        status: {candidateOverflow: traversalLoss},
        transitions: {ids, status: transitionStatus}
      }
    });
  try {
    expect(() => createContributor(status as never)).toThrow(
      /map-matched-edge-volumes output.transitions.status.candidateOverflow/
    );
    expect(() =>
      createContributor({...status, candidateOverflow: output('wide-loss', 'uint32', 2)})
    ).toThrow(/output.transitions.status.candidateOverflow must have 1 rows/);
    const candidateOverflow = output('candidate-overflow', 'uint32');
    const inheritedStatus: typeof status & {candidateOverflow: typeof candidateOverflow} =
      Object.assign(
        Object.create({
          get candidateOverflow() {
            return candidateOverflow;
          }
        }),
        status
      );
    const contributor = createContributor(inheritedStatus);
    expect(contributor.props.output.transitions?.status.candidateOverflow).toBe(candidateOverflow);
    expect(
      getParsedKernelSources(contributor.getCommandNodes(context.graph)).get(
        'map-matched-edge-volumes-publish-transition-loss'
      )
    ).toContain('transitionLoss[transitionLossOffset] = u32(lost)');
  } finally {
    context.destroy();
    device.destroy();
  }
});

it.each([
  'count',
  'overflow',
  'candidateOverflow',
  'pairOverflow',
  'complete'
] as const)('rejects a multi-row producer %s and keeps standalone count first-word behavior', field => {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  const {input, output} = context;
  try {
    const wide = input('wide', 'uint32', [1, 99]);
    const pairColumns = {
      kind: 'pairs' as const,
      originZoneIds: input('origin', 'uint32', [0]),
      destinationZoneIds: input('destination', 'uint32', [1]),
      weights: input('weights', 'float32', [2])
    };
    const props = {
      positions: input('positions', 'float32x2', [0, 0, 1, 0]),
      locationWeights: input('locations', 'float32', [1, 1]),
      parameters: input('parameters', 'float32', [0, 0.5, 0, 0]),
      output: {smoothed: output('smoothed', 'float32', 4)}
    };
    const status = {
      count: input('count', 'uint32', [1]),
      overflow: input('overflow', 'uint32', [0])
    };
    expect(
      () =>
        new GPUKernelFlowSmoothing({
          ...props,
          flows: {...pairColumns, status: {...status, [field]: wide}}
        })
    ).toThrow(`flows.status.${field} must have 1 rows`);
    expect(
      () =>
        new GPUKernelFlowSmoothing({
          ...props,
          flows: {...pairColumns, count: wide, completeness: 'known-complete'}
        })
    ).not.toThrow();
  } finally {
    context.destroy();
    device.destroy();
  }
});

it('captures an inherited producer certificate and includes its view in alias checks', () => {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  const {graph, input, output} = context;
  try {
    const inputComplete = input('input-complete', 'uint32', [1]);
    const replacement = input('replacement', 'uint32', [0]);
    const status = {
      count: input('count', 'uint32', [1]),
      overflow: input('overflow', 'uint32', [0]),
      candidateOverflow: input('loss', 'uint32', [0])
    };
    const inheritedStatus: typeof status & {complete: typeof inputComplete} = Object.assign(
      Object.create({complete: inputComplete}),
      status
    );
    const props = {
      positions: input('positions', 'float32x2', [0, 0, 1, 0]),
      locationWeights: input('locations', 'float32', [1, 1]),
      parameters: input('parameters', 'float32', [0, 0.5, 0, 0]),
      flows: {
        kind: 'pairs' as const,
        originZoneIds: input('origin', 'uint32', [0]),
        destinationZoneIds: input('destination', 'uint32', [1]),
        weights: input('weights', 'float32', [2]),
        status: inheritedStatus
      },
      output: {smoothed: output('smoothed', 'float32', 4)}
    };
    expect(
      () =>
        new GPUKernelFlowSmoothing({
          ...props,
          output: {...props.output, status: {complete: inputComplete}}
        })
    ).toThrow(/outputs must not share buffers with inputs/);
    const contributor = new GPUKernelFlowSmoothing(props);
    inheritedStatus.complete = replacement;
    expect(
      contributor.props.flows.kind === 'pairs' && contributor.props.flows.status?.complete
    ).toBe(inputComplete);
    const source = getParsedKernelSources(contributor.getCommandNodes(graph)).get(
      'kernel-flow-smoothing-completeness'
    );
    expect(source).toContain('inputComplete[inputCompleteOffset] != 0u');
  } finally {
    context.destroy();
    device.destroy();
  }
});

function executeKernel(
  source: string,
  invocationCount: number,
  values: Record<string, Float32Array | Uint32Array>
) {
  const executable = source
    .replace(/^\s*_ = .*;$/gm, '')
    // The Node interpreter does not evaluate hexadecimal float literals.
    .replace(/0x1(\.fffffe)?p(-?\d+)/g, (_, fraction, exponent) =>
      String((fraction ? 2 - 2 ** -23 : 1) * 2 ** Number(exponent))
    )
    .replace(
      'override INVOCATION_COUNT: u32;',
      `const INVOCATION_COUNT: u32 = ${invocationCount}u;`
    )
    .replace('override WGSL_KERNEL_DISPATCH_X: u32;', 'const WGSL_KERNEL_DISPATCH_X: u32 = 1u;')
    .replace('override WGSL_KERNEL_DISPATCH_Y: u32;', 'const WGSL_KERNEL_DISPATCH_Y: u32 = 1u;')
    .replace(/@workgroup_size\(\d+\)/, '@workgroup_size(1)')
    .replace(/workgroupIndex \* \d+u \+ localInvocationIndex/, 'workgroupIndex');
  const bindings: Record<number, Float32Array | Uint32Array> = {};
  for (const match of executable.matchAll(/@binding\((\d+)\)\s+var<storage,\s*\w+>\s+(\w+)/g)) {
    bindings[Number(match[1])] = values[match[2]] ?? new Uint32Array(4096);
  }
  new WgslExec(new WgslParser().parse(executable)).dispatchWorkgroups(
    'main',
    [invocationCount, 1, 1],
    {0: bindings}
  );
}

function executeWeightedMeans(
  matrix: Float32Array,
  kernelWeights: Float32Array,
  positions: number[],
  invocationCount = matrix.length
) {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  const {graph, input, output} = context;
  const zoneCount = positions.length / 2;
  const rowSmoothed = new Float32Array(matrix.length);
  const smoothed = new Float32Array(matrix.length);
  try {
    const nodes = new GPUKernelFlowSmoothing({
      positions: input('positions', 'float32x2', positions),
      locationWeights: input('locations', 'float32', Array(zoneCount).fill(1)),
      parameters: input('parameters', 'float32', [zoneCount, 0.5, 0, 0]),
      flows: {kind: 'matrix', matrix: input('matrix', 'float32', Array.from(matrix))},
      output: {smoothed: output('smoothed', 'float32', matrix.length)}
    }).getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    executeKernel(sources.get('kernel-flow-smoothing-rows')!, invocationCount, {
      kernelWeights,
      matrix,
      rowSmoothed
    });
    executeKernel(sources.get('kernel-flow-smoothing-columns')!, invocationCount, {
      kernelWeights,
      rowSmoothed,
      smoothed
    });
    return {
      rowWords: Array.from(new Uint32Array(rowSmoothed.buffer, 0, invocationCount)),
      columnWords: Array.from(new Uint32Array(smoothed.buffer, 0, invocationCount))
    };
  } finally {
    context.destroy();
    device.destroy();
  }
}

it('preserves ordinary float32 output words in both weighted means', () => {
  const matrix = Float32Array.of(123.25, 0, -1.25, 7.5, 1 / 3, 33.25, 1 / 64, 5 / 7, 42.5);
  const kernelWeights = Float32Array.of(1, 0.5, 0, 0.25, 1, 0.125, 0, 0.5, 1);
  const {rowWords, columnWords} = executeWeightedMeans(matrix, kernelWeights, [0, 0, 1, 0, 2, 0]);
  // Both bed78b077 and the pre-fix shader produce these words.
  expect(rowWords).toEqual([
    0x42a95555, 0x3de38e39, 0x41240000, 0x41deeba3, 0x3e9d5e33, 0x41de8ba3, 0x4020aaab, 0x3f165966,
    0x421daaab
  ]);
  expect(columnWords).toEqual([
    0x4261ed09, 0x418340a5, 0x40dbda13, 0x41956eea, 0x40fa33e3, 0x41952eea, 0x3fef47cb, 0x408ef0db,
    0x41d3c9d3
  ]);
});

it('preserves the reference weighted-mean words at the 1,024-zone route boundary', () => {
  const zoneCount = 1024;
  const matrix = new Float32Array(zoneCount ** 2);
  matrix.set([8, -2]);
  matrix.set([2, 10], zoneCount);
  const kernelWeights = new Float32Array(matrix.length);
  kernelWeights.set([1, 0.5]);
  kernelWeights[zoneCount + 1] = 1;
  // The incumbent first pass produces (8 + 2/2)/1.5 and (-2 + 10/2)/1.5.
  // The next pass makes them (6 + 2/2)/1.5 and 2. Only those two shader lanes need execution.
  const {rowWords, columnWords} = executeWeightedMeans(
    matrix,
    kernelWeights,
    Array<number>(2 * zoneCount).fill(0),
    2
  );
  expect(rowWords).toEqual([0x40c00000, 0x40000000]);
  expect(columnWords).toEqual([0x40955555, 0x40000000]);
});

const LARGE_FLOW = 2 ** 127;

it.each([
  {scenario: 'same-sign overflow', rows: [LARGE_FLOW, LARGE_FLOW], word: 0x7f000000},
  {
    scenario: 'cancellation without overflow',
    rows: [LARGE_FLOW, -LARGE_FLOW, 3 * (1 + 2 ** -13) * 2 ** -126],
    word: 0x00800400
  },
  {
    scenario: 'cancellation after scaling',
    rows: [LARGE_FLOW, LARGE_FLOW, -LARGE_FLOW, -LARGE_FLOW, 5 * (1 + 2 ** -13) * 2 ** -126],
    word: 0x00800400
  }
])('keeps both weighted means accurate with $scenario', ({rows, word}) => {
  const zoneCount = rows.length;
  const matrix = Float32Array.from(rows.flatMap(value => Array(zoneCount).fill(value)));
  const kernelWeights = new Float32Array(matrix.length).fill(1);
  const {rowWords, columnWords} = executeWeightedMeans(
    matrix,
    kernelWeights,
    Array(zoneCount * 2).fill(0)
  );
  const expected = Array(matrix.length).fill(word);
  expect({rowWords, columnWords}).toEqual({rowWords: expected, columnWords: expected});
});

it('compares cumulative neighborhood weights exactly on either side of a rounded threshold', () => {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  const {graph, input, output} = context;
  const positions = Float32Array.of(0, 0, 1, 0, 2, 0, 3, 0);
  const parameters = Float32Array.of(2 ** 24 + 2, 0.5, 0, 0);
  try {
    const nodes = new GPUKernelFlowSmoothing({
      positions: input('positions', 'float32x2', Array.from(positions)),
      locationWeights: input('locations', 'float32', [0, 0, 0, 0]),
      parameters: input('parameters', 'float32', Array.from(parameters)),
      flows: {kind: 'matrix', matrix: input('matrix', 'float32', Array(16).fill(0))},
      output: {smoothed: output('smoothed', 'float32', 16), radii: output('radii', 'float32', 4)}
    }).getCommandNodes(graph);
    const source = getParsedKernelSources(nodes).get('kernel-flow-smoothing-radii')!;
    for (const secondWeight of [1, 1.5]) {
      const locationWeights = Float32Array.of(2 ** 24, secondWeight, 1, 4);
      const radii = new Float32Array(4);
      executeKernel(source, radii.length, {
        positions,
        parameters: new Uint32Array(parameters.buffer),
        locationWeights: new Uint32Array(locationWeights.buffer),
        radii
      });
      expect(Array.from(radii)).toEqual([2, 1, 2, 3]);
    }
  } finally {
    context.destroy();
    device.destroy();
  }
});
