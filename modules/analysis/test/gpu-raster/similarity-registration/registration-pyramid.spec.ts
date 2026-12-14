// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  REGISTRATION_PYRAMID_FINITE_WGSL,
  REGISTRATION_PYRAMID_GRADIENT_WGSL
} from '../../../src/raster-analysis/similarity-registration/registration-pyramid-kernels';
import {
  createRegistrationPyramidLevel,
  type RegistrationPyramidLevel
} from '../../../src/raster-analysis/similarity-registration/registration-pyramid-nodes';
import {
  SIMILARITY_MOMENT_COUNT,
  SIMILARITY_REFINE_WGSL,
  SIMILARITY_REFINEMENT_STATE_COUNT,
  getSimilarityRefineBody
} from '../../../src/raster-analysis/similarity-registration/similarity-pyramid-refinement-kernels';
import {
  createSimilarityRefinementStatusNode,
  refineSimilarityPyramidLevel
} from '../../../src/raster-analysis/similarity-registration/similarity-pyramid-refinement-nodes';
import {getGPURasterSimilarityRegistrationParameterValues} from '../../../src/raster-analysis/similarity-registration/similarity-registration-parameters';
import {resolvePeriodicSimilarityShift} from '../../../src/raster-analysis/similarity-registration/similarity-shift-resolution';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  decimateGaussianOnCPU,
  gradientOnCPU,
  makePyramidFixture,
  makePyramidRegistrationPair,
  PYRAMID_REGISTRATION_SIZE,
  PYRAMID_REGISTRATION_TRUTH,
  type PyramidImage
} from './registration-pyramid-reference';

it('matches both Gaussian levels and the shared gradient on an odd masked grid', async () => {
  const availableDevice = await getWebGPUTestDevice();
  requireTestDevice(availableDevice);
  const device = availableDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = makePyramidFixture();
  const other = {...input, values: Float32Array.from(input.values, (_, index) => (index % 7) - 5)};
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function band(id: string, values: Float32Array) {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {
      id,
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, id, buffer, 'float32', values.length)
      }
    } as const;
  }

  function output(id: string, length: number) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, 'float32', length)};
  }

  function observe(id: string, source: GraphDataView<'float32'>) {
    const result = output(id, source.length);
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${id}-copy`,
        operation: 'registration-pyramid-spec',
        invocationCount: source.length,
        bindings: [binding('source', source), binding('result', result.view, 'read_write')],
        body: 'result[resultOffset + index] = source[sourceOffset + index];'
      })
    );
    return result;
  }

  try {
    let finer: RegistrationPyramidLevel = {
      width: input.width,
      height: input.height,
      cellCount: input.values.length,
      reference: band('reference', input.values),
      moving: band('moving', other.values)
    };
    let expectedReference = input;
    let expectedMoving: PyramidImage = other;
    const reads: {buffer: Buffer; expected: Float32Array}[] = [];
    for (const [levelIndex, [width, height]] of [
      [5, 4],
      [3, 2]
    ].entries()) {
      const {level, nodes} = createRegistrationPyramidLevel(
        graph,
        `level-${levelIndex}`,
        'registration-pyramid-spec',
        finer,
        {width, height, cellCount: width * height}
      );
      for (const node of nodes) graph.add(node);
      const publishedReference = observe(`reference-${levelIndex}`, level.reference.storage.values);
      const publishedMoving = observe(`moving-${levelIndex}`, level.moving.storage.values);
      expectedReference = decimateGaussianOnCPU(expectedReference, width, height);
      expectedMoving = decimateGaussianOnCPU(expectedMoving, width, height);
      reads.push(
        {buffer: publishedReference.buffer, expected: expectedReference.values},
        {buffer: publishedMoving.buffer, expected: expectedMoving.values}
      );
      if (levelIndex === 0) {
        const gradient = output('gradient', 2 * width * height);
        graph.add(
          createWGSLKernelNode(graph, {
            id: 'compute-gradient',
            operation: 'registration-pyramid-spec',
            invocationCount: width * height,
            bindings: [
              binding('source', level.reference.storage.values),
              binding('gradient', gradient.view, 'read_write')
            ],
            declarations:
              REGISTRATION_PYRAMID_FINITE_WGSL +
              REGISTRATION_PYRAMID_GRADIENT_WGSL +
              `
fn readGradientCell(position: vec2<i32>) -> f32 {
  return source[sourceOffset + u32(position.y) * ${width}u + u32(position.x)];
}
`,
            body: `
let position = vec2<i32>(i32(index % ${width}u), i32(index / ${width}u));
let stencil = getRegistrationGradientStencil(position, vec2<i32>(${width}, ${height}));
var value = vec2<f32>(missingValue());
if (isFiniteValue(source[sourceOffset + index]) && isRegistrationGradientValid(stencil)) {
  value = getRegistrationGradient(stencil, 1.0);
}
gradient[gradientOffset + 2u * index] = value.x;
gradient[gradientOffset + 2u * index + 1u] = value.y;
`
          })
        );
        reads.push({buffer: gradient.buffer, expected: gradientOnCPU(expectedReference)});
      }
      finer = level;
    }

    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    for (const {buffer, expected} of reads) {
      const actual = await readFloat32(buffer, expected.length);
      for (const [index, value] of expected.entries()) {
        if (Number.isNaN(value)) expect(actual[index]).toBeNaN();
        else expect(Math.abs(actual[index] - value)).toBeLessThan(2e-5);
      }
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

it('scores both composed 128-column shift representatives and rejects their tie', {
  timeout: 60_000
}, async () => {
  const availableDevice = await getWebGPUTestDevice();
  requireTestDevice(availableDevice);
  const device = availableDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const width = 128;
  const height = 32;
  const count = width * height;
  const moving = Float32Array.from(
    {length: count},
    (_, index) => (((index * 47 + (index % 13) * 7) % 101) - 50) / 64
  );
  const wrapped = Float32Array.from(moving, (_, index) => {
    const sourceColumn = ((index % width) + 80) % width;
    return moving[Math.floor(index / width) * width + sourceColumn];
  });
  const negativeRepresentativeWins = wrapped.map((value, index) =>
    index % width < 48 ? value : -value
  );
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function input<Format extends 'float32' | 'float32x2'>(
    id: string,
    values: Float32Array,
    format: Format
  ) {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    const rows = format === 'float32x2' ? values.length / 2 : values.length;
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, rows)};
  }

  try {
    const reference = input('reference', negativeRepresentativeWins, 'float32');
    const nodes: GPUCommandNode[] = [];
    const resolved = resolvePeriodicSimilarityShift(graph, nodes, {
      id: 'seeded-wrap',
      width,
      height,
      reference: reference.view,
      moving: input('moving', moving, 'float32').view,
      phase: {
        shift: input('phase-shift', Float32Array.of(-1, 0), 'float32x2').view,
        peak: input('phase-peak', Float32Array.of(0.75), 'float32').view
      },
      parameters: input('parameters', Float32Array.of(0.12, 0.2, 0.25), 'float32').view,
      polar: input('seed', Float32Array.of(1, 0, 49, 0), 'float32').view,
      seedMultiplier: 1
    });
    for (const node of nodes) graph.add(node);
    const result = createOutputBuffer(device, 4);
    buffers.push(result);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'publish-wrap',
        operation: 'registration-pyramid-spec',
        invocationCount: 4,
        bindings: [
          binding('resolved', resolved),
          binding('result', importGraphBuffer(graph, 'result', result, 'float32', 4), 'read_write')
        ],
        body: 'result[resultOffset + index] = resolved[resolvedOffset + index];'
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readFloat32(result, 4)).toEqual([-80, 0, 0.75, 48 * height]);
    reference.buffer.write(wrapped);
    submitGraph(device, compiled, undefined);
    expect(await readFloat32(result, 4)).toEqual([NaN, NaN, NaN, 0]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

it('classifies converged, budget-limited, and singular normal systems on replay', async () => {
  const availableDevice = await getWebGPUTestDevice();
  requireTestDevice(availableDevice);
  const device = availableDevice;
  const graph = new GPUCommandGraph(device);
  // The lower triangle of the identity is its own Cholesky factor. A zero right-hand
  // side converges; a column RHS of 2 on the last round is damped to 1.5 and exhausts.
  const identity = new Float32Array(SIMILARITY_MOMENT_COUNT);
  for (const diagonal of [0, 2, 5, 9, 14, 20]) identity[diagonal] = 1;
  identity[27] = 1024;
  const state = createInputBuffer(device, Float32Array.of(1, 0, 0, 0, 1, 0, 1, 0));
  const totals = createInputBuffer(device, identity);
  const parameters = createInputBuffer(device, getGPURasterSimilarityRegistrationParameterValues());
  const published = createOutputBuffer(device, 3);
  const validity = createInputBuffer(device, Uint32Array.of(1));
  const converged = createOutputBuffer(device, 1);
  const iterationLimitReached = createOutputBuffer(device, 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const stateView = importGraphBuffer(
      graph,
      'state',
      state,
      'float32',
      SIMILARITY_REFINEMENT_STATE_COUNT
    );
    const gate = createWGSLDispatchGate(graph, {
      id: 'dispatch',
      operation: 'registration-pyramid-spec',
      shapes: [[1]]
    });
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'solve-last-round',
        operation: 'registration-pyramid-spec',
        invocationCount: 1,
        bindings: [
          binding('state', stateView, 'read_write'),
          binding('totals', importGraphBuffer(graph, 'totals', totals, 'float32', identity.length)),
          binding('parameters', importGraphBuffer(graph, 'parameters', parameters, 'float32', 3)),
          gate.binding
        ],
        declarations: SIMILARITY_REFINE_WGSL,
        constants: {PIXEL_SPACING: 1, CELL_COUNT: 1024, RASTER_RADIUS: 22, LAST_ROUND: 1},
        body: getSimilarityRefineBody(gate.disarmWGSL)
      })
    );
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'publish-solver-test-state',
        operation: 'registration-pyramid-spec',
        invocationCount: 1,
        bindings: [
          binding('state', stateView),
          binding(
            'result',
            importGraphBuffer(graph, 'result', published, 'float32', 3),
            'read_write'
          )
        ],
        body: `
result[resultOffset] = state[stateOffset + 2u];
result[resultOffset + 1u] = state[stateOffset + 6u];
result[resultOffset + 2u] = state[stateOffset + 7u];
`
      })
    );
    graph.add(
      createSimilarityRefinementStatusNode(graph, 'publish-refinement-status', {
        fit: stateView,
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 1),
        converged: importGraphBuffer(graph, 'converged', converged, 'uint32', 1),
        iterationLimitReached: importGraphBuffer(
          graph,
          'iteration-limit',
          iterationLimitReached,
          'uint32',
          1
        )
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readFloat32(published, 3)).toEqual([0, 2, 0]);
    expect(await readUint32(converged, 1)).toEqual([1]);
    expect(await readUint32(iterationLimitReached, 1)).toEqual([0]);
    const exhausted = identity.slice();
    exhausted[21] = 2;
    totals.write(exhausted);
    state.write(Float32Array.of(1, 0, 0, 0, 1, 0, 1, 0));
    submitGraph(device, compiled, undefined);
    expect(await readFloat32(published, 3)).toEqual([1.5, 4, 1]);
    expect(await readUint32(converged, 1)).toEqual([0]);
    expect(await readUint32(iterationLimitReached, 1)).toEqual([1]);
    const singular = identity.slice();
    singular[0] = 0;
    totals.write(singular);
    state.write(Float32Array.of(1, 0, 0, 0, 1, 0, 1, 0));
    submitGraph(device, compiled, undefined);
    expect(await readFloat32(published, 3)).toEqual([0, 3, 0]);
    expect(await readUint32(converged, 1)).toEqual([0]);
    expect(await readUint32(iterationLimitReached, 1)).toEqual([0]);
  } finally {
    compiled?.destroy();
    for (const buffer of [
      state,
      totals,
      parameters,
      published,
      validity,
      converged,
      iterationLimitReached
    ]) {
      buffer.destroy();
    }
  }
});

it('shrinks rotation and scale errors from a deliberately perturbed fine-level seed', {
  timeout: 60_000
}, async () => {
  const availableDevice = await getWebGPUTestDevice();
  requireTestDevice(availableDevice);
  const device = availableDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const {reference, moving} = makePyramidRegistrationPair();
  const [scale, rotation, column, row] = PYRAMID_REGISTRATION_TRUTH;
  const seed = Float32Array.of(scale - 0.06, rotation + 0.08, column + 0.75, row - 0.5);
  const side = PYRAMID_REGISTRATION_SIZE;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function input(id: string, values: Float32Array) {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, id, buffer, 'float32', values.length);
  }
  function band(id: string, values: Float32Array) {
    return {id, format: 'float32', storage: {kind: 'buffer', values: input(id, values)}} as const;
  }

  try {
    const nodes: GPUCommandNode[] = [];
    const fit = refineSimilarityPyramidLevel(
      graph,
      nodes,
      'perturbed-fine-seed',
      {
        width: side,
        height: side,
        cellCount: side * side,
        reference: band('reference', reference),
        moving: band('moving', moving)
      },
      1,
      input('seed', seed),
      input(
        'parameters',
        getGPURasterSimilarityRegistrationParameterValues({minimumOverlapFraction: 0.4})
      )
    );
    for (const node of nodes) graph.add(node);
    const result = createOutputBuffer(device, 4);
    buffers.push(result);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'publish-fine-fit',
        operation: 'registration-pyramid-spec',
        invocationCount: 4,
        bindings: [
          binding('fit', fit),
          binding(
            'result',
            importGraphBuffer(graph, 'fit-result', result, 'float32', 4),
            'read_write'
          )
        ],
        body: 'result[resultOffset + index] = fit[fitOffset + index];'
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const refined = await readFloat32(result, 4);
    expect(Math.abs(refined[0] - scale)).toBeLessThan(0.5 * Math.abs(seed[0] - scale));
    expect(Math.abs(refined[1] - rotation)).toBeLessThan(0.5 * Math.abs(seed[1] - rotation));
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
