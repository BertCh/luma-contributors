// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPURasterSkeleton} from '../../../src/raster-analysis/gpu-raster-skeleton';
import {
  getGPUPhysarumNetworkParameterValues,
  getGPUPhysarumNetworkUint32ParameterValues,
  GPUPhysarumNetwork
} from '../../../src/raster-analysis/physarum-network/index';
import {GPURasterSkeletonNetwork} from '../../../src/raster-analysis/skeleton-network/gpu-raster-skeleton-network';
import {getGPURasterSkeletonNetworkParameterValues} from '../../../src/raster-analysis/skeleton-network/skeleton-network-parameters';
import {
  addPhysarumTrailNetworkRecipe,
  type GPUPhysarumTrailNetworkRecipeResult
} from '../../../src/raster-analysis/skeleton-network/physarum-trail-network/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  BRANCH_AND_LOOP_CELLS,
  classifyTrailOnCPU,
  makeContractedTrailFixture,
  makePhysarumTrailFixture,
  tracePhysarumTrailFixtureOnCPU,
  TRAIL_GRID,
  TRAIL_LOCAL_ORIGIN,
  TRAIL_THRESHOLD
} from './physarum-trail-network-oracle';
import {makeTrailNetworkOutput, type TrailTestFormat} from './physarum-trail-network-test-utils';
import {traceSkeletonOnCPU} from './skeleton-network-oracle';

function createHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  const parameterBuffers: GPUParameterBuffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function allocate<Format extends TrailTestFormat>(
    name: string,
    format: Format,
    values: ArrayLike<number>
  ) {
    const data = format.startsWith('uint32') ? Uint32Array.from(values) : Float32Array.from(values);
    const buffer = device.createBuffer({
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.set(name, buffer);
    return {
      buffer,
      view: importGraphBuffer(
        graph,
        name,
        buffer,
        format,
        values.length / (format.endsWith('x2') ? 2 : 1)
      )
    };
  }

  return {
    graph,
    allocate,
    networkOutput(prefix: string, edgeCapacity?: number) {
      return makeTrailNetworkOutput((name, format, length) => {
        const wordCount = length * (format.endsWith('x2') ? 2 : 1);
        return allocate(`${prefix}${name}`, format, new Array<number>(wordCount).fill(12345)).view;
      }, edgeCapacity);
    },
    parameters() {
      const buffer = new GPUParameterBuffer(device, {
        id: 'trail-affine',
        format: 'float32',
        length: 10
      });
      parameterBuffers.push(buffer);
      return buffer;
    },
    names(prefix: string) {
      return [...buffers.keys()].filter(name => name.startsWith(prefix));
    },
    readWords(name: string) {
      return readUint32(buffers.get(name)!);
    },
    readFloats(name: string) {
      return readFloat32(buffers.get(name)!);
    },
    submit() {
      compiled ??= graph.compile();
      return submitGraph(device, compiled).stats.nodeCount;
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers.values()) buffer.destroy();
      for (const buffer of parameterBuffers) buffer.destroy();
    }
  };
}

type TrailHarness = ReturnType<typeof createHarness>;

/** Copy graph-owned ports into test destinations using their storage bindings. */
function captureRecipeDiagnostics(
  harness: TrailHarness,
  result: GPUPhysarumTrailNetworkRecipeResult
) {
  const mask = result.intermediates.thresholded.storage.values;
  const stageWords = harness.allocate('stage-certificates', 'uint32', [17, 17, 17, 17]).view;
  const maskWords = harness.allocate(
    'thresholded-mask',
    'uint32',
    new Uint32Array(mask.length)
  ).view;
  const names = ['physarum', 'threshold', 'skeleton-network', 'trail-network'];
  const stages = names.map(
    (stage, index) =>
      ({
        name: `stage${index}`,
        view: result.status.stages.find(candidate => candidate.stage === stage)!.status.complete!,
        type: 'u32',
        access: 'read'
      }) as const
  );
  harness.graph.add(
    createWGSLKernelNode(harness.graph, {
      id: 'read-trail-diagnostics',
      operation: 'read-trail-diagnostics',
      invocationCount: mask.length,
      bindings: [
        ...stages,
        {name: 'mask', view: mask, type: 'u32', access: 'read'},
        {name: 'stageWords', view: stageWords, type: 'u32', access: 'read_write'},
        {name: 'maskWords', view: maskWords, type: 'u32', access: 'read_write'}
      ],
      body: `maskWords[maskWordsOffset + index] = mask[maskOffset + index];
  if (index == 0u) {
    stageWords[stageWordsOffset] = stage0[stage0Offset];
    stageWords[stageWordsOffset + 1u] = stage1[stage1Offset];
    stageWords[stageWordsOffset + 2u] = stage2[stage2Offset];
    stageWords[stageWordsOffset + 3u] = stage3[stage3Offset];
  }`
    })
  );
}

function declareFixtureRecipe(harness: TrailHarness, edgeCapacity?: number) {
  const {concentrations, validity} = makePhysarumTrailFixture();
  const trail = harness.allocate('trail', 'float32', concentrations);
  const domain = harness.allocate('trail-validity', 'uint32', validity);
  const threshold = harness.allocate('threshold', 'float32', [TRAIL_THRESHOLD]);
  const steps = harness.allocate('upstream-steps', 'uint32', [1]);
  const stepLimit = harness.allocate('upstream-step-limit', 'uint32', [0]);
  const invalidCount = harness.allocate('upstream-invalid-count', 'uint32', [0]);
  const certificate = harness.allocate('upstream-complete', 'uint32', [1]);
  const parameters = harness.parameters();
  const result = addPhysarumTrailNetworkRecipe(harness.graph, {
    grid: TRAIL_GRID,
    localOrigin: TRAIL_LOCAL_ORIGIN,
    input: {
      id: 'trail',
      format: 'float32',
      storage: {kind: 'buffer', values: trail.view},
      validity: domain.view
    },
    inputStatus: {
      iterationCount: steps.view,
      iterationLimitReached: stepLimit.view,
      invalidCount: invalidCount.view,
      complete: certificate.view
    },
    threshold: threshold.view,
    parameters,
    maximumIterations: 0,
    maximumThinningIterations: 3,
    output: harness.networkOutput('recipe-', edgeCapacity)
  });
  return {
    result,
    concentrations,
    validity,
    threshold,
    steps,
    stepLimit,
    invalidCount,
    certificate,
    parameters
  };
}

async function expectNetwork(
  harness: TrailHarness,
  oracle: ReturnType<typeof traceSkeletonOnCPU>,
  localOrigin: readonly [number, number] = [0, 0]
) {
  const offsets = [0];
  for (const edge of oracle.edges) offsets.push(offsets.at(-1)! + edge.cells.length);
  const position = (cell: number) =>
    oracle.centre(cell).map((value, axis) => value - localOrigin[axis]);
  expect(await harness.readWords('recipe-node-count')).toEqual([oracle.nodes.length]);
  expect(await harness.readWords('recipe-node-required')).toEqual([oracle.nodes.length]);
  expect(await harness.readWords('recipe-edge-count')).toEqual([oracle.edges.length]);
  expect(await harness.readWords('recipe-edge-required')).toEqual([oracle.edges.length]);
  expect(await harness.readWords('recipe-vertex-count')).toEqual([offsets.at(-1)]);
  expect(await harness.readWords('recipe-vertex-required')).toEqual([offsets.at(-1)]);
  expect(await harness.readWords('recipe-node-overflow')).toEqual([0]);
  expect(await harness.readWords('recipe-edge-overflow')).toEqual([0]);
  expect((await harness.readWords('recipe-offsets')).slice(0, offsets.length)).toEqual(offsets);
  expect((await harness.readWords('recipe-endpoints')).slice(0, 2 * oracle.edges.length)).toEqual(
    oracle.edges.flatMap(edge => [oracle.nodes.indexOf(edge.start), oracle.nodes.indexOf(edge.end)])
  );
  expect((await harness.readWords('recipe-start-cells')).slice(0, oracle.edges.length)).toEqual(
    oracle.edges.map(edge => edge.cells[0])
  );
  expect((await harness.readWords('recipe-end-cells')).slice(0, oracle.edges.length)).toEqual(
    oracle.edges.map(edge => edge.cells.at(-1))
  );
  expect(
    (await harness.readFloats('recipe-node-positions')).slice(0, 2 * oracle.nodes.length)
  ).toEqual(oracle.nodes.flatMap(position));
  expect((await harness.readFloats('recipe-vertices')).slice(0, 2 * offsets.at(-1)!)).toEqual(
    oracle.edges.flatMap(edge => edge.cells.flatMap(position))
  );
  const lengths = await harness.readFloats('recipe-lengths');
  oracle.edges.forEach((edge, index) => {
    expect(Number.isFinite(lengths[index])).toBe(true);
    expect(Math.abs(lengths[index] - edge.length)).toBeLessThan(1e-5);
  });
}

it('thresholds and thins a branching trail and closed loop, preserving the standalone results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    const fixture = declareFixtureRecipe(harness);
    const selected = classifyTrailOnCPU(fixture.concentrations, fixture.validity, TRAIL_THRESHOLD);
    const mask = Uint32Array.from(fixture.concentrations, (_, cell) => Number(selected.has(cell)));
    captureRecipeDiagnostics(harness, fixture.result);
    const recipeNodeCount = harness.submit() - 1; // Exclude the readback probe.
    expect(recipeNodeCount).toBeLessThanOrEqual(fixture.result.estimatedCommandNodeCount);
    expect(await harness.readWords('thresholded-mask')).toEqual(Array.from(mask));
    expect(await harness.readWords('stage-certificates')).toEqual([1, 1, 1, 1]);
    await expectNetwork(harness, tracePhysarumTrailFixtureOnCPU(), TRAIL_LOCAL_ORIGIN);
    expect(await harness.readWords('recipe-complete')).toEqual([1]);
    expect(await harness.readWords('trail')).toEqual(
      Array.from(new Uint32Array(fixture.concentrations.buffer))
    );
    expect(await harness.readWords('trail-validity')).toEqual(Array.from(fixture.validity));

    const standalone = createHarness(device);
    try {
      const standaloneMask = standalone.allocate('standalone-mask', 'uint32', mask).view;
      standalone.graph.add(
        new GPURasterSkeleton({
          grid: TRAIL_GRID,
          input: standaloneMask,
          maximumIterations: 3,
          output: {
            skeleton: standalone.allocate('skeleton', 'uint32', new Uint32Array(mask.length)).view,
            status: {converged: standalone.allocate('skeleton-converged', 'uint32', [0]).view}
          }
        })
      );
      const parameters = getGPURasterSkeletonNetworkParameterValues({
        grid: TRAIL_GRID,
        localOrigin: TRAIL_LOCAL_ORIGIN
      });
      standalone.graph.add(
        new GPURasterSkeletonNetwork({
          grid: TRAIL_GRID,
          localOrigin: TRAIL_LOCAL_ORIGIN,
          input: {
            id: 'standalone-mask',
            format: 'uint32',
            storage: {kind: 'buffer', values: standaloneMask}
          },
          parameters: standalone.allocate('parameters', 'float32', parameters).view,
          maximumIterations: 0,
          maximumThinningIterations: 3,
          output: standalone.networkOutput('standalone-')
        })
      );
      standalone.submit();
      const thinned = await standalone.readWords('skeleton');
      expect(thinned).toEqual(
        Array.from(mask, (_, cell) => Number(BRANCH_AND_LOOP_CELLS.includes(cell)))
      );
      expect(await standalone.readWords('skeleton-converged')).toEqual([1]);
      for (const name of harness.names('recipe-')) {
        expect(await harness.readWords(name), name).toEqual(
          await standalone.readWords(name.replace('recipe-', 'standalone-'))
        );
      }
    } finally {
      standalone.destroy();
    }
    // Every upstream loss independently clears the recipe certificate on the same compiled graph.
    for (const signal of [fixture.stepLimit, fixture.invalidCount, fixture.certificate]) {
      const isCertificate = signal === fixture.certificate;
      signal.buffer.write(Uint32Array.of(isCertificate ? 0 : 1));
      harness.submit();
      expect(await harness.readWords('recipe-complete')).toEqual([0]);
      expect(await harness.readWords('stage-certificates')).toEqual([0, 1, 1, 0]);
      expect(await harness.readWords('recipe-converged')).toEqual([1]);
      expect(await harness.readWords('recipe-edge-count')).toEqual([4]);
      signal.buffer.write(Uint32Array.of(isCertificate ? 1 : 0));
    }

    for (const [threshold, complete] of [
      [NaN, 0],
      [-Infinity, 0],
      [100, 1]
    ] as const) {
      fixture.threshold.buffer.write(Float32Array.of(threshold));
      harness.submit();
      expect(await harness.readWords('recipe-complete')).toEqual([complete]);
      expect(await harness.readWords('stage-certificates')).toEqual([1, complete, 1, complete]);
      expect(await harness.readWords('thresholded-mask')).toEqual(
        Array.from(new Uint32Array(mask.length))
      );
      expect(await harness.readWords('recipe-node-count')).toEqual([0]);
      expect(await harness.readWords('recipe-edge-count')).toEqual([0]);
      expect((await harness.readWords('recipe-offsets'))[0]).toBe(0);
    }
    fixture.threshold.buffer.write(Float32Array.of(TRAIL_THRESHOLD));
    // This caller-owned certificate covers the retained snapshot during a zero-step replay.
    fixture.steps.buffer.write(Uint32Array.of(0));
    const movedGrid: GPURasterMetadata = {...TRAIL_GRID, affine: [3, 1, 102, -1, -2, 196]};
    fixture.parameters.write(
      getGPURasterSkeletonNetworkParameterValues({grid: movedGrid, localOrigin: TRAIL_LOCAL_ORIGIN})
    );
    harness.submit();
    expect(await harness.readWords('recipe-complete')).toEqual([1]);
    expect(await harness.readWords('stage-certificates')).toEqual([1, 1, 1, 1]);
    expect(await harness.readWords('recipe-edge-count')).toEqual([4]);
    expect((await harness.readFloats('recipe-node-positions')).slice(0, 2)).toEqual([19, -15.5]);
  } finally {
    harness.destroy();
  }
});

it('publishes the west attachment cell of a contracted 7 by 7 plus junction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  const {grid, foreground} = makeContractedTrailFixture();
  try {
    const trail = harness.allocate('plus-trail', 'float32', foreground).view;
    const output = harness.networkOutput('recipe-');
    const packedStatus = harness.allocate('packed-status', 'uint32', new Uint32Array(65).fill(17));
    output.status.complete = harness.graph.createDataView(packedStatus.view.buffer, {
      format: 'uint32',
      length: 1
    });
    output.status.approximation = harness.graph.createDataView(packedStatus.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    addPhysarumTrailNetworkRecipe(harness.graph, {
      grid,
      input: {id: 'plus', format: 'float32', storage: {kind: 'buffer', values: trail}},
      inputStatus: {
        iterationCount: harness.allocate('steps', 'uint32', [1]).view,
        iterationLimitReached: harness.allocate('step-limit', 'uint32', [0]).view,
        invalidCount: harness.allocate('invalid', 'uint32', [0]).view
      },
      threshold: harness.allocate('threshold', 'float32', [0.5]).view,
      parameters: harness.parameters(),
      maximumIterations: 0,
      maximumThinningIterations: 2,
      output
    });
    harness.submit();
    const packedWords = await harness.readWords('packed-status');
    expect(packedWords[0]).toBe(1);
    expect(packedWords[64]).toBe(0);
    const oracle = traceSkeletonOnCPU(foreground, grid);
    await expectNetwork(harness, oracle);
    const edgeCount = (await harness.readWords('recipe-edge-count'))[0];
    const westEdge = (await harness.readWords('recipe-start-cells'))
      .slice(0, edgeCount)
      .indexOf(21);
    expect(westEdge).toBeGreaterThanOrEqual(0);
    const endNode = (await harness.readWords('recipe-endpoints'))[2 * westEdge + 1];
    const positions = await harness.readFloats('recipe-node-positions');
    expect(positions.slice(2 * endNode, 2 * endNode + 2)).toEqual([3.5, 4.5]); // Cell 17.
    expect((await harness.readWords('recipe-end-cells'))[westEdge]).toBe(23);
    const offsets = await harness.readWords('recipe-offsets');
    const vertices = await harness.readFloats('recipe-vertices');
    expect(vertices.slice(2 * offsets[westEdge], 2 * offsets[westEdge + 1])).toEqual([
      0.5, 3.5, 1.5, 3.5, 2.5, 3.5
    ]);
  } finally {
    harness.destroy();
  }
});

it('clears completeness on edge capacity loss while retaining the first edge provenance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  try {
    declareFixtureRecipe(harness, 1);
    harness.submit();
    expect(await harness.readWords('recipe-complete')).toEqual([0]);
    expect(await harness.readWords('recipe-converged')).toEqual([1]);
    expect(await harness.readWords('recipe-edge-required')).toEqual([4]);
    expect(await harness.readWords('recipe-edge-count')).toEqual([1]);
    expect(await harness.readWords('recipe-edge-overflow')).toEqual([1]);
    expect(await harness.readWords('recipe-start-cells')).toEqual([49]);
    expect(await harness.readWords('recipe-end-cells')).toEqual([79]);
    expect(await harness.readWords('recipe-offsets')).toEqual([0, 3]);
  } finally {
    harness.destroy();
  }
});

it('reads a real Physarum deposit in the same submission without changing the trail bytes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device);
  const grid: GPURasterMetadata = {
    ...TRAIL_GRID,
    width: 5,
    height: 5,
    pixelInterpretation: 'point'
  };
  const activeCells = [11, 12, 13];
  const mask = Uint32Array.from({length: 25}, (_, cell) => Number(activeCells.includes(cell)));
  const expected = traceSkeletonOnCPU(Array.from(mask), grid);
  try {
    function addSimulation(prefix: string) {
      const allocate: typeof harness.allocate = (name, format, values) =>
        harness.allocate(`${prefix}-${name}`, format, values);
      const trail: GPURasterBufferBand<'float32'> = {
        id: `${prefix}-trail`,
        format: 'float32',
        storage: {kind: 'buffer', values: allocate('trail', 'float32', new Float32Array(25)).view}
      };
      const status = {
        iterationCount: allocate('iterations', 'uint32', [0]).view,
        converged: allocate('converged', 'uint32', [0]).view,
        iterationLimitReached: allocate('limit', 'uint32', [0]).view,
        invalidCount: allocate('invalid', 'uint32', [0]).view
      };
      const validity = allocate('validity', 'uint32', new Uint32Array(25)).view;
      const parameters = getGPUPhysarumNetworkParameterValues({
        stepDistance: 0,
        depositAmount: 9,
        decay: 0
      });
      const request = allocate(
        'request',
        'uint32',
        getGPUPhysarumNetworkUint32ParameterValues({stepCount: 1})
      );
      const headings = allocate('headings', 'float32', [0]);
      harness.graph.add(
        new GPUPhysarumNetwork({
          id: prefix,
          grid,
          maximumSteps: 1,
          state: {
            positions: allocate('positions', 'float32x2', [2.5, 2.5]).view,
            headings: headings.view,
            trail,
            step: allocate('step', 'uint32', [0]).view
          },
          mask: allocate('mask', 'uint32', mask).view,
          parameters: allocate('parameters', 'float32', parameters).view,
          uint32Parameters: request.view,
          output: {validity, status}
        })
      );
      return {trail, status, request: request.buffer, headings: headings.buffer};
    }

    addSimulation('sim-alone');
    const upstream = addSimulation('sim-connected');
    const result = addPhysarumTrailNetworkRecipe(harness.graph, {
      grid,
      input: upstream.trail,
      inputStatus: upstream.status,
      threshold: harness.allocate('threshold', 'float32', [0.5]).view,
      parameters: harness.parameters(),
      maximumIterations: 0,
      maximumThinningIterations: 2,
      output: harness.networkOutput('recipe-')
    });
    captureRecipeDiagnostics(harness, result);
    harness.submit();
    expect(await harness.readWords('sim-connected-iterations')).toEqual([1]);
    expect(await harness.readWords('sim-connected-converged')).toEqual([0]);
    expect(await harness.readWords('sim-connected-validity')).toEqual(Array.from(mask));
    expect(await harness.readWords('sim-connected-trail')).toEqual(
      await harness.readWords('sim-alone-trail')
    );
    const trail = await harness.readFloats('sim-connected-trail');
    const expectedConcentrations = [1, 7, 1];
    for (const [index, cell] of activeCells.entries()) {
      expect(Number.isFinite(trail[cell])).toBe(true);
      expect(Math.abs(trail[cell] - expectedConcentrations[index])).toBeLessThan(1e-6);
    }
    expect(trail.filter(Number.isNaN)).toHaveLength(22);
    expect(await harness.readWords('thresholded-mask')).toEqual(Array.from(mask));
    expect(await harness.readWords('recipe-complete')).toEqual([1]);
    await expectNetwork(harness, expected);

    upstream.request.write(getGPUPhysarumNetworkUint32ParameterValues({stepCount: 2}));
    harness.submit();
    expect(await harness.readWords('sim-connected-iterations')).toEqual([1]);
    expect(await harness.readWords('sim-connected-limit')).toEqual([1]);
    expect(await harness.readWords('recipe-edge-count')).toEqual([1]);
    expect(await harness.readWords('stage-certificates')).toEqual([0, 1, 1, 0]);
    const clippedTrail = await harness.readWords('sim-connected-trail');
    const clippedValidity = await harness.readWords('sim-connected-validity');
    const clippedVertices = await harness.readWords('recipe-vertices');

    upstream.request.write(getGPUPhysarumNetworkUint32ParameterValues({stepCount: 0}));
    harness.submit();
    expect(await harness.readWords('sim-connected-iterations')).toEqual([0]);
    expect(await harness.readWords('sim-connected-limit')).toEqual([0]);
    expect(await harness.readWords('sim-connected-invalid')).toEqual([0]);
    expect(await harness.readWords('sim-connected-trail')).toEqual(clippedTrail);
    expect(await harness.readWords('sim-connected-validity')).toEqual(clippedValidity);
    expect(await harness.readWords('recipe-vertices')).toEqual(clippedVertices);
    expect(await harness.readWords('stage-certificates')).toEqual([0, 1, 1, 0]);
    expect(await harness.readWords('recipe-complete')).toEqual([0]);

    upstream.headings.write(Float32Array.of(NaN));
    upstream.request.write(getGPUPhysarumNetworkUint32ParameterValues({stepCount: 1}));
    harness.submit();
    expect(await harness.readWords('sim-connected-invalid')).toEqual([1]);
    expect(await harness.readWords('stage-certificates')).toEqual([0, 1, 1, 0]);
  } finally {
    harness.destroy();
  }
});
