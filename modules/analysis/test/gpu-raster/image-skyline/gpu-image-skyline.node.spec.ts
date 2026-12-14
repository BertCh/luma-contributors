// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUImageSkyline,
  GPU_IMAGE_SKYLINE_PARAMETER_LENGTH,
  getGPUImageSkylineParameterValues,
  type GPUImageSkylineProps
} from '../../../src/raster-analysis/image-skyline';
import {addImageSkylineColumnNodes} from '../../../src/raster-analysis/image-skyline/image-skyline-confidence';
import {createImageSkylineNodeBuilder} from '../../../src/raster-analysis/image-skyline/image-skyline-nodes';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  computeImageSkylineOnCPU,
  computeSkylineFeatures,
  computeSkylineUnary,
  computeSkylineUnaryFloat64,
  finishSkylineColumns,
  rejectSkylineSpikes,
  solveRigiViterbi,
  solveSkylineViterbi
} from './image-skyline-cpu';
import {
  createColumnConfidenceFixture,
  createEqualEdgeRewardPhoto,
  createRidgePhoto,
  createSixRowEdgePhoto,
  createSkylineFallbackPhoto,
  createZeroConfidenceFixture
} from './image-skyline-fixtures';

const devices: GPUImageSkylineProps['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(width = 11, height = 37) {
  const context = createKernelAuditContext('image-skyline');
  const {view, device} = context;
  devices.push(device);
  const pixels = width * height;
  const props = {
    id: 'test-skyline',
    device,
    grid: {width, height},
    image: {
      id: 'packed-rgba8',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', pixels)},
      validity: view('uint32', pixels)
    },
    parameters: view('float32', GPU_IMAGE_SKYLINE_PARAMETER_LENGTH),
    output: {
      skylineRow: view('float32', width),
      confidence: view('float32', width),
      skyMask: view('uint32', pixels),
      skyProbability: view('float32', pixels),
      validity: view('uint32', width),
      status: {
        complete: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1),
        approximation: view('uint32', 1)
      }
    }
  } satisfies GPUImageSkylineProps;
  return {...context, props};
}

it('validates image dimensions, exact topology, mask layout and the command budget at construction', () => {
  const {props, view, graph} = fixture();
  const width = props.grid.width;
  const pixels = width * props.grid.height;
  const refuse = (patch: Partial<GPUImageSkylineProps>, message: RegExp) =>
    expect(() => new GPUImageSkyline({...props, ...patch})).toThrow(message);
  refuse({device: undefined}, /^test-skyline device must support WebGPU/);
  refuse({grid: undefined}, /^test-skyline grid must supply width and height/);
  refuse({grid: {width: 0, height: 37}}, /^test-skyline grid.width.*\[1, 4294967295\]/);
  refuse({grid: {width, height: 8388608}}, /^test-skyline grid.height.*\[1, 8388607\]/);
  refuse(
    {grid: {width: 4294967295, height: 2}},
    /^test-skyline grid RGB element count.*4294967295/
  );
  refuse({maximumRowStep: 38}, /^test-skyline maximumRowStep.*\[0, 37\]/);
  refuse({maximumIterations: -1}, /^test-skyline maximumIterations.*\[0, 4294967295\]/);
  refuse({maximumIterations: 32768}, /^test-skyline estimated command node count.*32768/);
  refuse({image: undefined}, /^test-skyline image must supply a packed uint32 buffer band/);
  refuse(
    {image: {...props.image, format: 'float32'} as unknown as GPUImageSkylineProps['image']},
    /^test-skyline image must be a packed uint32 buffer band/
  );
  refuse(
    {image: {...props.image, noDataValue: 1}},
    /^test-skyline image.noDataValue must be omitted/
  );
  refuse({image: {...props.image, scale: 0.5}}, /^test-skyline image.scale must be 1 or omitted/);
  refuse({image: {...props.image, offset: 5}}, /^test-skyline image.offset must be 0 or omitted/);
  refuse(
    {image: {...props.image, validity: view('uint32', pixels - 1)}},
    /^test-skyline image.validity must have 407 rows/
  );
  refuse(
    {parameters: view('uint32', 7) as unknown as GraphDataView<'float32'>},
    /^test-skyline parameters must be packed, uint32-aligned float32/
  );
  refuse({parameters: view('float32', 6)}, /^test-skyline parameters must have 7 rows/);
  const onlyCopy = graph.createTransientBuffer({
    id: 'copy-only',
    byteLength: pixels * 4,
    usage: Buffer.COPY_DST
  });
  refuse(
    {
      image: {
        ...props.image,
        storage: {
          kind: 'buffer',
          values: graph.createDataView(onlyCopy, {format: 'uint32', length: pixels})
        }
      }
    },
    /^test-skyline image.storage.values buffer usage must include Buffer.STORAGE/
  );
  refuse(
    {output: undefined},
    /^test-skyline output must supply skylineRow, confidence and skyMask/
  );
  refuse(
    {output: {...props.output, skylineRow: undefined as unknown as GraphDataView<'float32'>}},
    /^test-skyline output.skylineRow must supply a packed float32 view/
  );
  refuse(
    {output: {...props.output, skyMask: view('uint32', 1)}},
    /^test-skyline output.skyMask must have 407 rows/
  );
  refuse(
    {output: {...props.output, confidence: props.output.skylineRow}},
    /^test-skyline.*output.skylineRow.*output.confidence|^test-skyline.*output.confidence.*output.skylineRow/
  );
  refuse(
    {output: {...props.output, skyMask: props.image.storage.values}},
    /^test-skyline outputs must not share buffers with inputs: output.skyMask conflicts with image.storage.values/
  );
  refuse(
    {
      output: {...props.output, status: null as unknown as GPUImageSkylineProps['output']['status']}
    },
    /^test-skyline output.status must map supported names/
  );
  refuse(
    {
      output: {
        ...props.output,
        status: {overflow: view('uint32', 1)} as unknown as GPUImageSkylineProps['output']['status']
      }
    },
    /^test-skyline output.status.overflow has no writer; supported fields: complete/
  );
  const overflow = view('uint32', 1);
  for (const status of [
    Object.create({overflow}),
    Object.defineProperty({}, 'overflow', {value: overflow, enumerable: false})
  ]) {
    refuse(
      {output: {...props.output, status}},
      /^test-skyline output.status.overflow has no writer; supported fields: complete/
    );
  }
  refuse(
    {output: {...props.output, status: 1 as unknown as GPUImageSkylineProps['output']['status']}},
    /^test-skyline output.status must map supported names to scalar views/
  );
  refuse(
    {output: {...props.output, status: {iterationCount: view('uint32', 2)}}},
    /^test-skyline output.status.iterationCount must have 1 rows/
  );
});

it('checks device binding, allocation, workgroup and stage limits before adding resources', () => {
  const {props, device, graph} = fixture();
  const original = {...device.limits};
  const before = getAuditResourceCounts({graph, device});
  const tryLimits = (limits: Partial<typeof original>, expected: RegExp) => {
    Object.assign(device.limits, original, limits);
    try {
      expect(() => new GPUImageSkyline(props)).toThrow(expected);
      expect(getAuditResourceCounts({graph, device})).toEqual(before);
    } finally {
      Object.assign(device.limits, original);
    }
  };
  tryLimits({maxStorageBufferBindingSize: 1000}, /^test-skyline image.storage.values.*1628.*1000/);
  tryLimits({maxStorageBufferBindingSize: 3000}, /^test-skyline grid RGB scratch.*4884.*3000/);
  tryLimits({maxBufferSize: 4000}, /^test-skyline grid RGB scratch bytes.*4000/);
  tryLimits(
    {maxStorageBuffersPerShaderStage: 6},
    /^test-skyline device.limits.maxStorageBuffersPerShaderStage must be at least 7/
  );
  tryLimits(
    {maxComputeWorkgroupStorageSize: 15000},
    /^test-skyline device.limits.maxComputeWorkgroupStorageSize must be at least 15872/
  );
  tryLimits(
    {maxComputeWorkgroupSizeX: 128},
    /^test-skyline grid box convolution.*256 compute invocations/
  );
  tryLimits({maxComputeWorkgroupsPerDimension: 2}, /^test-skyline grid dispatch workgroups.*8/);
  const contributor = new GPUImageSkyline(props);
  const otherGraph = new GPUCommandGraph(fixture().device);
  expect(() => contributor.getCommandNodes(otherGraph)).toThrow(/^test-skyline device must match/);
  expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
    /^test-skyline views must belong/
  );
});

it('counts only the prefix within an aligned storage binding at construction', () => {
  const {props, device, graph} = fixture();
  const length = props.image.storage.values.length;
  const logicalBytes = length * Uint32Array.BYTES_PER_ELEMENT;
  const buffer = graph.createTransientBuffer({
    id: 'padded-photo',
    byteLength: logicalBytes + 260,
    usage: Buffer.STORAGE
  });
  const withOffset = (byteOffset: number) => ({
    ...props,
    image: {
      ...props.image,
      storage: {
        kind: 'buffer' as const,
        values: graph.createDataView(buffer, {format: 'uint32', length, byteOffset})
      }
    }
  });
  const aligned = withOffset(256);
  const prefixed = withOffset(260);
  const bindingLimit = device.limits.maxStorageBufferBindingSize;
  Object.assign(device.limits, {maxStorageBufferBindingSize: logicalBytes});
  try {
    expect(() => new GPUImageSkyline(aligned)).toThrow(/^test-skyline grid RGB scratch.*4884/);
    expect(() => new GPUImageSkyline(prefixed)).toThrow(
      /^test-skyline image.storage.values needs 1632 bytes in one binding \(limit 1628\)/
    );
  } finally {
    Object.assign(device.limits, {maxStorageBufferBindingSize: bindingLimit});
  }
});

it('packs per-frame parameters and refuses fractional bands and nonfinite or out-of-range settings', () => {
  const grid = {width: 15, height: 32};
  expect([...getGPUImageSkylineParameterValues(grid)]).toEqual([
    8,
    8,
    60,
    2,
    80,
    Math.fround(0.1),
    Math.fround(1e-5)
  ]);
  for (const [name, value] of [
    ['belowBand', 1.5],
    ['aboveBand', 33],
    ['edgeWeight', Infinity],
    ['jumpCost', -1],
    ['jumpCap', Number.MAX_VALUE],
    ['minimumConfidence', 1.1],
    ['fitTolerance', NaN]
  ] as const) {
    expect(() => getGPUImageSkylineParameterValues(grid, {[name]: value})).toThrow(
      new RegExp(`^image-skyline parameters[.]${name} must`)
    );
  }
});

it('snapshots topology, declares public box sums and segmented scans, and emits parseable GPU-gated kernels', () => {
  const {graph, props} = fixture(23, 77);
  const contributor = new GPUImageSkyline(props);
  props.grid.width = 1;
  props.image.storage.values = props.output.skyMask;
  props.output.status.complete = props.output.status.invalidCount;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.filter(node => node.workload?.operation === 'GPUConvolution.direct')).toHaveLength(
    7
  );
  expect(
    nodes.filter(node => node.workload?.operation === 'GPUScan').length
  ).toBeGreaterThanOrEqual(2);
  expect(nodes.filter(node => /-viterbi-\d+$/.test(node.id))).toHaveLength(46);
  expect(nodes.filter(node => /-fit-\d+-accumulate$/.test(node.id))).toHaveLength(8);
  const roundNodes = nodes.filter(node => /-fit-\d+-(accumulate|reduce|solve)/.test(node.id));
  for (const node of roundNodes) {
    expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
  }
  for (const stage of ['seed', 'refit']) {
    const solves = roundNodes.filter(
      node => node.id.includes(`-${stage}-`) && node.id.endsWith('-solve')
    );
    expect(solves).toHaveLength(4);
    const slots = [];
    for (const solve of solves) {
      const gate = solve.condition;
      if (gate?.source !== 'gpu' || gate.mode !== 'indirect')
        throw new Error('missing solve dispatch');
      expect(
        solve.resources?.some(
          use =>
            'buffer' in use &&
            use.usage === 'storage-read-write' &&
            (use.buffer === gate.buffer ||
              ('buffer' in use.buffer && use.buffer.buffer === gate.buffer))
        )
      ).toBe(false);
      slots.push([gate.buffer.id, gate.byteOffset]);
    }
    expect(new Set(slots.map(slot => JSON.stringify(slot))).size).toBe(4);
  }
  const sources = getGPUCommandNodeKernelSources(nodes);
  for (const kernel of new Map(sources.map(entry => [entry.source, entry])).values()) {
    expect(kernel.source.includes('${'), kernel.id).toBe(false);
    expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
  }
  expect(sources.some(kernel => kernel.source.includes('workgroupBarrier()'))).toBe(true);
  expect(sources.some(kernel => kernel.source.includes('factorDenseCholesky_8'))).toBe(true);
  expect(
    sources.find(kernel => kernel.id.includes('viterbi-0'))?.constants['MAXIMUM_ROW_STEP']
  ).toBe(40);
});

it('uses darkening edges, preserves image row direction and separates foreground from clear sky', () => {
  const {width, height, pixels} = createSkylineFallbackPhoto();
  const features = computeSkylineFeatures(pixels, width, height);
  expect(features.polarity[19]).toBeGreaterThan(0.3);
  expect(features.edge[19]).toBeGreaterThan(features.edge[18]);
  const result = computeImageSkylineOnCPU(
    pixels,
    width,
    height,
    getGPUImageSkylineParameterValues({width, height})
  );
  // Denoising leaves a sky-like first foreground pixel. The next row wins the unary cost.
  expect([...result.rows]).toEqual([20]);
  expect(result.confidence[0]).toBeGreaterThan(0.5);
  expect([...result.skyMask]).toEqual([...new Array(20).fill(1), ...new Array(18).fill(0)]);
  expect(result.iterationCount).toBe(2);
  expect(result.converged).toBe(0);
  expect(result.iterationLimitReached).toBe(0);
});

it('keeps the exact bounded Viterbi optimum and chooses the first terminal row on ties', () => {
  const costs = Float32Array.of(0, 8, 9, 9, 9, 0);
  expect([...solveSkylineViterbi(costs, 2, 3, 1, 1, 2)]).toEqual([0, 0]);
  expect([...solveSkylineViterbi(costs, 2, 3, 2, 1, 2)]).toEqual([0, 2]);
  expect([...solveSkylineViterbi(costs, 2, 3, 0, 1, 2)]).toEqual([0, 0]);
  expect([...solveSkylineViterbi(new Float32Array(3), 1, 3, 2, 1, 2)]).toEqual([0]);
});

it('matches the original Rigi distance transform when the admissible window spans every row', () => {
  const width = 17;
  const height = 21;
  for (let seed = 1; seed <= 8; seed++) {
    const sky = Float32Array.from({length: width * height}, (_, index) => {
      const boundary = 10 + 4 * Math.sin((index % width) / 4 + seed);
      const grain = ((Math.imul(index + 1, seed * 0x7feb352d) >>> 16) % 23) / 100;
      return Math.floor(index / width) < boundary ? 0.75 + grain : grain;
    });
    const unary = computeSkylineUnary(sky, new Float32Array(sky.length), width, height, 7, 9, 60);
    for (const [jumpCost, jumpCap] of [
      [2, 80],
      [2, 7],
      [0.5, 3]
    ]) {
      expect(solveSkylineViterbi(unary, width, height + 1, height, jumpCost, jumpCap)).toEqual(
        solveRigiViterbi(unary, width, height + 1, jumpCost, jumpCap)
      );
    }
  }
});

it('removes a two-column upward spike and retains a wider ridge and a downward notch', () => {
  const rows = new Float32Array(40).fill(30);
  rows.fill(24, 6, 8);
  rows.fill(24, 18, 21);
  rows[32] = 37;
  const result = rejectSkylineSpikes(rows, new Float32Array(rows.length).fill(1), 60);
  expect([...result]).toEqual(
    Array.from({length: 40}, (_, column) => Number(column !== 6 && column !== 7))
  );
});

it('finds the known noisy skyline through cloud and dark terrain with both robust fits', () => {
  const photo = createRidgePhoto();
  const result = computeImageSkylineOnCPU(
    photo.pixels,
    photo.width,
    photo.height,
    getGPUImageSkylineParameterValues(photo)
  );
  let nearRidge = 0;
  result.rows.forEach((row, column) => {
    if (Number.isFinite(row) && Math.abs(row - photo.ridge[column]) < 3) nearRidge++;
  });
  expect(nearRidge).toBeGreaterThan(0.9 * photo.width);
  expect(result.rows.some(row => Number.isFinite(row) && !Number.isInteger(row))).toBe(true);
  expect(result.sky[10 * photo.width + 32]).toBeGreaterThan(0.7);
  expect(result.sky[70 * photo.width + 32]).toBeLessThan(0.05);
  expect(result.iterationCount).toBe(8);
  expect(result.iterationLimitReached).toBe(1);
  expect(result.converged).toBe(0);
});

function runBoundaryKernel(
  kernel: ReturnType<typeof getGPUCommandNodeKernelSources>[number],
  invocationCount: number,
  bindings: Record<number, Float32Array | Uint32Array>,
  constants = kernel.constants
) {
  // Run one logical index per workgroup. WgslExec does not implement void early return
  // in padded lanes or the ldexp builtin used by the addition-rounding helper.
  const source =
    kernel.source
      .replace(/^\s*_\s*=[^;]*;/gm, '')
      .replace('@workgroup_size(64)', '@workgroup_size(1)')
      .replace(
        'let index = workgroupIndex * 64u + localInvocationIndex;',
        'let index = workgroupId.x;'
      )
      .replace('ldexp(', 'testLdexp(') +
    `
fn testLdexp(value: f32, exponent: i32) -> f32 {
  return value * pow(2.0, f32(exponent));
}
`;
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
    kernel.entryPoint,
    [invocationCount, 1, 1],
    {0: bindings},
    {constants}
  );
}

function executeSimpleTransition(
  unary: Float32Array,
  maximumRowStep: number,
  jumpCost: number,
  jumpCap: number
) {
  const {graph, props} = fixture();
  const nodes = new GPUImageSkyline({...props, maximumRowStep}).getCommandNodes(graph);
  const [kernel] = getGPUCommandNodeKernelSources(
    nodes.filter(node => node.id.endsWith('-seed-viterbi-1'))
  );
  const stateCount = unary.length / 2;
  const unaryWords = new Float32Array(2 * unary.length);
  unary.forEach((cost, index) => {
    unaryWords[2 * index] = cost;
  });
  const previous = unaryWords.slice(0, 2 * stateCount);
  const current = new Float32Array(2 * stateCount);
  const previousRows = new Uint32Array(unary.length);
  const parameters = getGPUImageSkylineParameterValues(props.grid, {jumpCost, jumpCap});
  runBoundaryKernel(
    kernel,
    stateCount,
    {0: unaryWords, 1: parameters, 2: previous, 3: current, 4: previousRows},
    {...kernel.constants, STATES_PER_COLUMN: stateCount, INVOCATION_COUNT: stateCount}
  );
  return {
    current: current.filter((_, index) => index % 2 === 0),
    previousRows: previousRows.subarray(stateCount)
  };
}

it('executes the emitted Viterbi transition on a bounded step and a predecessor tie', () => {
  const {current, previousRows} = executeSimpleTransition(
    Float32Array.of(0, 8, 9, 9, 9, 0),
    1,
    1,
    2
  );
  expect([...current]).toEqual([9, 10, 9]);
  // At row 2 the same-row and adjacent candidates tie at 9. Same-row wins.
  expect([...previousRows]).toEqual([0, 0, 2]);
});

it('uses the capped jump to put the winning terminal row three rows away', () => {
  const unary = Float32Array.of(0, 100, 100, 100, 4, 100, 100, 0);
  const capped = executeSimpleTransition(unary, 3, 2, 3);
  expect([...capped.current]).toEqual([4, 102, 103, 3]);
  expect(capped.previousRows[3]).toBe(0);
  const uncapped = executeSimpleTransition(unary, 3, 2, 100);
  expect(uncapped.current[3]).toBe(6);
  expect(uncapped.current[0]).toBe(4);
});

it('declares logarithmic range minima for a fully admissible 65,537-state column', () => {
  const {graph, props} = fixture(2, 65536);
  const contributor = new GPUImageSkyline({
    ...props,
    maximumRowStep: props.grid.height,
    maximumIterations: 0
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.filter(node => /-viterbi-range-1-merge-/.test(node.id))).toHaveLength(16);
  const [transition] = getGPUCommandNodeKernelSources(
    nodes.filter(node => node.id.endsWith('-prior-viterbi-1'))
  );
  expect(transition.constants['FINAL_SHIFT']).toBe(1);
  expect(transition.source).toContain('option < 4u');
  expect(transition.source).not.toContain('MAXIMUM_ROW_STEP');
});

it('matches exhaustive wide-window predecessor order, including ties at range joins', () => {
  const {graph, props} = fixture(2, 70);
  const maximumRowStep = 65;
  const stateCount = props.grid.height + 1;
  const nodes = new GPUImageSkyline({
    ...props,
    maximumRowStep,
    maximumIterations: 0
  }).getCommandNodes(graph);
  const kernels = getGPUCommandNodeKernelSources(
    nodes.filter(
      node => node.id.includes('-prior-viterbi-range-1-') || node.id.endsWith('-prior-viterbi-1')
    )
  );
  const previous = Float32Array.from({length: stateCount}, (_, row) => 20 + ((row * 7) % 11));
  for (const row of [0, 4, 66]) previous[row] = 0;
  previous[1] = 2;
  previous[69] = 2;
  const previousWords = new Float32Array(2 * stateCount);
  previous.forEach((cost, row) => {
    previousWords[2 * row] = cost;
  });
  const unary = new Float32Array(4 * stateCount);
  const current = new Float32Array(2 * stateCount);
  const backpointers = new Uint32Array(2 * stateCount);
  for (const jumpCap of [3, 1000]) {
    const jumpCost = 2;
    const parameters = getGPUImageSkylineParameterValues(props.grid, {jumpCost, jumpCap});
    let minima = new Uint32Array(4 * stateCount);
    let destination = new Uint32Array(4 * stateCount);
    for (const kernel of kernels) {
      const isInitialization = kernel.id.endsWith('-init');
      const isMerge = kernel.id.includes('-merge-');
      const bindings: Record<number, Float32Array | Uint32Array> = isInitialization
        ? {0: minima}
        : isMerge
          ? {0: previousWords, 1: parameters, 2: minima, 3: destination}
          : {0: unary, 1: parameters, 2: previousWords, 3: minima, 4: current, 5: backpointers};
      runBoundaryKernel(kernel, stateCount, bindings);
      if (isMerge) [minima, destination] = [destination, minima];
    }
    for (let row = 0; row < stateCount; row++) {
      const candidates = Array.from(previous, (cost, predecessor) => {
        const distance = Math.abs(predecessor - row);
        return {predecessor, distance, total: cost + Math.min(jumpCap, jumpCost * distance)};
      });
      const [expected] = candidates
        .filter(choice => choice.distance <= maximumRowStep)
        .sort(
          (left, right) =>
            left.total - right.total ||
            left.distance - right.distance ||
            left.predecessor - right.predecessor
        );
      expect(current[2 * row], `cost for row ${row} and cap ${jumpCap}`).toBe(expected.total);
      expect(backpointers[stateCount + row], `predecessor for row ${row} and cap ${jumpCap}`).toBe(
        expected.predecessor
      );
    }
  }
});

it('uses float64 evidence to discriminate a capped-edge tie in float32', () => {
  const {width, height, pixels} = createSkylineFallbackPhoto();
  const edgeWeight = 2 ** 32;
  const parameters = getGPUImageSkylineParameterValues({width, height}, {edgeWeight});
  const reference = computeImageSkylineOnCPU(pixels, width, height, parameters);
  const {edge} = computeSkylineFeatures(pixels, width, height);
  const unary = computeSkylineUnaryFloat64(reference.sky, edge, width, height, 8, 8, edgeWeight);
  expect(unary[20]).toBeLessThan(unary[19]);
  expect(unary[19]).toBeLessThan(unary[18]);
  expect(new Set(Float32Array.from(unary.slice(18, 21))).size).toBe(1);
  expect([...reference.boundary]).toEqual([20]);
});

it('resolves equal accumulated edge rewards by the sky-band evidence', () => {
  const photo = createEqualEdgeRewardPhoto();
  const {pixels, width, height} = photo;
  const edgeWeight = 2 ** 32;
  const parameters = getGPUImageSkylineParameterValues(photo, {edgeWeight});
  const reference = computeImageSkylineOnCPU(pixels, width, height, parameters, 0, 0);
  expect([...reference.boundary]).toEqual(new Array(width).fill(16));
  expect(reference.skyMask).toEqual(
    Uint32Array.from(pixels, (_, index) => Number(index < 16 * width))
  );
  const {graph, props} = fixture(width, height);
  const nodes = new GPUImageSkyline({
    ...props,
    maximumIterations: 0,
    maximumRowStep: 0
  }).getCommandNodes(graph);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  const getKernel = (suffix: string) => kernels.find(kernel => kernel.id.endsWith(suffix))!;
  const statesPerColumn = height + 1;
  const stateCount = width * statesPerColumn;
  const unaryKernel = getKernel('-prior-unary');
  const scale = unaryKernel.constants['PROBABILITY_SCALE'];
  const {edge} = computeSkylineFeatures(pixels, width, height);
  const prefix = new Uint32Array(stateCount);
  const cappedEdges = new Float32Array(stateCount);
  const peaks = new Float32Array(width);
  for (let column = 0; column < width; column++) {
    const start = column * statesPerColumn;
    for (let row = 0; row < height; row++) {
      const pixel = row * width + column;
      prefix[start + row + 1] = prefix[start + row] + Math.round(reference.sky[pixel] * scale);
      cappedEdges[start + row] = row > 2 ? Math.min(0.35, edge[pixel]) : 0;
      peaks[column] = Math.max(peaks[column], cappedEdges[start + row]);
    }
  }
  const unary = new Float32Array(2 * stateCount);
  runBoundaryKernel(unaryKernel, stateCount, {
    0: prefix,
    1: cappedEdges,
    2: peaks,
    3: parameters,
    4: unary
  });

  // Replay the original one-word path costs with the same unary terms.
  const replayFloat32Cost = (row: number) =>
    Array.from({length: width}, (_, column) => 2 * (column * statesPerColumn + row)).reduce(
      (cost, offset) => Math.fround(cost + Math.fround(unary[offset] + unary[offset + 1])),
      0
    );
  expect(replayFloat32Cost(32)).toBeLessThan(replayFloat32Cost(16));

  const backpointers = new Uint32Array(stateCount);
  let previous = new Float32Array(2 * statesPerColumn);
  let current = new Float32Array(2 * statesPerColumn);
  for (let column = 0; column < width; column++) {
    runBoundaryKernel(getKernel(`-prior-viterbi-${column}`), statesPerColumn, {
      0: unary,
      1: parameters,
      2: previous,
      3: current,
      4: backpointers
    });
    [previous, current] = [current, previous];
  }
  const words = new Float32Array(statesPerColumn);
  runBoundaryKernel(getKernel('-prior-terminal-heads'), statesPerColumn, {0: previous, 1: words});
  const minimumHead = Float32Array.of(Math.min(...words));
  runBoundaryKernel(getKernel('-prior-terminal-corrections'), statesPerColumn, {
    0: previous,
    1: minimumHead,
    2: words
  });
  const minimumCorrection = Float32Array.of(Math.min(...words));
  const candidates = new Uint32Array(statesPerColumn);
  runBoundaryKernel(getKernel('-prior-terminal-candidates'), statesPerColumn, {
    0: previous,
    1: minimumHead,
    2: minimumCorrection,
    3: candidates
  });
  const boundary = new Uint32Array(width);
  runBoundaryKernel(getKernel(`-prior-backtrack-${width - 1}`), 1, {
    0: Uint32Array.of(Math.min(...candidates)),
    1: backpointers,
    2: boundary
  });
  expect(
    Uint32Array.from(pixels, (_, index) =>
      Number(Math.floor(index / width) < boundary[index % width])
    )
  ).toEqual(Uint32Array.from(pixels, (_, index) => Number(index < 16 * width)));
});

it('ports the Rigi continuity and trend weights before narrow-spike cleanup', () => {
  const {height, rows, confidence, expectedRows, expectedConfidence} =
    createColumnConfidenceFixture();
  finishSkylineColumns(rows, confidence, height, 0.1);
  expect(rows).toEqual(expectedRows);
  expect(confidence).toEqual(expectedConfidence);
  expect(rejectSkylineSpikes(rows, confidence, height)).toEqual(expectedConfidence);
});

it('retains the same six confident observations with a zero cutoff', () => {
  const {height, rows, confidence, expectedRows, expectedConfidence} =
    createZeroConfidenceFixture();
  for (const cutoff of [0.1, 0]) {
    const filteredRows = rows.slice();
    const filteredConfidence = confidence.slice();
    finishSkylineColumns(filteredRows, filteredConfidence, height, cutoff);
    expect(filteredRows).toEqual(expectedRows);
    expect(filteredConfidence).toEqual(expectedConfidence);
  }
});

it('detects the last fully supported edge while withholding the subpixel observation', () => {
  const photo = createSixRowEdgePhoto();
  const parameters = getGPUImageSkylineParameterValues(photo, {aboveBand: 0, belowBand: 0});
  const response = computeImageSkylineOnCPU(
    photo.pixels,
    photo.width,
    photo.height,
    parameters,
    0,
    0
  );
  expect([...response.skyMask]).toEqual([1, 1, 1, 0, 0, 0]);
  expect([...response.rows]).toEqual([NaN]);
  expect([...response.validity]).toEqual([0]);
});

it('bounds both confidence median windows and the spike run scan on a wide panorama', () => {
  const width = 12000;
  const height = 64;
  const {graph, props, view} = fixture(width, height);
  const builder = createImageSkylineNodeBuilder(graph, props.id);
  addImageSkylineColumnNodes(builder, {
    id: props.id,
    width,
    height,
    rawColumns: view('float32', 2 * width),
    parameters: props.parameters,
    state: view('uint32', 6),
    output: props.output
  });
  const kernels = getGPUCommandNodeKernelSources(builder.nodes);
  expect(
    kernels.find(kernel => kernel.id.endsWith('-weigh-trend'))?.constants['TREND_RADIUS']
  ).toBe(64);
  expect(
    kernels.find(kernel => kernel.id.endsWith('-flag-spikes'))?.constants['MEDIAN_RADIUS']
  ).toBe(64);
  expect(
    kernels.find(kernel => kernel.id.endsWith('-publish-columns'))?.constants['MAXIMUM_SPIKE_WIDTH']
  ).toBe(32);
});

it('fits a heuristic-only panorama in the command budget and emits only one trace', () => {
  const {graph, props} = fixture(16384, 64);
  const contributor = new GPUImageSkyline({...props, maximumIterations: 0});
  expect(contributor.estimatedCommandNodeCount).toBeLessThanOrEqual(32768);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.filter(node => /-viterbi-\d+$/.test(node.id))).toHaveLength(props.grid.width);
  expect(
    nodes.filter(node => /-(fit-dispatch-template|begin-fit|probability)$/.test(node.id))
  ).toEqual([]);
});

it('retains the integer row on a nearly linear edge and refines a resolved peak', () => {
  const {graph, props} = fixture(1, 38);
  const nodes = new GPUImageSkyline(props).getCommandNodes(graph);
  const [kernel] = getGPUCommandNodeKernelSources(
    nodes.filter(node => node.id.endsWith('-subpixel-columns'))
  );
  // Emulate the builtin absent from WgslExec and run just the single logical lane.
  const source =
    kernel.source
      .replace(/^\s*_\s*=[^;]*;/gm, '')
      .replace('@workgroup_size(64)', '@workgroup_size(1)')
      .replaceAll('smoothstep(', 'testSmoothstep(') +
    `
fn testSmoothstep(lower: f32, upper: f32, value: f32) -> f32 {
  let fraction = clamp((value - lower) / (upper - lower), 0.0, 1.0);
  return fraction * fraction * (3.0 - 2.0 * fraction);
}
`;
  const height = props.grid.height;
  const row = 20;
  const boundary = Uint32Array.of(row);
  const sky = new Float32Array(height).fill(1, 0, row);
  const polarity = new Float32Array(height).fill(1);
  function refine(triplet: number[]): number {
    const edge = new Float32Array(height);
    edge.set(triplet, row - 1);
    const result = new Float32Array(2);
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
      kernel.entryPoint,
      [1, 1, 1],
      {0: {0: boundary, 1: sky, 2: edge, 3: polarity, 4: result}},
      {constants: kernel.constants}
    );
    return result[0];
  }
  // One float32 ULP of downward rounding on the last sample creates spurious concavity.
  expect(refine([0.875, 0.625, 0.375 - 2 ** -25])).toBe(row);
  expect(refine([0.5, 0.75, 0.625])).toBeCloseTo(row + 1 / 6, 5);
});
