// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUImageHazeFit,
  GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH,
  getGPUImageHazeFitParameterValues,
  type GPUImageHazeFitProps,
  type GPUImageHazeFitParameterOptions
} from '../../../src/raster-analysis/image-haze-fit/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  type RecordedGPUKernelSource
} from '../../utils/gpu-contributor-test-utils';
import {
  makeAdjacentPercentileScene,
  makeBoundaryHazeScene,
  makeCloseLuminanceSkyScene,
  makeFlatObjectiveHazeScene,
  makeHazeEdgeScene,
  makeHazeScene,
  makeIdentityFloorHazeScene,
  makeInsensitiveHazeScene,
  makeLuminanceCollisionHazeScene,
  makeMixedDistanceHazeScene,
  makeOpticallyThinHazeScene,
  makeSmallDenominatorHazeScene
} from './image-haze-fit-fixtures';
import {
  computeImageHazeFitReference,
  evaluateHazeChannelReference,
  solveHazeChannelReference
} from './image-haze-fit-reference';

const devices: GPUImageHazeFitProps['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function makeProps() {
  const context = createKernelAuditContext('image-haze-fit');
  const {view, device} = context;
  devices.push(device);
  const length = 12;
  const band = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', length)}
  });
  const props = {
    id: 'test-haze',
    device,
    grid: {width: 4, height: 3, affine: [2, 0, 8, 0, -2, 40], pixelInterpretation: 'area'},
    image: {red: band('red'), green: band('green'), blue: band('blue')},
    range: {...band('range'), validity: view('uint32', length)},
    mask: view('uint32', length),
    skyMask: view('uint32', length),
    parameters: view('float32', GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH),
    output: {
      airlight: view('float32', 3),
      extinction: view('float32', 3),
      darkRadiance: view('float32', 3),
      dehazed: view('float32x3', length),
      validity: view('uint32', length),
      skySampleCount: view('uint32', 1),
      bandCount: view('uint32', 1),
      status: {
        complete: view('uint32', 1),
        approximation: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  } satisfies GPUImageHazeFitProps;
  return {...context, props};
}

it('names construction refusals for shapes, packed views, status words and aliases', () => {
  const {graph, props, view} = makeProps();
  const refuse = (patch: Partial<GPUImageHazeFitProps>, reason: RegExp) =>
    expect(() => new GPUImageHazeFit({...props, ...patch})).toThrow(reason);
  refuse({device: undefined}, /^test-haze device must support WebGPU/);
  refuse({grid: undefined}, /^test-haze grid must supply width, height and affine/);
  refuse({grid: {...props.grid, width: 0}}, /^test-haze grid dimensions must be positive integers/);
  refuse(
    {grid: {...props.grid, affine: [0, 0, NaN, 0, 0, 0]}},
    /^test-haze grid affine must be six finite values/
  );
  refuse({depthEdgeRadius: 9}, /^test-haze depthEdgeRadius.*\[0, 8\]/);
  refuse({maximumIterations: 0}, /^test-haze maximumIterations.*\[1, 32\]/);
  refuse({image: undefined}, /^test-haze image must supply red, green and blue/);
  refuse({range: undefined}, /^test-haze range must supply a packed float32 buffer band/);
  refuse(
    {range: {...props.range, format: 'uint32'} as unknown as GPUImageHazeFitProps['range']},
    /^test-haze range must be a packed float32 buffer band/
  );
  refuse(
    {range: {...props.range, noDataValue: Infinity}},
    /^test-haze range.noDataValue must be a finite number/
  );
  refuse({range: {...props.range, scale: 1e60}}, /^test-haze range.scale must be a finite number/);
  refuse(
    {range: {...props.range, offset: Infinity}},
    /^test-haze range.offset must be a finite number/
  );
  refuse(
    {range: {...props.range, validity: view('uint32', 11)}},
    /^test-haze range.validity must have 12 rows/
  );
  refuse({mask: view('uint32', 11)}, /^test-haze mask must have 12 rows/);
  refuse({skyMask: view('uint32', 13)}, /^test-haze skyMask must have 12 rows/);
  refuse(
    {skyMask: undefined, cameraRangeComplete: view('uint32', 1)},
    /^test-haze cameraRangeComplete requires skyMask/
  );
  refuse(
    {cameraRangeComplete: view('uint32', 2)},
    /^test-haze cameraRangeComplete must have 1 rows/
  );
  refuse(
    {parameters: view('uint32', 10) as unknown as GraphDataView<'float32'>},
    /^test-haze parameters must be packed, uint32-aligned float32/
  );
  refuse({parameters: view('float32', 10)}, /^test-haze parameters must have 33 rows/);
  refuse(
    {output: undefined},
    /^test-haze output must supply airlight, extinction, dehazed and validity/
  );
  refuse(
    {output: {...props.output, dehazed: undefined} as unknown as GPUImageHazeFitProps['output']},
    /^test-haze output.dehazed must supply a packed float32x3 view/
  );
  refuse(
    {output: {...props.output, airlight: props.output.extinction}},
    /^test-haze .*airlight.*extinction.*aligned binding byte ranges must not overlap/
  );
  refuse(
    {output: {...props.output, validity: props.mask}},
    /^test-haze outputs must not share buffers with inputs: output.validity conflicts with mask/
  );
  refuse(
    {output: {...props.output, status: null} as unknown as GPUImageHazeFitProps['output']},
    /^test-haze output.status must map supported names/
  );
  refuse(
    {output: {...props.output, status: {complete: view('uint32', 2)}}},
    /^test-haze output.status.complete must have 1 rows/
  );
  const unknownStatus = {...props.output.status, overflow: view('uint32', 1)};
  refuse(
    {output: {...props.output, status: unknownStatus}},
    /^test-haze output.status.overflow must be one of/
  );
  const copyOnly = graph.createTransientBuffer({
    id: 'copy-only',
    byteLength: 48,
    usage: Buffer.COPY_DST
  });
  refuse(
    {mask: graph.createDataView(copyOnly, {format: 'uint32', length: 12})},
    /^test-haze mask buffer usage must include Buffer.STORAGE/
  );
});

it('accepts a float32 NaN nodata sentinel', () => {
  const {props} = makeProps();
  expect(
    () =>
      new GPUImageHazeFit({
        ...props,
        range: {...props.range, noDataValue: NaN}
      })
  ).not.toThrow();
});

it('preflights device storage and dispatch before declaring graph work', () => {
  const context = makeProps();
  const {props} = context;
  const originalLimits = props.device.limits;
  const graphSizes = () => getAuditResourceCounts(context);
  const before = graphSizes();
  for (const [patch, expected] of [
    [
      {maxStorageBuffersPerShaderStage: 6},
      /^test-haze device.limits.maxStorageBuffersPerShaderStage must be at least 7/
    ],
    [
      {maxComputeWorkgroupSizeX: 64},
      /^test-haze device workgroup size X and invocations per workgroup must be at least 256/
    ],
    [
      {maxComputeWorkgroupSizeY: 4},
      /^test-haze device.limits.maxComputeWorkgroupSizeY must be at least 8/
    ],
    [{maxComputeWorkgroupsPerDimension: 2}, /^test-haze percentile histogram clear workgroups/],
    [
      {maxStorageBufferBindingSize: 100000},
      /^test-haze percentile histogram scratch needs 150528 bytes in one binding/
    ],
    [{maxBufferSize: 100000}, /^test-haze percentile histogram scratch bytes.*100000/],
    [{maxComputeWorkgroupStorageSize: 200}, /^test-haze device workgroup scratch bytes.*200/]
  ] as const) {
    Object.defineProperty(props.device, 'limits', {
      configurable: true,
      value: {...originalLimits, ...patch}
    });
    expect(() => new GPUImageHazeFit(props)).toThrow(expected);
    expect(graphSizes()).toEqual(before);
  }
  Object.defineProperty(props.device, 'limits', {configurable: true, value: originalLimits});
});

it('preflights the aligned byte range of a packed RGB subview', () => {
  const {props, graph, buffer} = makeProps();
  const originalLimits = props.device.limits;
  const alignedStart = 400 * 1024;
  const prefixBytes = Float32Array.BYTES_PER_ELEMENT;
  const length = props.output.dehazed.length;
  const bindingBytes = prefixBytes + length * 3 * Float32Array.BYTES_PER_ELEMENT;
  const dehazed = graph.createDataView(buffer(alignedStart + bindingBytes), {
    format: 'float32x3',
    length,
    byteOffset: alignedStart + prefixBytes
  });
  const createContributor = () =>
    new GPUImageHazeFit({...props, output: {...props.output, dehazed}});

  try {
    Object.defineProperty(props.device, 'limits', {
      configurable: true,
      value: {...originalLimits, maxStorageBufferBindingSize: bindingBytes - 1}
    });
    expect(createContributor).toThrow(
      /^test-haze output.dehazed needs 148 bytes in one binding \(limit 147\)/
    );
    Object.defineProperty(props.device, 'limits', {
      configurable: true,
      value: {...originalLimits, maxStorageBufferBindingSize: alignedStart - 1}
    });
    expect(createContributor).not.toThrow();
  } finally {
    Object.defineProperty(props.device, 'limits', {configurable: true, value: originalLimits});
  }
});

it('snapshots caller port maps, stays within its node budget, and gates each refinement round', () => {
  const {props, graph, view} = makeProps();
  const contributor = new GPUImageHazeFit({...props, maximumIterations: 32});
  const badView = view('float32', 1);
  props.image.red.storage.values = badView;
  props.grid.width = 99;
  props.output.airlight = badView;
  props.output.status.complete = view('uint32', 2);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.filter(node => node.workload?.operation === 'GPUHistogram')).toHaveLength(2);
  expect(nodes.some(node => node.id.endsWith('expand-depth-edges'))).toBe(true);
  const gated = nodes.filter(node => /-(score|refine)-extinction-/.test(node.id));
  expect(gated).toHaveLength(64);
  for (const node of gated) expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(sources.find(kernel => kernel.id.endsWith('depth-edges'))?.constants['IMAGE_WIDTH']).toBe(
    4
  );
  expect(sources.filter(kernel => kernel.id.endsWith('-select'))).toHaveLength(25);
  for (const kernel of new Map(sources.map(entry => [entry.source, entry])).values()) {
    expect(kernel.source, kernel.id).not.toContain('${');
    expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
  }
});

function dispatchHazeKernel(
  kernel: RecordedGPUKernelSource,
  invocationCount: number,
  bindings: (Float32Array | Uint32Array)[],
  lanes = invocationCount
) {
  // Dispatch only live lanes and remove the phony assignments unsupported by the interpreter.
  const source = kernel.source
    .replace(/^\s*_\s*=[^;]*;/gm, '')
    .replace('@workgroup_size(64)', `@workgroup_size(${lanes})`);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
    kernel.entryPoint,
    [1, 1, 1],
    {0: Object.fromEntries(bindings.map((binding, index) => [index, binding]))},
    {constants: {...kernel.constants, INVOCATION_COUNT: invocationCount}}
  );
}

it('executes emitted radix selection with shared first-digit ranks and distinct later prefixes', () => {
  const {props, graph} = makeProps();
  const nodes = new GPUImageHazeFit(props).getCommandNodes(graph);
  const rankState = Uint32Array.of(0, 0, 0, 1, 0, 2, 0, 3);
  const histogram = new Uint32Array(4 * 256);
  histogram[59] = 1;
  histogram[62] = 3;
  histogram[512 + 60] = 1;
  histogram[512 + 62] = 3;
  const selectDigit = (digitShift: number) => {
    const [kernel] = getGPUCommandNodeKernelSources(
      nodes.filter(node => node.id.endsWith(`rgb-digit-${digitShift}-select`))
    );
    dispatchHazeKernel(kernel, 4, [rankState, histogram]);
  };
  selectDigit(24);
  expect([...rankState]).toEqual([59 << 24, 0, 62 << 24, 0, 62 << 24, 1, 62 << 24, 2]);

  histogram.fill(0);
  histogram[47] = 1;
  histogram[256 + 15] = 3;
  histogram[512 + 87] = 2;
  histogram[768 + 91] = 3;
  selectDigit(16);
  expect([...rankState]).toEqual([
    (59 << 24) + (47 << 16),
    0,
    (62 << 24) + (15 << 16),
    0,
    (62 << 24) + (87 << 16),
    1,
    (62 << 24) + (91 << 16),
    2
  ]);
});

it('keeps the lowest luminance bits in the measured sky median', () => {
  const result = computeImageHazeFitReference(makeLuminanceCollisionHazeScene());
  expect(result.skySampleCount).toBe(12);
  expect(result.airlight).toEqual([7152 / 2 ** 24, 0, 2 ** -60]);
});

it('refines extinction below the score rounding floor when airlight leaves model residuals', () => {
  const {props, graph} = makeProps();
  const nodes = new GPUImageHazeFit({...props, maximumIterations: 1}).getCommandNodes(graph);
  const [kernel] = getGPUCommandNodeKernelSources(
    nodes.filter(node => node.id.endsWith('-refine-extinction-0'))
  );
  const parameters = getGPUImageHazeFitParameterValues();
  const airlight = Math.fround(0.94);
  const prior = Math.fround(0.05);
  const distances = [145, 255, 420, 655, 1000, 1610, 2580, 4000, 6300, 9500];
  const weights = Float32Array.of(10, 12, 12, 12, 12, 0.65, 12, 10, 5, 2);
  const table = new Float32Array(24 * 7);
  const bands = distances.map((range, index) => {
    const dark = range === 1610 ? 0.2 : 0.04;
    const response = Math.fround(0.85 + (dark - 0.85) * Math.exp(-0.00031 * range));
    const weight = weights[index];
    table.set([range, range, range, weight, response, 0, 0], index * 7);
    return {ranges: [range], values: [response], weight};
  });
  const state = new Float32Array(15);
  state[3] = airlight;
  state[6] = prior;
  const packedWeights = new Float32Array(24);
  packedWeights.set(weights);
  const minimumLog = Math.log(parameters[3]);
  const logSpan = Math.log(parameters[4]) - minimumLog;
  const scores = Float32Array.from(
    {length: 65},
    (_, candidate) =>
      evaluateHazeChannelReference(
        bands,
        0,
        [...weights],
        airlight,
        prior,
        Math.exp(minimumLog + (logSpan * candidate) / 64)
      ).objective
  );
  const coefficients = new Float32Array(2);
  dispatchHazeKernel(kernel, 1, [parameters, state, table, packedWeights, scores, coefficients]);
  const expected = solveHazeChannelReference(
    bands,
    0,
    [...weights],
    airlight,
    prior,
    parameters[3],
    parameters[4]
  );
  expect(
    Math.abs(coefficients[0] - expected.extinction),
    `extinction ${coefficients[0]} vs ${expected.extinction}`
  ).toBeLessThanOrEqual(5e-10);
  expect(Math.abs(coefficients[1] - expected.dark)).toBeLessThanOrEqual(3e-7);
});

it('keeps distinguishable emitted scores for optically thick and optically thin bands', () => {
  const {props, graph} = makeProps();
  const [scoreKernel, refineKernel] = getGPUCommandNodeKernelSources(
    new GPUImageHazeFit({...props, maximumIterations: 1})
      .getCommandNodes(graph)
      .filter(node => /-(score|refine)-extinction-0$/.test(node.id))
  );
  const thin = makeOpticallyThinHazeScene();
  const thick = makeSmallDenominatorHazeScene();
  for (const scene of [thin, thick]) {
    const state = new Float32Array(15);
    state[3] = scene.image[0][0];
    state[6] = -1;
    const bands = new Float32Array(24 * 7);
    const weights = new Float32Array(24);
    const weight = Math.sqrt(scene.width);
    for (let band = 0; band < 3; band++) {
      const pixel = (band + 1) * scene.width;
      const distance = scene.range[pixel];
      bands.set([distance, distance, distance, weight, scene.image[0][pixel], 0, 0], 7 * band);
      weights[band] = weight;
    }
    const scores = new Float32Array(65).fill(Infinity);
    const bindings = [scene.parameters, state, bands, weights, scores];
    for (const candidate of [0, 44, 64]) {
      // Pin the sample index so the interpreter only needs to execute a single score lane.
      dispatchHazeKernel(
        {
          ...scoreKernel,
          source: scoreKernel.source.replace(
            'let index = workgroupIndex * 64u + localInvocationIndex;',
            `let index = ${candidate}u;`
          )
        },
        65,
        bindings,
        1
      );
    }
    expect(scores[0]).toBeGreaterThan(scores[44]);
    if (scene === thick) {
      expect(scores[44]).toBeGreaterThan(scores[64]);
      const coefficients = new Float32Array(2);
      dispatchHazeKernel(refineKernel, 1, [...bindings, coefficients]);
      expect(coefficients[0]).toBe(thick.parameters[4]);
      expect(coefficients[1]).toBe(0);
    } else {
      expect(scores[64]).toBeGreaterThan(scores[44]);
    }
  }
});

it('packs finite, representable parameters and refuses malformed bounds with named errors', () => {
  expect(getGPUImageHazeFitParameterValues()).toHaveLength(GPU_IMAGE_HAZE_FIT_PARAMETER_LENGTH);
  for (const [options, expected] of [
    [{minimumRange: 0}, /parameters.minimumRange/],
    [{maximumRange: 1e40}, /parameters.maximumRange/],
    [{maximumRange: 200}, /parameters.maximumRange must have a greater float32 log/],
    [{minimumTransmission: 0}, /parameters.minimumTransmission/],
    [{minimumExtinction: -1}, /parameters.minimumExtinction/],
    [{maximumExtinction: 1001}, /parameters.maximumExtinction/],
    [{maximumExtinction: 1e-7}, /parameters.maximumExtinction must have a greater float32 log/],
    [{minimumSkyCount: 0}, /parameters.minimumSkyCount/],
    [{minimumBandCount: 1.25}, /parameters.minimumBandCount/],
    [{minimumTailCount: 2 ** 24 + 1}, /parameters.minimumTailCount/],
    [{maximumLogRangeJump: -1}, /parameters.maximumLogRangeJump/],
    [{fitTolerance: Infinity}, /parameters.fitTolerance/]
  ] satisfies [GPUImageHazeFitParameterOptions, RegExp][]) {
    expect(() => getGPUImageHazeFitParameterValues(options)).toThrow(/^image-haze-fit /);
    expect(() => getGPUImageHazeFitParameterValues(options)).toThrow(expected);
  }
});

it('recovers a known Koschmieder curve with independent channel tails and preserves source ordering', () => {
  const scene = makeHazeScene();
  const reference = computeImageHazeFitReference(scene);
  expect(reference.skySampleCount).toBe(56);
  expect(reference.bandCount).toBe(10);
  expect(reference.status).toEqual({
    complete: 1,
    approximation: 1,
    iterationCount: 2,
    converged: 1,
    iterationLimitReached: 0,
    invalidCount: 2
  });
  for (const [channel, expected] of scene.trueExtinction.entries()) {
    expect(Math.abs(reference.airlight[channel] - scene.trueAirlight[channel])).toBeLessThan(1e-6);
    expect(Math.abs(reference.extinction[channel] / expected - 1)).toBeLessThan(2e-5);
    expect(reference.darkRadiance[channel]).toBeCloseTo(0.04, 5);
  }
  // The masked sample still dehazes and sits on the same row as the input.
  const masked = scene.width * 6 + 20;
  for (let channel = 0; channel < 3; channel++) {
    const offset = 3 * masked + channel;
    expect(reference.dehazed[offset]).toBeCloseTo(scene.radiance[offset], 5);
  }
  const missing = scene.width * 10 + 16;
  expect(reference.validity[missing]).toBe(0);
  expect(reference.dehazed[3 * missing]).toBeNaN();
  const far = scene.range.length - 1;
  expect(reference.dehazed[3 * far + 2]).toBeCloseTo(scene.trueAirlight[2], 4);
});

it('uses a bounded robust fit, falls back through all sky, and leaves an unsupported fit undefined', () => {
  const scene = makeHazeScene(true);
  const first = computeImageHazeFitReference({...scene, maximumIterations: 1});
  const robust = computeImageHazeFitReference(scene);
  const error = (extinction: number[]) =>
    extinction.reduce(
      (total, value, channel) => total + Math.abs(value / scene.trueExtinction[channel] - 1),
      0
    );
  expect(error(robust.extinction)).toBeLessThan(error(first.extinction));
  expect(first.status.iterationLimitReached).toBe(1);
  expect(first.status.iterationCount).toBe(1);
  expect(first.status.converged).toBe(0);

  scene.skyMask.fill(0);
  const allSky = computeImageHazeFitReference(scene);
  expect(allSky.skySampleCount).toBeGreaterThan(0);
  expect(allSky.airlight[0]).toBeCloseTo(scene.trueAirlight[0] + 0.09, 5);

  scene.mask.fill(0);
  const unsupported = computeImageHazeFitReference(scene);
  expect(unsupported.airlight).toEqual([0.62, 0.7, 0.8]);
  expect(unsupported.bandCount).toBe(0);
  expect(unsupported.skySampleCount).toBe(0);
  expect(unsupported.status.complete).toBe(0);
  expect(unsupported.status.iterationCount).toBe(0);
  expect(unsupported.extinction.every(Number.isNaN)).toBe(true);
  expect(unsupported.validity[0]).toBe(1);
  expect(unsupported.validity[4 * scene.width]).toBe(0);
});

it('distinguishes dilation from the direct edge test and the transmission floor from a raw inverse', () => {
  const edgeScene = makeHazeEdgeScene();
  const clean = computeImageHazeFitReference(edgeScene);
  const contaminated = computeImageHazeFitReference({...edgeScene, depthEdgeRadius: 0});
  expect(clean.bandCount).toBe(10);
  expect(clean.status.iterationCount).toBe(4);
  expect(clean.status.iterationLimitReached).toBe(1);
  expect(Number.isFinite(clean.extinction[2])).toBe(true);
  expect(
    Number.isNaN(contaminated.extinction[2]) ||
      Math.abs(clean.extinction[2] - contaminated.extinction[2]) > 1e-5
  ).toBe(true);

  const scene = makeHazeScene();
  const pixel = 13 * scene.width + 23;
  const blueOffset = 3 * pixel + 2;
  const airlight = scene.trueAirlight[2];
  const floored = airlight + (scene.image[2][pixel] - airlight) / 0.12;
  expect(computeImageHazeFitReference(scene).dehazed[blueOffset]).toBeCloseTo(floored, 5);
  const parameters = scene.parameters.slice();
  parameters[2] = 0.01;
  const inverted = computeImageHazeFitReference({...scene, parameters}).dehazed[blueOffset];
  expect(inverted).toBeCloseTo(scene.radiance[blueOffset], 5);
  expect(Math.abs(inverted - floored)).toBeGreaterThan(0.2);
});

it('distinguishes the close sky and percentile values in the float64 reference', () => {
  const sky = computeImageHazeFitReference(makeCloseLuminanceSkyScene());
  expect(sky.skySampleCount).toBe(12);
  expect(sky.airlight[1]).toBe(0);

  const adjacent = computeImageHazeFitReference(makeAdjacentPercentileScene());
  expect(adjacent.bandCount).toBe(0);
  expect(adjacent.extinction).toEqual([NaN, NaN, NaN]);
  expect(adjacent.status.complete).toBe(0);
});

it('separates transmission insensitivity from Rigi’s small-denominator rule', () => {
  const insensitive = makeInsensitiveHazeScene();
  const rejected = computeImageHazeFitReference(insensitive);
  expect(rejected.bandCount).toBe(3);
  expect(rejected.airlight[0]).toBeCloseTo(0.8, 6);
  expect(rejected.extinction).toEqual([NaN, NaN, NaN]);
  expect(rejected.status.iterationCount).toBe(0);
  expect(rejected.validity.slice(insensitive.width).every(value => value === 0)).toBe(true);

  const lowDenominator = makeSmallDenominatorHazeScene();
  const minimumExtinction = lowDenominator.parameters[3];
  const denominator = [1600, 2500, 4000].reduce(
    (total, distance) => total + 10 * Math.exp(-2 * minimumExtinction * distance),
    0
  );
  expect(denominator).toBeLessThan(1e-12);
  const nearestTransmission = Math.exp(-minimumExtinction * 1600);
  expect(10 * nearestTransmission * (0.9 - 0.8 * (1 - nearestTransmission))).toBeGreaterThan(1e-12);
  const accepted = computeImageHazeFitReference(lowDenominator);
  expect(accepted.status.iterationCount).toBe(1);
  expect(accepted.darkRadiance).toEqual([0, 0, 0]);
  for (const extinction of accepted.extinction) {
    expect(extinction).toBeCloseTo(lowDenominator.parameters[4], 15);
  }
});

it('withholds an airlight-only prediction and fits optically thin observations', () => {
  const flat = makeFlatObjectiveHazeScene();
  const bands = [1, 2, 3].map(row => {
    const pixel = flat.width * row;
    return {ranges: [flat.range[pixel]], values: [flat.image[0][pixel]], weight: 8};
  });
  for (const extinction of [flat.parameters[3], 1e-5, flat.parameters[4]]) {
    const profiled = evaluateHazeChannelReference(bands, 0, [8, 8, 8], 0.5, -1, extinction);
    expect(profiled.dark).toBe(0.5);
    expect(profiled.objective).toBe(1.5);
  }
  const withheld = computeImageHazeFitReference(flat);
  expect(withheld.bandCount).toBe(3);
  expect(withheld.airlight).toEqual([0.5, 0.5, 0.5]);
  expect(withheld.extinction).toEqual([NaN, NaN, NaN]);
  expect(withheld.status.complete).toBe(0);
  expect(withheld.validity.slice(flat.width).every(value => value === 0)).toBe(true);

  const thin = makeOpticallyThinHazeScene();
  const fitted = computeImageHazeFitReference(thin);
  expect(fitted.status.complete).toBe(1);
  expect(fitted.validity.every(value => value === 1)).toBe(true);
  for (const extinction of fitted.extinction) {
    expect(Math.abs(extinction - thin.trueExtinction)).toBeLessThan(3e-15);
  }
});

it('loads only certified camera misses as sky and discards an incomplete camera frame', () => {
  const {props, graph, view} = makeProps();
  const [kernel] = getGPUCommandNodeKernelSources(
    new GPUImageHazeFit({...props, cameraRangeComplete: view('uint32', 1)})
      .getCommandNodes(graph)
      .filter(node => node.id.endsWith('-load-band-3'))
  );
  const samples = new Float32Array(16);
  const complete = Uint32Array.of(1);
  const bindings = [
    Float32Array.of(Infinity, Infinity, 4000, Infinity),
    samples,
    Uint32Array.of(1, 1, 1, 0),
    complete,
    Uint32Array.of(1, 0, 0, 1)
  ];
  const ranges = () => [samples[3], samples[7], samples[11], samples[15]];
  dispatchHazeKernel(kernel, 4, bindings);
  expect(ranges()).toEqual([0, -1, 4000, -1]);
  complete[0] = 0;
  dispatchHazeKernel(kernel, 4, bindings);
  expect(ranges()).toEqual([-1, -1, -1, -1]);
});

it('keeps calibrated terrain RGB exact at a transmission floor of one', () => {
  const {props, graph} = makeProps();
  const [kernel] = getGPUCommandNodeKernelSources(
    new GPUImageHazeFit(props).getCommandNodes(graph).filter(node => node.id.endsWith('-dehaze'))
  );
  const scene = makeIdentityFloorHazeScene();
  const state = new Float32Array(15);
  state[1] = 1;
  state.fill(0.75, 3, 6);
  state[7] = state[9] = state[11] = 0.0003;
  state[13] = state[14] = 1;
  const dehazed = new Float32Array(3);
  const validity = new Uint32Array(1);
  dispatchHazeKernel(kernel, 1, [
    state,
    scene.parameters,
    Float32Array.of(...scene.intensity, scene.range[scene.pixel]),
    dehazed,
    validity
  ]);
  expect(validity[0]).toBe(1);
  expect(Array.from(dehazed)).toEqual(scene.intensity);
});

it('classifies the adjacent float32 range words on the correct sides of an exact edge', () => {
  const {props, graph} = makeProps();
  const [kernel] = getGPUCommandNodeKernelSources(
    new GPUImageHazeFit(props)
      .getCommandNodes(graph)
      .filter(node => node.id.endsWith('-classify-samples'))
  );
  const {parameters} = makeBoundaryHazeScene();
  expect(Array.from(parameters.slice(10))).toEqual(
    Array.from({length: 23}, (_, index) => 2 ** (index + 1))
  );
  const fractional = getGPUImageHazeFitParameterValues({minimumRange: 1, maximumRange: 4});
  const words = new Uint32Array(fractional.buffer);
  const previous = new Float32Array(Uint32Array.of(words[10] - 1).buffer)[0];
  expect(previous).toBeLessThan(2 ** (1 / 12));
  expect(fractional[10]).toBeGreaterThanOrEqual(2 ** (1 / 12));
  const samples = Float32Array.of(
    0.2,
    0.2,
    0.2,
    8 - 2 ** -21,
    0.2,
    0.2,
    0.2,
    8,
    0.2,
    0.2,
    0.2,
    8 + 2 ** -20
  );
  const groups = new Uint32Array(3);
  dispatchHazeKernel(kernel, 3, [
    samples,
    parameters,
    new Uint32Array(3),
    groups,
    Uint32Array.of(1, 1, 1),
    new Uint32Array(3)
  ]);
  expect(Array.from(groups)).toEqual([2, 3, 3]);
});

it('keeps the known extinction for dim RGB and for different red and green tail ranges', () => {
  const dim = makeHazeScene();
  for (const channel of dim.image) channel.set(channel.map(value => value * 1e-5));
  const dimResult = computeImageHazeFitReference(dim);
  expect(dimResult.status.complete).toBe(1);
  const mixed = makeMixedDistanceHazeScene();
  const mixedResult = computeImageHazeFitReference(mixed);
  expect(mixedResult.bandCount).toBe(8);
  for (const [channel, expected] of dim.trueExtinction.entries()) {
    expect(Math.abs(dimResult.extinction[channel] - expected)).toBeLessThan(3e-8);
    expect(Math.abs(mixedResult.extinction[channel] - mixed.trueExtinction[channel])).toBeLessThan(
      3e-8
    );
  }
});
