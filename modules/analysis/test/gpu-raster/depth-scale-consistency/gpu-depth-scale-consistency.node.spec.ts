// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  DEPTH_SCALE_AFFINE_CONDITIONING,
  DEPTH_SCALE_AFFINE_VOTE_DECLARATIONS,
  DEPTH_SCALE_CLASSIFY_DECLARATIONS,
  DEPTH_SCALE_COMMIT_DECLARATIONS,
  DEPTH_SCALE_FILTER_DECLARATIONS,
  DEPTH_SCALE_SUPPORT_DECLARATIONS,
  DEPTH_SCALE_VOTE_DECLARATIONS,
  getDepthScaleApplyBody,
  getDepthScaleClassifyBody,
  getDepthScaleCommitBody,
  getDepthScaleDepthDeclarations,
  getDepthScaleFilterBody,
  getDepthScaleLogVoteBody,
  getDepthScaleSupportBody
} from '../../../src/raster-analysis/depth-scale-consistency/depth-scale-consistency-kernels';
import {
  DEPTH_SCALE_PARAMETER_COUNT,
  GPUDepthScaleConsistency,
  getGPUDepthScaleConsistencyParameterValues,
  type GPUDepthScaleConsistencyParameters,
  type GPUDepthScaleConsistencyProps,
  type GPUDepthScaleReference
} from '../../../src/raster-analysis/depth-scale-consistency/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CONDITIONING_AFFINE_FRAME,
  ESTIMATED_POSE,
  INVERSE_DEPTH_FRAMES,
  KNOWN_POSE,
  SCALE_CASE_MODES,
  SCALE_NOISE,
  UNBALANCED_AFFINE_FRAME,
  makeAffineFrame,
  makeScaleFrame,
  referenceDepthScale,
  referencePoseDrift,
  seededDriftPoses,
  seededScaleFrames
} from './depth-scale-consistency-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(sampleCount = 7) {
  const context = createKernelAuditContext('depth-scale');
  const {graph, view, device} = context;
  devices.push(device);
  const scalar = () => view('uint32', 1);
  const band = (count: number) => ({
    id: 'depth',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', count)},
    validity: view('uint32', count)
  });
  const stateHandle = graph.importBuffer({
    id: 'state',
    byteLength: 16,
    usage: Buffer.STORAGE
  });
  const props: GPUDepthScaleConsistencyProps & {
    depth: ReturnType<typeof band>;
  } = {
    id: 'test-scale',
    grid: {width: 5, height: 2},
    depth: band(10),
    reference: {
      layout: 'landmarks',
      pixelRows: view('uint32', sampleCount),
      depth: band(sampleCount),
      weights: view('uint32', sampleCount),
      propagated: scalar(),
      status: {complete: scalar()}
    },
    estimateShift: true,
    parameters: view('float32', DEPTH_SCALE_PARAMETER_COUNT),
    state: graph.createDataView(stateHandle, {format: 'float32', length: 4}),
    estimatedWorldToCamera: {transform: view('float32', 12), validity: scalar()},
    knownWorldToCamera: view('float32', 12),
    output: {
      depth: band(10),
      scale: view('float32', 1),
      variance: view('float32', 1),
      shift: view('float32', 1),
      validity: scalar(),
      inlierCount: scalar(),
      drift: {values: view('float32', 2), validity: scalar()},
      status: {
        complete: scalar(),
        invalidCount: scalar(),
        inputIncomplete: scalar(),
        approximation: scalar()
      }
    }
  };
  return {...context, props, band, scalar};
}

it('refuses malformed layouts, modes, aliases and writable status destinations at construction', () => {
  const {props, view, band, scalar} = fixture();
  const refuse = (replace: Partial<GPUDepthScaleConsistencyProps>, message: string) =>
    expect(
      () => new GPUDepthScaleConsistency({...props, ...replace} as GPUDepthScaleConsistencyProps)
    ).toThrow(`test-scale ${message}`);
  refuse({grid: {width: 4097, height: 1}}, 'grid.width must be an integer in [1, 4096]');
  refuse({grid: {width: 10, height: 0}}, 'grid.height must be an integer in [1, 4096]');
  refuse({estimateShift: 1 as unknown as boolean}, 'estimateShift must be a boolean');
  refuse({inverseDepth: band(10)}, 'exactly one of depth or inverseDepth must be supplied');
  refuse({depth: undefined}, 'exactly one of depth or inverseDepth must be supplied');
  refuse(
    {depth: undefined, inverseDepth: band(9)},
    'inverseDepth.storage.values must have 10 rows'
  );
  refuse(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
    'spatialContext'
  );
  refuse({depth: {...props.depth, scale: 2}}, 'depth.scale and offset must be identity (1 and 0)');
  refuse({depth: {...props.depth, noDataValue: -1}}, 'depth.noDataValue must be undefined');
  refuse({depth: band(9)}, 'depth.storage.values must have 10 rows');
  refuse(
    {depth: {...props.depth, validity: view('uint32', 9)}},
    'depth.validity must have 10 rows'
  );
  refuse(
    {
      depth: {
        ...props.depth,
        storage: {kind: 'buffer', values: view('uint32', 10) as unknown as GraphDataView<'float32'>}
      }
    },
    'depth.storage.values must be'
  );
  refuse(
    {reference: {...props.reference, layout: 'custom'} as unknown as GPUDepthScaleReference},
    'reference.layout must be raster or landmarks'
  );
  refuse(
    {reference: {layout: 'landmarks', depth: band(7)} as GPUDepthScaleReference},
    'reference.pixelRows must be supplied for landmarks'
  );
  refuse(
    {reference: {...props.reference, pixelRows: view('uint32', 1048577)}},
    'reference sample count must be an integer in [1, 1048576]'
  );
  refuse(
    {reference: {layout: 'landmarks', pixelRows: scalar(), depth: band(1)}},
    'affine reference sample count must be an integer in [3, 256]'
  );
  refuse(
    {reference: {layout: 'landmarks', pixelRows: view('uint32', 257), depth: band(257)}},
    'affine reference sample count must be an integer in [3, 256]'
  );
  refuse(
    {reference: {...props.reference, propagated: view('uint32', 2)}},
    'reference.propagated must have 1 rows'
  );
  refuse(
    {reference: {...props.reference, weights: scalar()}},
    'reference.weights must have 7 rows'
  );
  refuse(
    {reference: {...props.reference, status: {complete: view('uint32', 2)}}},
    'reference.status.complete must have 1 rows'
  );
  refuse({parameters: view('float32', 4)}, 'parameters must have 5 rows');
  refuse({state: view('float32', 4)}, 'state must be an imported persistent buffer view');
  refuse({state: view('float32', 3)}, 'state must have 4 rows');
  refuse(
    {output: {...props.output, shift: undefined}},
    'output.shift must be supplied when estimateShift is true'
  );
  refuse(
    {output: {...props.output, depth: {...props.output.depth, validity: undefined!}}},
    'output.depth.validity must be supplied'
  );
  refuse({output: {...props.output, scale: view('float32', 2)}}, 'output.scale must have 1 rows');
  refuse(
    {output: {...props.output, variance: view('float32', 2)}},
    'output.variance must have 1 rows'
  );
  refuse({output: {...props.output, shift: view('float32', 2)}}, 'output.shift must have 1 rows');
  refuse(
    {output: {...props.output, validity: view('uint32', 2)}},
    'output.validity must have 1 rows'
  );
  refuse(
    {output: {...props.output, inlierCount: view('uint32', 2)}},
    'output.inlierCount must have 1 rows'
  );
  refuse(
    {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
    'output.status.complete must have 1 rows'
  );
  expect(
    () =>
      new GPUDepthScaleConsistency({
        ...props,
        output: {...props.output, status: {...props.output.status, overflow: scalar()}}
      } as GPUDepthScaleConsistencyProps)
  ).toThrow(/test-scale .*output\.status\.overflow/);
  refuse(
    {knownWorldToCamera: undefined},
    'estimatedWorldToCamera, knownWorldToCamera and output.drift must be supplied together'
  );
  for (const legacyPoseLength of [7, 16]) {
    refuse(
      {knownWorldToCamera: view('float32', legacyPoseLength)},
      'knownWorldToCamera must have 12 rows'
    );
  }
  refuse(
    {estimatedWorldToCamera: {transform: view('float32', 11), validity: scalar()}},
    'estimatedWorldToCamera.transform must have 12 rows'
  );
  refuse(
    {output: {...props.output, drift: {values: view('float32', 1), validity: scalar()}}},
    'output.drift.values must have 2 rows'
  );
  refuse(
    {output: {...props.output, depth: {...props.output.depth, storage: props.depth.storage}}},
    'outputs must not share buffers with inputs: output.depth.storage.values conflicts with depth.storage.values'
  );
  expect(
    () =>
      new GPUDepthScaleConsistency({
        ...props,
        output: {...props.output, variance: props.output.scale}
      })
  ).toThrow(/test-scale .*output\.(?:scale|variance).*output\.(?:scale|variance)/);
});

it('packs replay parameters in kernel order and refuses unsafe values', () => {
  expect(getGPUDepthScaleConsistencyParameterValues({...SCALE_NOISE, frameGap: 6})).toEqual(
    Float32Array.of(0.25, 0.25, 0.05, 2, 6)
  );
  expect(getGPUDepthScaleConsistencyParameterValues()).toEqual(
    Float32Array.of(0.0001, 0.01, Math.log(1.1), 3, 1)
  );
  const invalid: GPUDepthScaleConsistencyParameters[] = [
    {processNoise: -1},
    {processNoise: Infinity},
    {measurementNoise: 0},
    {inlierLogThreshold: 5},
    {minimumInlierCount: 2.5},
    {minimumInlierCount: 1048577},
    {frameGap: 0},
    {frameGap: 1.5},
    {frameGap: 2 ** 24 + 1}
  ];
  for (const parameters of invalid) {
    const name = Object.keys(parameters)[0];
    expect(() => getGPUDepthScaleConsistencyParameterValues(parameters)).toThrow(
      `depth-scale-consistency ${name} must be`
    );
  }
});

it('declares bounded affine kernels, retains construction fields, and stays within the node estimate', () => {
  const {graph, props, view} = fixture(23);
  const contributor = new GPUDepthScaleConsistency(props);
  const original = props.output.scale;
  props.estimateShift = false;
  props.grid.width = 1;
  props.output.scale = view('float32', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(sources.length).toBeGreaterThan(0);
  for (const {id, source} of sources) {
    expect(new WgslReflect(source).entry.compute, id).toHaveLength(1);
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
  }
  expect(sources.find(({id}) => id === 'test-scale-gather')?.source).toContain('pixelRow >= 10u');
  expect(sources.find(({id}) => id === 'test-scale-log-scale-votes')?.source).toContain(
    'index % 23u'
  );
  expect(sources.find(({id}) => id === 'test-scale-log-scale-median')?.source).toContain('529u');
  expect(sources.find(({id}) => id === 'test-scale-log-scale-median')?.source).toContain(
    'total / 2u + total % 2u'
  );
  expect(sources.find(({id}) => id === 'test-scale-independent-support')?.source).toContain(
    'atomicOr'
  );
  expect(sources.find(({id}) => id === 'test-scale-pose-drift')?.source).toContain(
    'loadKnownWorldToCamera(knownWorldToCameraOffset)'
  );
  expect(sources.some(({id}) => id === 'test-scale-refined-shift-median')).toBe(true);
  expect(nodes.find(({id}) => id === 'test-scale-publish')?.resources).toContainEqual({
    buffer: original,
    usage: 'storage-read-write'
  });
});

it('refuses a storage binding limit before registering scratch handles or nodes', () => {
  const context = fixture();
  const {device, graph, props} = context;
  const contributor = new GPUDepthScaleConsistency(props);
  const before = getAuditResourceCounts(context);
  Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 4});
  expect(() => graph.add(contributor)).toThrow(
    'test-scale graph.device.maxStorageBuffersPerShaderStage must be an integer in [7, 4294967295]'
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('checks the lower weighted median against recognizable selections and exact ties', () => {
  const options = {...SCALE_NOISE, minimumInlierCount: 1};
  const weighted = referenceDepthScale(
    {
      model: [1, 1, 1, 1, 1],
      metric: [0.5, 1, 2, 4, 8],
      weights: [1, 1, 1, 7, 1]
    },
    options
  );
  expect(weighted.scale).toBeCloseTo(4, 12);
  expect(weighted.inlierCount).toBe(1);
  const tie = referenceDepthScale({model: [1, 1], metric: [4, 1], weights: [2, 2]}, options);
  expect(tie.scale).toBe(1);
  expect(tie.inlierCount).toBe(1);
});

it('checks the drift sequence, prediction variance and re-anchored affine shift by hand', () => {
  const first = referenceDepthScale(makeScaleFrame(), SCALE_NOISE);
  expect(first.scale).toBeCloseTo(2, 12);
  expect(first.variance).toBe(0.25);
  expect(first).toMatchObject({inlierCount: 2, invalidCount: 1, complete: 1});
  const next = referenceDepthScale(makeScaleFrame(8), SCALE_NOISE, first.posterior);
  expect(next.scale).toBeCloseTo(2 * 4 ** (2 / 3), 12);
  expect(next.variance).toBeCloseTo(1 / 6, 12);
  const missing = referenceDepthScale(
    {...makeScaleFrame(8), complete: false},
    SCALE_NOISE,
    next.posterior
  );
  expect(missing.scale).toBe(next.scale);
  expect(missing.variance).toBeCloseTo(5 / 12, 12);
  expect(missing).toMatchObject({usable: 1, complete: 0, inputIncomplete: 1, inlierCount: 0});

  const affine = referenceDepthScale(makeAffineFrame(), SCALE_NOISE);
  expect(affine.scale).toBeCloseTo(1, 12);
  expect(affine.shift).toBeCloseTo(10, 12);
  expect(affine.inlierCount).toBe(7);
  expect(affine.depth[5]).toBeNaN();
  const updated = referenceDepthScale(makeAffineFrame(true), SCALE_NOISE, affine.posterior);
  expect(updated.shift).toBeCloseTo(26 - 4 * 4 ** (2 / 3), 12);
  expect(updated.depth[3]).toBeCloseTo(26, 12);
  const [distance, angle] = referencePoseDrift(ESTIMATED_POSE, KNOWN_POSE);
  expect(distance).toBeCloseTo(Math.sqrt(5), 12);
  expect(angle).toBeCloseTo(Math.PI / 2, 12);
});

it('checks the pairwise, inverse-depth, conditioning and malformed-parameter cases by hand', () => {
  const options = {...SCALE_NOISE, minimumInlierCount: 3};
  const unbalanced = referenceDepthScale(UNBALANCED_AFFINE_FRAME, options);
  expect(unbalanced).toMatchObject({inlierCount: 7, complete: 1});
  expect(unbalanced.scale).toBeCloseTo(2, 12);
  expect(unbalanced.shift).toBeCloseTo(3, 12);
  const onlyOneEndpoint = referenceDepthScale(
    {
      model: [1, 1, 1, 2],
      metric: [5, 5, 5, 7],
      estimateShift: true
    },
    options
  );
  expect(onlyOneEndpoint).toMatchObject({inlierCount: 4, complete: 0, usable: 0});
  const reciprocal = referenceDepthScale(INVERSE_DEPTH_FRAMES[0], options);
  expect(reciprocal.depth[0]).toBeCloseTo(1, 12);
  expect(reciprocal.depth[1]).toBeCloseTo(2, 12);
  expect(reciprocal.depth[2]).toBeCloseTo(4, 12);
  const shifted = referenceDepthScale(INVERSE_DEPTH_FRAMES[1], options);
  expect(shifted.scale).toBeCloseTo(0.125, 12);
  expect(shifted.shift).toBeCloseTo(0.125, 12);
  expect(shifted.validity).toEqual([1, 1, 1, 0, 0]);
  const conditioned = referenceDepthScale(CONDITIONING_AFFINE_FRAME, options);
  expect(conditioned).toMatchObject({usable: 0, complete: 0, inlierCount: 2});
  const malformed = referenceDepthScale(makeScaleFrame(8), {...options, processNoise: NaN});
  expect(malformed).toMatchObject({usable: 0, complete: 0, inlierCount: 0});
  expect(malformed.posterior).toBeUndefined();
});

it('uses frame gaps, refuses an invalid certificate and counts unique raster support in the oracle', () => {
  const frame = {model: [1, 2, 3], metric: [2, 4, 6]};
  const seeded = referenceDepthScale(frame, SCALE_NOISE);
  const propagated = referenceDepthScale(
    {...frame, propagated: true},
    {...SCALE_NOISE, processNoise: 0.02, frameGap: 6},
    seeded.posterior
  );
  expect(propagated.variance).toBeCloseTo(0.37, 12);
  expect(propagated.complete).toBe(1);
  const withheld = referenceDepthScale(
    {...frame, complete: 2},
    {...SCALE_NOISE, processNoise: 0.02, frameGap: 5},
    seeded.posterior
  );
  expect(withheld.variance).toBeCloseTo(0.35, 12);
  expect(withheld).toMatchObject({inputIncomplete: 1, inlierCount: 0, complete: 0, usable: 1});
  const duplicate = referenceDepthScale(
    {
      model: [1, 2],
      metric: [5, 7],
      pixelRows: [0, 0, 1, 1],
      estimateShift: true
    },
    SCALE_NOISE
  );
  expect(duplicate).toMatchObject({inlierCount: 2, complete: 0, usable: 0});
});

it('keeps a quarter-metre camera displacement at a large common translation', () => {
  const {graph, props} = fixture();
  const rotation = Math.fround(Math.SQRT1_2);
  const estimate = (origin: number, offset: number) =>
    Float32Array.of(rotation, -rotation, 0, origin, rotation, rotation, 0, offset, 0, 0, 1, 0);
  const nodes = new GPUDepthScaleConsistency(props)
    .getCommandNodes(graph)
    .filter(node => node.id.endsWith('-pose-drift'));
  expect(nodes).toHaveLength(1);
  const memory = createCPUGraphMemory();
  memory.write(props.estimatedWorldToCamera!.validity, Uint32Array.of(1));
  for (const origin of [0, 2 ** 23]) {
    memory.write(props.estimatedWorldToCamera!.transform, estimate(origin, 0.25));
    memory.write(props.knownWorldToCamera!, estimate(origin, 0));
    executeCommandNodesOnCPU(nodes, memory);
    expect(Array.from(memory.readUint32(props.output.drift!.validity))).toEqual([1]);
    const [distance, angle] = memory.readFloat32(props.output.drift!.values);
    // Float32 norm of a quarter-metre vector requires only a few rounded products and a sqrt.
    expect(Math.abs(distance - 0.25)).toBeLessThanOrEqual(1e-6);
    expect(angle).toBe(0);
  }
});

it('uses the quarter Kalman gain on a propagated affine intercept', () => {
  const frame = {
    model: [1, 2, 3],
    metric: [2, 3, 4],
    propagated: true,
    estimateShift: true
  };
  const noise = {...SCALE_NOISE, processNoise: 0, measurementNoise: 0.75};
  const result = referenceDepthScale(frame, noise, {
    logScale: 0,
    shift: 0,
    variance: 0.25
  });
  expect(result).toMatchObject({
    scale: 1,
    shift: 0.25,
    variance: 0.25,
    complete: 1
  });
  expect(result.posterior).toEqual({
    logScale: 0,
    shift: 0.25,
    variance: 0.25
  });
});

it('enforces the inclusive scale ceiling even when subtracting the rounded logs loses a ULP', () => {
  const source = `
    @group(0) @binding(0) var<storage, read> records: array<f32>;
    @group(0) @binding(1) var<storage, read_write> keys: array<u32>;
    @group(0) @binding(2) var<storage, read_write> voteWeights: array<u32>;
    @group(0) @binding(3) var<storage, read> parameters: array<f32>;
    const parametersOffset = 0u;
    const recordsOffset = 0u;
    const keysOffset = 0u;
    const voteWeightsOffset = 0u;
    ${DEPTH_SCALE_VOTE_DECLARATIONS}
    @compute @workgroup_size(1)
    fn main(@builtin(global_invocation_id) invocation: vec3u) {
      let index = invocation.x;
      ${getDepthScaleLogVoteBody(1, false)}
    }
  `;
  expect(
    Math.fround(Math.fround(Math.log(13_000_000)) - Math.fround(Math.log(13)))
  ).toBeGreaterThan(Math.fround(Math.log(1_000_000)));
  const weights = Uint32Array.of(99, 99);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', 2, {
    0: {
      0: Float32Array.of(13, 13_000_000, 1, 0, 13, 13_000_064, 1, 1),
      1: new Uint32Array(2),
      2: weights,
      3: Float32Array.of(0, 0.25, 0.05, 1, 1)
    }
  });
  expect(Array.from(weights)).toEqual([1, 0]);
});

it.each(
  SCALE_CASE_MODES
)('matches 24 analytic scale fits with shift=$estimateShift inverse=$inverse landmarks=$landmarks', mode => {
  for (const {frame, expected} of seededScaleFrames(mode)) {
    const actual = referenceDepthScale(frame, SCALE_NOISE);
    // The inputs are exact dyadics or their float64 reciprocals. A few operations
    // over well-separated samples keep double-precision error below 128 epsilons.
    for (const name of ['scale', 'shift', 'variance'] as const) {
      expect(Math.abs(actual[name] - expected[name])).toBeLessThanOrEqual(128 * Number.EPSILON);
    }
    for (const [index, value] of expected.depth.entries()) {
      if (Number.isNaN(value)) expect(actual.depth[index]).toBeNaN();
      else
        expect(Math.abs(actual.depth[index] - value)).toBeLessThanOrEqual(
          128 * Number.EPSILON * Math.max(1, value)
        );
    }
    expect(actual).toMatchObject({
      validity: expected.validity,
      usable: 1,
      inlierCount: 4,
      invalidCount: expected.invalidCount,
      inputIncomplete: 0,
      approximation: expected.approximation,
      complete: 1
    });
  }
});

it.each([
  {capacity: 256, estimateShift: true},
  {capacity: 2 ** 20, estimateShift: false}
])('constructs exactly $capacity samples and rejects the next row without touching the graph', ({
  capacity,
  estimateShift
}) => {
  const {graph, device, props, view, band} = fixture(capacity);
  const original = getAuditResourceCounts({graph, device});
  const contributor = new GPUDepthScaleConsistency({...props, estimateShift});
  const largerReference = {
    layout: 'landmarks' as const,
    pixelRows: view('uint32', capacity + 1),
    depth: band(capacity + 1)
  };
  const withExtraInputs = getAuditResourceCounts({graph, device});
  expect(withExtraInputs).not.toEqual(original);
  expect(
    () => new GPUDepthScaleConsistency({...props, reference: largerReference, estimateShift})
  ).toThrow(
    estimateShift
      ? 'test-scale affine reference sample count must be an integer in [3, 256]'
      : 'test-scale reference sample count must be an integer in [1, 1048576]'
  );
  expect(getAuditResourceCounts({graph, device})).toEqual(withExtraInputs);
  expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
});

it('matches 24 signed quarter-turn poses against their camera-center and angle construction', () => {
  for (const {estimated, known, distance, angle} of seededDriftPoses()) {
    const result = referencePoseDrift(estimated, known);
    expect(result).toEqual([distance, angle]);
  }
});

it('packs independent float32 words for 24 valid noise and frame-gap combinations', () => {
  const noiseValues = [0, 0.25, 1];
  const gapValues = [1, 7, 2 ** 24];
  for (let index = 0; index < 24; index++) {
    const noise = {
      processNoise: noiseValues[index % 3],
      measurementNoise: index % 2 ? 1 : Math.fround(1e-8),
      inlierLogThreshold: index % 4 ? index / 8 : Math.fround(1e-6),
      minimumInlierCount: index % 5 ? index + 1 : 2 ** 20,
      frameGap: gapValues[Math.floor(index / 3) % 3]
    };
    expect(getGPUDepthScaleConsistencyParameterValues(noise)).toEqual(
      Float32Array.of(
        noise.processNoise,
        noise.measurementNoise,
        noise.inlierLogThreshold,
        noise.minimumInlierCount,
        noise.frameGap
      )
    );
  }
});

it('names scalar, band, drift and status row limits at construction', () => {
  const {props, band, view} = fixture();
  const longInteger = view('uint32', 2);
  const longFloat = view('float32', 2);
  const reject = (changes: Partial<GPUDepthScaleConsistencyProps>, suffix: string) =>
    expect(
      () => new GPUDepthScaleConsistency({...props, ...changes} as GPUDepthScaleConsistencyProps)
    ).toThrow(`test-scale ${suffix}`);
  for (const name of ['scale', 'shift', 'variance'] as const) {
    reject({output: {...props.output, [name]: longFloat}}, `output.${name} must have 1 rows`);
  }
  for (const name of ['inlierCount', 'validity'] as const) {
    reject({output: {...props.output, [name]: longInteger}}, `output.${name} must have 1 rows`);
  }
  for (const name of ['complete', 'invalidCount', 'inputIncomplete', 'approximation'] as const) {
    reject(
      {output: {...props.output, status: {...props.output.status, [name]: longInteger}}},
      `output.status.${name} must have 1 rows`
    );
  }
  reject({grid: undefined as never}, 'grid must supply width and height');
  reject({reference: undefined as never}, 'reference must supply a depth band');
  reject({output: undefined as never}, 'output must supply depth, scale, variance');
  reject(
    {output: {...props.output, status: undefined as never}},
    'output.status must supply complete'
  );
  reject({depth: {...props.depth, storage: null as never}}, 'depth must be a float32 buffer band');
  reject(
    {output: {...props.output, depth: {...band(10), validity: longInteger}}},
    'output.depth.validity must have 10 rows'
  );
  reject(
    {reference: {...props.reference, depth: {...band(7), validity: longInteger}}},
    'reference.depth.validity must have 7 rows'
  );
  reject(
    {estimatedWorldToCamera: {...props.estimatedWorldToCamera!, validity: longInteger}},
    'estimatedWorldToCamera.validity must have 1 rows'
  );
  reject(
    {output: {...props.output, drift: {...props.output.drift!, validity: longInteger}}},
    'output.drift.validity must have 1 rows'
  );
});

function executeScalePass(
  declarations: string,
  body: string,
  inputs: Record<string, Float32Array | Uint32Array>,
  outputs: Record<string, Float32Array | Uint32Array>,
  count = 1
) {
  const ports = Object.entries({...inputs, ...outputs});
  const bindings = ports.map(([name, data], index) => {
    const access = name in outputs ? 'read_write' : 'read';
    const type =
      name === 'pairSupport' && access === 'read_write'
        ? 'atomic<u32>'
        : data instanceof Float32Array
          ? 'f32'
          : 'u32';
    return `@group(0) @binding(${index}) var<storage, ${access}> ${name}: array<${type}>;
      const ${name}Offset = 0u;`;
  });
  const source = `
    ${bindings.join('\n')}
    ${declarations}
    @compute @workgroup_size(1)
    fn main(@builtin(global_invocation_id) invocation: vec3u) {
      let index = invocation.x;
      ${body}
    }
  `;
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', count, {
    0: ports.map(([, data]) => data)
  });
}

it('retains a sub-metre affine shift after blending a large prior with nearly unit gain', () => {
  const prior = -8388607.5;
  const measurementVariance = 2 ** -24;
  const predictedVariance = 1 - measurementVariance;
  const observation = 0.625;
  const expectedShift = Math.fround(
    (prior * measurementVariance + observation * predictedVariance) /
      (measurementVariance + predictedVariance)
  );
  const state = Float32Array.of(0, predictedVariance, prior, 1);
  const filtered = new Float32Array(7).fill(NaN);
  executeScalePass(
    DEPTH_SCALE_FILTER_DECLARATIONS,
    getDepthScaleFilterBody(true, true),
    {
      state,
      rawLogScale: Float32Array.of(0),
      inlierCount: Uint32Array.of(3),
      propagated: Uint32Array.of(1),
      pairSupport: Uint32Array.of(1, 3),
      parameters: Float32Array.of(0, measurementVariance, 0.05, 3, 1)
    },
    {filtered}
  );
  const result = new Float32Array(5).fill(NaN);
  executeScalePass(
    DEPTH_SCALE_COMMIT_DECLARATIONS,
    getDepthScaleCommitBody(true),
    {
      filtered,
      refinedShift: Float32Array.of(observation)
    },
    {state, result}
  );
  const correctedDepth = new Float32Array(3);
  const correctedValidity = new Uint32Array(3);
  executeScalePass(
    getDepthScaleDepthDeclarations(true) + DEPTH_SCALE_AFFINE_CONDITIONING,
    getDepthScaleApplyBody(false, true, false),
    {modelDepth: Float32Array.of(0, 1, 2), result},
    {correctedDepth, correctedValidity},
    3
  );
  // The prior product is exact. Rounding the other product near 0.625 costs at
  // most 2^-25, even if the GPU does not fuse that multiply and the final add.
  expect(Math.abs(state[2] - expectedShift)).toBeLessThanOrEqual(2 ** -25);
  expect(Math.abs(correctedDepth[0] - expectedShift)).toBeLessThanOrEqual(2 ** -25);
  expect(Array.from(correctedValidity)).toEqual([1, 1, 1]);
  expect(Array.from(result.slice(3))).toEqual([1, 1]);
});

it('preserves small drift from different rotations before rounding either camera centre', () => {
  const {graph, props} = fixture();
  const origin = 2 ** 23;
  const sine = 2 ** -26;
  const known = Float32Array.of(1, 0, 0, origin, 0, 1, 0, origin, 0, 0, 1, 0);
  const estimated = Float32Array.of(1, -sine, 0, origin, sine, 1, 0, origin, 0, 0, 1, 0);
  const nodes = new GPUDepthScaleConsistency(props)
    .getCommandNodes(graph)
    .filter(node => node.id.endsWith('-pose-drift'));
  const memory = createCPUGraphMemory();
  memory.write(props.estimatedWorldToCamera!.validity, Uint32Array.of(1));
  memory.write(props.estimatedWorldToCamera!.transform, estimated);
  memory.write(props.knownWorldToCamera!, known);
  executeCommandNodesOnCPU(nodes, memory);
  const [distance, angle] = memory.readFloat32(props.output.drift!.values);
  // The leading centre changes are dyadic, and the norm rounds once at 0.177.
  expect(Math.abs(distance - Math.hypot(0.125, -0.125))).toBeLessThanOrEqual(8 * 2 ** -26);
  expect(Math.abs(angle - Math.atan(sine))).toBeLessThanOrEqual(8 * 2 ** -49);
  expect(memory.readUint32(props.output.drift!.validity)[0]).toBe(1);
});

it.each([
  {model: [0, 13, 26], metric: [64, 13_000_064, 26_000_064], accepted: true},
  {model: [0, 1, 2], metric: [1, 1_000_001.0625, 2_000_001.125], accepted: false}
])('checks the ceiling on all affine votes and independent pairs for $model', ({
  model,
  metric,
  accepted
}) => {
  const records = Float32Array.from(model.flatMap((value, row) => [value, metric[row], 1, row]));
  const keys = new Uint32Array(9);
  const voteWeights = new Uint32Array(9).fill(99);
  executeScalePass(
    DEPTH_SCALE_AFFINE_VOTE_DECLARATIONS,
    getDepthScaleLogVoteBody(3, true),
    {records},
    {keys, voteWeights},
    9
  );
  const inliers = Uint32Array.of(1, 1, 1);
  const pairSupport = Uint32Array.of(0xffffffff, 0);
  const parameters = Float32Array.of(0, 0.25, 0.05, 3, 1);
  const rawLogScale = Float32Array.of(Math.log(1e6));
  for (const selectFirstPair of [true, false]) {
    executeScalePass(
      DEPTH_SCALE_SUPPORT_DECLARATIONS,
      getDepthScaleSupportBody(3, selectFirstPair),
      {records, inliers, parameters, rawLogScale},
      {pairSupport},
      9
    );
  }
  expect(Array.from(voteWeights)).toEqual(
    accepted ? [0, 1, 1, 0, 0, 1, 0, 0, 0] : new Array(9).fill(0)
  );
  expect(Array.from(pairSupport)).toEqual(accepted ? [1, 3] : [0xffffffff, 0]);
  if (accepted) {
    const ceiling = new Uint32Array(rawLogScale.buffer)[0] | 0x80000000;
    expect([keys[1], keys[2], keys[5]]).toEqual(new Array(3).fill(ceiling >>> 0));
  }
});

it.each([1, 2 ** 24])('counts three identical ratios at depth multiplier %d', multiplier => {
  const parameters = Float32Array.of(0, 0.25, 1e-6, 3, 1);
  const records = Float32Array.from(
    [1, 2, 4].flatMap((value, row) => [value * multiplier, 2 * value * multiplier, 1, row])
  );
  const keys = new Uint32Array(3);
  const voteWeights = new Uint32Array(3);
  executeScalePass(
    DEPTH_SCALE_VOTE_DECLARATIONS,
    getDepthScaleLogVoteBody(3, false),
    {records, parameters},
    {keys, voteWeights},
    3
  );
  expect(Array.from(voteWeights)).toEqual([1, 1, 1]);
  // Three equal-weight positive votes select the middle ordered key.
  const median = Uint32Array.of(Array.from(keys).sort((a, b) => a - b)[1] ^ 0x80000000);
  const inliers = new Uint32Array(3).fill(99);
  executeScalePass(
    DEPTH_SCALE_CLASSIFY_DECLARATIONS,
    getDepthScaleClassifyBody(false, false),
    {records, parameters, rawLogScale: new Float32Array(median.buffer)},
    {inliers, invalid: new Uint32Array(3)},
    3
  );
  expect(Array.from(inliers)).toEqual([1, 1, 1]);
});
