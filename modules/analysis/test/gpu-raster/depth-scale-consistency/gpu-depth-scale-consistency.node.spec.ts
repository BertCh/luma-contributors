// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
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
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CONDITIONING_AFFINE_FRAME,
  ESTIMATED_POSE,
  INVERSE_DEPTH_FRAMES,
  KNOWN_POSE,
  SCALE_NOISE,
  UNBALANCED_AFFINE_FRAME,
  makeAffineFrame,
  makeScaleFrame,
  referenceDepthScale,
  referencePoseDrift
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
  const stateHandle = graph.importBuffer({id: 'state', byteLength: 16, usage: Buffer.STORAGE});
  const props: GPUDepthScaleConsistencyProps & {depth: ReturnType<typeof band>} = {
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
