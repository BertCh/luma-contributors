// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUTwoViewTriangulation,
  GPUTwoViewTriangulationOperation,
  getGPUTwoViewTriangulationParameterValues,
  type GPUTwoViewTriangulationProps,
  type TwoViewTriangulationOperationProps
} from '../../../src/raster-analysis/multiview-depth/two-view-triangulation/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  makeDltCameraPair,
  makeForwardDltCameraPair,
  triangulateDltReference
} from './two-view-dlt-reference';
import {
  makeHorizontalCamera,
  projectWorldPoint,
  triangulateReference,
  type ReferenceCamera
} from './two-view-triangulation-reference';

const devices: Device[] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(cameraCount = 3, pairCount = 3, matchCount = 11, capacity = 2) {
  const context = createKernelAuditContext('two-view');
  devices.push(context.device);
  const {view, device} = context;
  Object.assign(device.limits, {
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const props: GPUTwoViewTriangulationProps = {
    id: 'triangulation-test',
    cameraCount,
    pairCount,
    matchCount,
    capacity,
    intrinsics: view('float32', cameraCount * 9),
    extrinsics: view('float32', cameraCount * 12),
    pairs: view('uint32x4', pairCount),
    mask: view('uint32', pairCount),
    observations: view('float32x4', matchCount),
    featureIds: view('uint32x2', matchCount),
    parameters: view('float32', 2),
    output: {
      points: view('float32x4', matchCount),
      depths: view('float32x2', matchCount),
      parallax: view('float32', matchCount),
      reprojectionResiduals: view('float32x2', matchCount),
      validity: view('uint32', matchCount),
      cameraPair: {
        pairRow: view('uint32', 1),
        cameraRows: view('uint32x2', 1),
        intrinsics: view('float32', 18),
        extrinsics: view('float32', 24)
      },
      seed: {
        ids: view('uint32', capacity),
        points: view('float32x4', capacity),
        sourceFeatureIds: view('uint32x2', capacity),
        status: {
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          overflow: view('uint32', 1),
          complete: view('uint32', 1)
        }
      }
    }
  };
  return {...context, props};
}

it('validates named shape, format, storage, status ports and alias limits at construction', () => {
  const {props, graph, view} = fixture();
  const output = props.output;
  const seed = output.seed;
  function refusal(change: Partial<GPUTwoViewTriangulationProps>, message: string) {
    expect(() => new GPUTwoViewTriangulation({...props, ...change})).toThrow(
      new RegExp(`^triangulation-test ${message}`)
    );
  }
  refusal({cameraCount: 65537}, 'cameraCount must be an integer in');
  refusal({pairCount: -1}, 'pairCount must be an integer in');
  refusal({matchCount: 1.5}, 'matchCount must be an integer in');
  refusal({capacity: 1048577}, 'capacity must be an integer in');
  refusal({maximumIterations: -1}, 'maximumIterations must be an integer in');
  refusal({maximumIterations: 13}, 'maximumIterations must be an integer in');
  refusal(
    {method: 'svd' as unknown as GPUTwoViewTriangulationProps['method']},
    "method must be 'midpoint' or 'dlt'"
  );
  refusal(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    'spatialContext does not support longitude-latitude coordinates'
  );
  refusal(
    {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
    'spatialContext does not support the none metric'
  );
  refusal({intrinsics: view('float32', 26)}, 'intrinsics must have 27 rows');
  refusal({extrinsics: view('float32', 35)}, 'extrinsics must have 36 rows');
  refusal({pairs: view('uint32x4', 2)}, 'pairs must have 3 rows');
  refusal({mask: view('uint32', 2)}, 'mask must have 3 rows');
  refusal({parameters: view('float32', 3)}, 'parameters must have 2 rows');
  refusal({featureIds: view('uint32x2', 10)}, 'featureIds must have 11 rows');
  refusal({observations: view('float32x4', 10)}, 'observations must have 11 rows');
  refusal(
    {observations: view('uint32x4', 11) as unknown as GraphDataView<'float32x4'>},
    'observations must be packed, uint32-aligned float32x4'
  );
  const copyOnly = graph.createTransientBuffer({
    id: 'copy-only',
    byteLength: 8,
    usage: Buffer.COPY_DST
  });
  refusal(
    {parameters: graph.createDataView(copyOnly, {format: 'float32', length: 2})},
    'parameters buffer usage must include Buffer.STORAGE'
  );
  const padded = graph.createTransientBuffer({
    id: 'empty-backing',
    byteLength: 4,
    usage: Buffer.STORAGE
  });
  const noBackingRow = graph.createDataView(padded, {format: 'uint32', length: 0, byteOffset: 4});
  refusal(
    {
      capacity: 0,
      output: {...output, seed: {...seed, ids: noBackingRow, points: view('float32x4', 0)}}
    },
    'output.seed.ids byte range end must be at most 4'
  );
  refusal(
    {output: undefined as unknown as GPUTwoViewTriangulationProps['output']},
    'output must supply diagnostics, cameraPair and seed'
  );
  refusal(
    {output: {...output, cameraPair: undefined as unknown as typeof output.cameraPair}},
    'output.cameraPair must supply camera destinations'
  );
  refusal(
    {output: {...output, seed: undefined as unknown as typeof seed}},
    'output.seed must supply compact seed destinations'
  );
  refusal(
    {output: {...output, seed: {...seed, status: undefined as unknown as typeof seed.status}}},
    'output.seed.status must supply count, requiredCount, overflow and complete'
  );
  refusal(
    {output: {...output, cameraPair: {...output.cameraPair, cameraRows: view('uint32x2', 2)}}},
    'output.cameraPair.cameraRows must have 1 rows'
  );
  refusal(
    {output: {...output, seed: {...seed, points: view('float32x4', 1)}}},
    'output.seed.points must have 2 rows'
  );
  refusal(
    {output: {...output, seed: {...seed, status: {...seed.status, count: view('uint32', 2)}}}},
    'output.seed.status.count must have 1 rows'
  );
  refusal(
    {
      output: {
        ...output,
        seed: {...seed, status: {...seed.status, iterationLimitReached: view('uint32', 2)}}
      }
    },
    'output.seed.status.iterationLimitReached must have 1 rows'
  );
  refusal(
    {output: {...output, seed: {...seed, status: {...seed.status, converged: view('uint32', 2)}}}},
    'output.seed.status.converged must have 1 rows'
  );
  const extraStatus = {...seed.status, iterationCount: view('uint32', 1)};
  refusal(
    {output: {...output, seed: {...seed, status: extraStatus}}},
    'output.seed.status.iterationCount has no writer'
  );
  refusal(
    {output: {...output, points: props.observations}},
    'outputs must not share buffers with inputs'
  );
  refusal(
    {output: {...output, reprojectionResiduals: output.depths}},
    '.*aligned binding byte ranges must not overlap'
  );

  const packed = graph.createTransientBuffer({
    id: 'shared-writable',
    byteLength: 512,
    usage: Buffer.STORAGE
  });
  refusal(
    {
      output: {
        ...output,
        points: graph.createDataView(packed, {format: 'float32x4', length: 11}),
        seed: {
          ...seed,
          points: graph.createDataView(packed, {format: 'float32x4', length: 2, byteOffset: 256})
        }
      }
    },
    'output.seed.points must not share a buffer with read-only output.points'
  );
});

it('refuses a seed status view installed during direct construction', () => {
  const {props, view} = fixture();
  const {output} = props;
  const {seed} = output;
  const invalidCount = view('uint32', 1);
  const status = {
    ...seed.status,
    get count() {
      Object.defineProperty(this, 'invalidCount', {value: invalidCount});
      return seed.status.count;
    }
  };

  expect(
    () =>
      new GPUTwoViewTriangulation({
        ...props,
        output: {...output, seed: {...seed, status}}
      })
  ).toThrow(
    /^triangulation-test output\.seed\.status\.invalidCount was added or removed while output\.seed\.status was being read/
  );
});

it('reads the spatial context metric once and validates its snapshot', () => {
  const {props} = fixture();
  let metricReads = 0;
  const spatialContext = {
    coordinateSpace: 'planar' as const,
    get metric(): 'native' | 'none' {
      metricReads++;
      return metricReads === 1 ? 'native' : 'none';
    }
  };
  expect(() => new GPUTwoViewTriangulation({...props, spatialContext})).not.toThrow();
  expect(metricReads).toBe(1);
});

it('preflights scratch and graph ownership before declaring resources', () => {
  const context = fixture();
  const {props, graph, device} = context;
  const other = fixture();
  const contributor = new GPUTwoViewTriangulation(props);
  expect(() => contributor.getCommandNodes(other.graph)).toThrow(
    /^triangulation-test views must belong to the target graph/
  );
  const before = getAuditResourceCounts(context);
  // Scratch is 396 bytes; the largest input or output binding in this fixture is 176 bytes.
  Object.assign(device.limits, {maxStorageBufferBindingSize: 256});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^triangulation-test scratch needs 396 bytes in one binding \(limit 256\)/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('snapshots nested views and emits bounded, parseable kernels and public primitives', () => {
  const {props, graph, view} = fixture();
  const contributor = new GPUTwoViewTriangulation(props);
  props.matchCount = 31;
  props.output.seed.status.count = view('uint32', 2);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id.includes('first-accepted-pair'))).toBe(true);
  expect(nodes.some(node => node.id.includes('scan-seeds'))).toBe(true);
  const sources = getGPUCommandNodeKernelSources(nodes).filter(
    source => source.operation === 'GPUTwoViewTriangulation'
  );
  expect(sources).toHaveLength(8);
  for (const {id, source} of sources) {
    expect(() => new WgslReflect(source), id).not.toThrow();
    expect(source.match(/@binding\(/g)?.length ?? 0, id).toBeLessThanOrEqual(8);
  }
  const prepare = sources.find(source => source.id.endsWith('-prepare-pair'));
  expect(prepare?.constants['MATCH_COUNT']).toBe(11);
  const triangulate = sources.find(source => source.id.endsWith('-triangulate'));
  expect(triangulate?.source).toContain('dot(cross(scaledBaseline, rightDirection), normal)');
  expect(triangulate?.source).not.toContain('solveNormalizedDlt');
  expect(triangulate?.source).not.toMatch(/\b(?:for|while|loop)\s*[(\{]/);
  const reprojection = sources.find(source => source.id.endsWith('-evaluate-reprojection'));
  for (const kernel of [triangulate, reprojection]) {
    expect(kernel?.source).toContain('fn getNaN() -> f32');
    expect(kernel?.source).toContain('let missing = getNaN();');
    expect(kernel?.source).not.toContain('bitcast<f32>(MISSING_FLOAT_WORD)');
  }
  expect(reprojection?.source).toContain('left.rotation * worldPoint + left.translation');
  const cameraWords = sources.find(source => source.id.endsWith('-publish-camera-words'));
  for (const name of [
    'sourceIntrinsics',
    'sourceExtrinsics',
    'destinationIntrinsics',
    'destinationExtrinsics'
  ]) {
    expect(cameraWords?.source).toContain(`${name}: array<u32>`);
  }
});

it('snapshots the DLT method and uses one fixed-size solve per row', () => {
  const {props, graph, view} = fixture();
  props.method = 'dlt';
  props.maximumIterations = 0;
  props.output.seed.status.iterationLimitReached = view('uint32', 1);
  const contributor = new GPUTwoViewTriangulation(props);
  props.method = 'midpoint';
  props.maximumIterations = 12;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getGPUCommandNodeKernelSources(nodes).filter(
    source => source.operation === 'GPUTwoViewTriangulation'
  );
  expect(sources).toHaveLength(10);
  const triangulate = sources.find(source => source.id.endsWith('-triangulate'));
  expect(triangulate?.constants['MAXIMUM_ITERATIONS']).toBe(0);
  expect(triangulate?.source).toContain(
    'getSymmetricEigen_4(\n    &entries, &vectors, 4u, MAXIMUM_ITERATIONS,'
  );
  expect(triangulate?.source).toContain('atomicOr(&iterationLimit[iterationLimitOffset], 1u)');
  const seedStatus = sources.find(source => source.id.endsWith('-publish-seed-status'));
  expect(seedStatus?.source).toContain('required <= CAPACITY && limitReached == 0u');
  expect(triangulate?.source).not.toContain('leftDistance');
  for (const {id, source} of sources) {
    expect(() => new WgslReflect(source), id).not.toThrow();
    expect(source.match(/@binding\(/g)?.length ?? 0, id).toBeLessThanOrEqual(8);
  }
});

it.each([
  'midpoint',
  'dlt'
] as const)('keeps the command budget at the maximum %s topology', method => {
  const {props, graph, view} = fixture(65536, 65536, 1048576, 1048576);
  props.output.seed.status.iterationLimitReached = view('uint32', 1);
  const contributor = new GPUTwoViewTriangulation({...props, method});
  expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
});

it('validates packed thresholds and operation ports, including the writable seed status', () => {
  const defaults = getGPUTwoViewTriangulationParameterValues();
  expect(defaults).toEqual(new Float32Array([Math.PI / 180, 2]));
  expect(() => getGPUTwoViewTriangulationParameterValues({minimumParallax: 2})).toThrow(
    /^two-view-triangulation minimumParallax must be a finite number in/
  );
  expect(() =>
    getGPUTwoViewTriangulationParameterValues({maximumReprojectionResidual: Infinity})
  ).toThrow(/^two-view-triangulation maximumReprojectionResidual must be a finite number in/);
  const props: TwoViewTriangulationOperationProps = {
    cameraCount: 0,
    pairCount: 0,
    matchCount: 0,
    capacity: 0,
    intrinsics: 'cameraIntrinsics',
    extrinsics: 'cameraExtrinsics',
    pairs: 'pairDescriptors',
    mask: 'acceptedPairs',
    observations: 'pairPixels',
    featureIds: 'pairFeatureIds',
    parameters: 'thresholds',
    output: {
      points: 'alignedPoints',
      depths: 'signedDepths',
      parallax: 'parallax',
      reprojectionResiduals: 'residuals',
      validity: 'validity',
      cameraPair: {
        pairRow: 'selectedPair',
        cameraRows: 'selectedCameraRows',
        intrinsics: 'selectedIntrinsics',
        extrinsics: 'selectedExtrinsics'
      },
      seed: {
        ids: 'seedMatchRows',
        points: 'seedPoints',
        sourceFeatureIds: 'seedFeatureIds',
        status: {
          count: 'count',
          requiredCount: 'requiredCount',
          overflow: 'overflow',
          complete: 'complete'
        }
      }
    }
  };
  const operation = new GPUTwoViewTriangulationOperation(props);
  const outputStatus = {
    ...props.output.seed.status,
    converged: 'dltConverged',
    iterationLimitReached: 'limitReached'
  };
  const operationWithLimitStatus = new GPUTwoViewTriangulationOperation({
    ...props,
    method: 'dlt',
    maximumIterations: 0,
    output: {...props.output, seed: {...props.output.seed, status: outputStatus}}
  });
  expect(operationWithLimitStatus.getOutput('iterationLimitReached')).toEqual({
    value: 'limitReached',
    format: 'uint32',
    length: 1
  });
  expect(operationWithLimitStatus.getOutput('converged')).toEqual({
    value: 'dltConverged',
    format: 'uint32',
    length: 1
  });
  const invalidMethod = 'svd' as unknown as TwoViewTriangulationOperationProps['method'];
  expect(() => new GPUTwoViewTriangulationOperation({...props, method: invalidMethod})).toThrow(
    /^two-view-triangulation method must be 'midpoint' or 'dlt'/
  );
  expect(operation.getOutput('points')).toEqual({
    value: 'alignedPoints',
    format: 'float32x4',
    length: 0
  });
  expect(operation.getOutput('selectedExtrinsics')?.length).toBe(24);
  expect(operation.getOutput('complete')?.length).toBe(1);
  expect(
    () =>
      new GPUTwoViewTriangulationOperation({
        ...props,
        output: {...props.output, points: props.observations}
      })
  ).toThrow(/^two-view-triangulation.*outputs.points.*no other port uses/);
  const missingMask: Partial<TwoViewTriangulationOperationProps> = {...props};
  delete missingMask.mask;
  expect(
    () => new GPUTwoViewTriangulationOperation(missingMask as TwoViewTriangulationOperationProps)
  ).toThrow(/^two-view-triangulation inputs\.mask must be a non-empty graph value name/);

  const {output} = props;
  const {seed} = output;
  const status = {
    ...seed.status,
    get count() {
      Object.defineProperty(this, 'invalidCount', {value: 'invalidCount'});
      return seed.status.count;
    }
  };
  expect(
    () =>
      new GPUTwoViewTriangulationOperation({
        ...props,
        output: {...output, seed: {...seed, status}}
      })
  ).toThrow(
    /^two-view-triangulation output\.seed\.status\.invalidCount was added or removed while output\.seed\.status was being read/
  );
});

it('pins the translated and slightly scaled camera cases independently of GPU rounding', () => {
  const left = makeHorizontalCamera(65536, 2048);
  const right = makeHorizontalCamera(65537, 2048);
  const exact = triangulateReference(left, right, [4, 0], [-2044, 0]);
  expect(exact.point[0]).toBeCloseTo(65536 + 1 / 512, 8);
  expect(exact.point[2]).toBeCloseTo(1, 12);
  const stored = [Math.fround(exact.point[0]), 0, Math.fround(exact.point[2])] as const;
  expect(projectWorldPoint(left, stored)).toEqual([0, 0]);
  expect(projectWorldPoint(right, stored)).toEqual([-2048, 0]);

  const rotationScale = 1 + 1 / 4096;
  const scaledLeft = makeHorizontalCamera(63, 1000);
  const scaledRight = makeHorizontalCamera(64, 1000, rotationScale);
  const scaled = triangulateReference(scaledLeft, scaledRight, [0, 0], [-250, 0]);
  expect(scaled.point[0]).toBeCloseTo(63, 12);
  expect(scaled.point[2]).toBeCloseTo(4, 12);
  expect(scaled.depths[1]).toBeCloseTo(4 * rotationScale, 12);
  expect(projectWorldPoint(scaledRight, [63, 0, 4])).toEqual([-250, 0]);
});

it('checks the independent QR solver against intersection, skew, parallel and behind-ray values', () => {
  const left: ReferenceCamera = {
    intrinsics: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    extrinsics: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
  };
  const right = {...left, extrinsics: [1, 0, 0, -2, 0, 1, 0, 0, 0, 0, 1, 0]};
  const intersecting = triangulateReference(left, right, [0, 0], [-0.5, 0]);
  expect(intersecting.point[0]).toBeCloseTo(0, 12);
  expect(intersecting.point[2]).toBeCloseTo(4, 12);
  expect(intersecting.parallax).toBeCloseTo(Math.atan(0.5), 12);
  const skew = triangulateReference(left, right, [0, 0], [-1, 1]);
  [0.5, 0.5, 1, 0].forEach((value, index) => expect(skew.point[index]).toBeCloseTo(value, 12));
  for (const value of skew.reprojectionResiduals) expect(value).toBeCloseTo(Math.SQRT1_2, 12);
  const parallel = triangulateReference(left, right, [0, 0], [0, 0]);
  expect(parallel.parallax).toBe(0);
  expect(parallel.depths.every(Number.isNaN)).toBe(true);
  const behind = triangulateReference(left, right, [0, 0], [0.5, 0]);
  expect(behind.depths[0]).toBeCloseTo(-4, 12);
  expect(behind.depths[1]).toBeCloseTo(-4, 12);
  for (const value of behind.reprojectionResiduals) expect(value).toBeCloseTo(0, 12);
});

it('checks the Float64 DLT solution against the analytic skew and nearly parallel cases', () => {
  const cameras = makeDltCameraPair();
  const noisy = triangulateDltReference(cameras, [17, 20], [18, -4]);
  // In normalized rig coordinates the Z/W block of A^T A is [[5/8, -1/2], [-1/2, 1/2]].
  expect(noisy.point[0]).toBeCloseTo(0.5, 12);
  expect(noisy.point[1]).toBeCloseTo(0, 12);
  expect(noisy.point[2]).toBeCloseTo((Math.sqrt(65) - 1) / 8, 12);
  expect(noisy.relativeEigengap).toBeGreaterThan(0.4);

  const farPoint = [0, 0, 2 ** 18] as const;
  const nearlyParallel = triangulateDltReference(
    cameras,
    projectWorldPoint(cameras[0], farPoint),
    projectWorldPoint(cameras[1], farPoint)
  );
  expect(nearlyParallel.point[2]).toBeCloseTo(farPoint[2], 1);
  expect(nearlyParallel.relativeEigengap).toBeGreaterThan(0.2);
  expect(nearlyParallel.homogeneousScale).toBeCloseTo(2 ** -18, 12);
});

it('keeps rank conditioning distinct from homogeneous scale and parallax', () => {
  const cameras = makeForwardDltCameraPair();
  const point = [2 ** -12, 0, 2] as const;
  const left = projectWorldPoint(cameras[0], point);
  const right = projectWorldPoint(cameras[1], point);
  const reference = triangulateDltReference(cameras, left, right);
  expect(reference.point[2]).toBeCloseTo(2, 8);
  expect(reference.homogeneousScale).toBeCloseTo(1 / Math.sqrt(3.25 + 2 ** -24), 8);
  expect(reference.relativeEigengap).toBeGreaterThan(0);
  expect(reference.relativeEigengap).toBeLessThan(1e-7);
  expect(triangulateReference(...cameras, left, right).parallax).toBeGreaterThan(1e-4);
});
