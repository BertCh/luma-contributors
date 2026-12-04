// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {CAMERA_RANGE_QUANTISATION_WGSL} from '../../../src/analysis-core/kernels/camera-range-quantisation-wgsl';
import {getVirtualDepthCameraTraceDeclarations} from '../../../src/gpu-terrain/virtual-depth-camera/virtual-depth-camera-kernels';
import {
  GPUSplatDepthCamera,
  type GPUSplatDepthCameraProps
} from '../../../src/splat-analysis/operations/splat-depth-camera/gpu-splat-depth-camera';
import {
  GPUSplatDepthCameraOperation,
  type SplatDepthCameraOperationProps
} from '../../../src/splat-analysis/operations/splat-depth-camera/gpu-splat-depth-camera-operation';
import {
  getGPUSplatDepthCameraParameterValues,
  GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH,
  type GPUSplatDepthCameraSettings
} from '../../../src/splat-analysis/operations/splat-depth-camera/splat-depth-camera-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  BACK_PLANE,
  CAMERA_QUANTISATION_BOUNDARY,
  CAMERA_RAYS,
  FRONT_PLANE,
  getCameraRandomWords,
  measureCameraReturn,
  traceCameraPlanes
} from './splat-depth-camera-reference';

function makeViews(rayCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUSplatDepthCameraProps = {
    directions: view('directions', 'float32x3', rayCount),
    raycast: {
      hitDistances: view('hit-distances', 'float32', rayCount),
      hitNormals: view('hit-normals', 'float32x3', rayCount),
      rowStatus: view('row-status', 'uint32', rayCount),
      status: {candidateOverflow: view('raycast-loss', 'uint32', 1)}
    },
    parameters: view('parameters', 'uint32', GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH),
    output: {
      range: view('range', 'float32', rayCount),
      incidenceAngle: view('angle', 'float32', rayCount),
      validity: view('validity', 'uint32', rayCount),
      status: {
        complete: view('complete', 'uint32', 1),
        candidateOverflow: view('camera-loss', 'uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

it('refuses unsupported context, shape, status and aliases at construction', () => {
  const {props, view} = makeViews();
  const {raycast, output} = props;
  const wrongFormat = view('wrong-format', 'float32', 2);
  const short = view('short', 'float32', 1);
  const longStatus = view('long-status', 'uint32', 2);
  const refusals: [Partial<GPUSplatDepthCameraProps>, string][] = [
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      'spatialContext does not support longitude-latitude coordinates'
    ],
    [
      {directions: wrongFormat as never},
      'directions must be packed, uint32-aligned float32x3 GPU data'
    ],
    [
      {directions: view('oversized-ray-count', 'float32x3', 2 ** 21 + 1)},
      'directions rows must be an integer in [0, 2097152]'
    ],
    [{raycast: undefined as never}, 'raycast must contain hit and status views'],
    [{output: undefined as never}, 'output must contain measurement and status views'],
    [{raycast: {...raycast, hitDistances: short}}, 'raycast.hitDistances must have 2 rows'],
    [
      {raycast: {...raycast, hitNormals: wrongFormat as never}},
      'raycast.hitNormals must be packed, uint32-aligned float32x3 GPU data'
    ],
    [
      {raycast: {...raycast, rowStatus: undefined as never}},
      'raycast.rowStatus must be one packed view'
    ],
    [
      {raycast: {...raycast, status: undefined as never}},
      'raycast.status must contain a one-row uint32 candidateOverflow view'
    ],
    [
      {
        raycast: {
          ...raycast,
          status: {...raycast.status, complete: output.status.complete} as never
        }
      },
      'raycast.status.complete must be candidateOverflow'
    ],
    [
      {raycast: {...raycast, status: {candidateOverflow: longStatus}}},
      'raycast.status.candidateOverflow must have 1 rows'
    ],
    [
      {parameters: wrongFormat as never},
      'parameters must be packed, uint32-aligned uint32 GPU data'
    ],
    [{parameters: longStatus}, 'parameters must have 7 rows'],
    [{output: {...output, range: short}}, 'output.range must have 2 rows'],
    [
      {output: {...output, validity: wrongFormat as never}},
      'output.validity must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {output: {...output, status: undefined as never}},
      'output.status must contain two named one-row uint32 views'
    ],
    [
      {output: {...output, status: {...output.status, overflow: output.status.complete} as never}},
      'output.status.overflow must be one of candidateOverflow, complete'
    ],
    [
      {output: {...output, status: {...output.status, complete: longStatus}}},
      'output.status.complete must have 1 rows'
    ],
    [
      {output: {...output, range: raycast.hitDistances}},
      'outputs must not share buffers with inputs: output.range conflicts with raycast.hitDistances'
    ],
    [
      {output: {...output, incidenceAngle: output.range}},
      'output.range chunk 0 and output.incidenceAngle chunk 0 aligned binding byte ranges must not overlap'
    ]
  ];
  for (const [changes, expected] of refusals) {
    expect(() => new GPUSplatDepthCamera({...props, ...changes})).toThrow(
      'splat-depth-camera ' + expected
    );
  }
});

it('packs seven words and refuses calibration outside the represented range', () => {
  const words = getGPUSplatDepthCameraParameterValues({
    seed: 0xffffabcd,
    minimumRange: 1,
    maximumRange: 32,
    rangeSigmaIntercept: 0.125,
    rangeSigmaSlope: 0.25,
    rangeResolution: 0.5,
    incidenceDropout: 0.75
  });
  expect(words).toHaveLength(7);
  expect(words[0]).toBe(0xffffabcd);
  expect(Array.from(new Float32Array(words.buffer).slice(1))).toEqual([
    1, 32, 0.125, 0.25, 0.5, 0.75
  ]);

  const refusals: [GPUSplatDepthCameraSettings, string][] = [
    [{seed: 2 ** 32}, 'seed must be an integer in [0, 4294967295]'],
    [{minimumRange: 0}, 'minimumRange must be a finite number'],
    [{maximumRange: Infinity}, 'maximumRange must be a finite number'],
    [{minimumRange: 1, maximumRange: 1 + 1e-9}, 'maximumRange must exceed minimumRange in float32'],
    [{rangeSigmaIntercept: -1}, 'rangeSigmaIntercept must be a finite number'],
    [{rangeSigmaSlope: 1.1}, 'rangeSigmaSlope must be a finite number in [0, 1]'],
    [{rangeResolution: -1}, 'rangeResolution must be a finite number'],
    [{rangeResolution: 1e-12}, 'rangeResolution must be zero or at least'],
    [{incidenceDropout: 1.1}, 'incidenceDropout must be a finite number in [0, 1]']
  ];
  for (const [settings, expected] of refusals) {
    expect(() => getGPUSplatDepthCameraParameterValues(settings)).toThrow(
      'splat-depth-camera ' + expected
    );
  }
});

it('uses the captured views, a bounded pixel kernel and scalar publication for an empty image', () => {
  const {graph, props, view} = makeViews();
  const producer = new GPUSplatDepthCamera(props);
  const capturedRange = props.output.range;
  const capturedLoss = props.raycast.status.candidateOverflow;
  props.output.range = view('replacement', 'float32', 2);
  props.raycast.status.candidateOverflow = view('wrong-loss', 'uint32', 2);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(
    nodes[0].resources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === capturedRange &&
        resource.usage === 'storage-read-write'
    )
  ).toBe(true);
  expect(
    nodes[1].resources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === capturedLoss &&
        resource.usage === 'storage-read'
    )
  ).toBe(true);
  const sources = getParsedKernelSources(nodes);
  const measure = sources.get('splat-depth-camera-measure') ?? '';
  expect(getStorageBindingCount(measure)).toBe(8);
  expect(measure).toContain('directions: array<u32>');
  expect(measure).toContain('hitNormals: array<u32>');
  expect(measure).toContain('getSplatUnitVector(bitcast<vec3f>(words))');
  expect(measure).toContain('directionsOffset + pixel * 3u');
  expect(measure).toContain('hitNormalsOffset + pixel * 3u');
  expect(measure).toContain('vec4u(pixel, 0u, 3u, 0u)');
  expect(measure).toContain('guardedAtan2');
  expect(measure).toContain(CAMERA_RANGE_QUANTISATION_WGSL);
  expect(measure).toContain('quantiseSensorDepth(measured, camera.resolution)');
  expect(measure).toContain('multiplyUint32Wide(nearestBin, resolutionSignificand)');
  expect(measure).toContain('return bitcast<f32>((exponent << 23u) + (significand - 0x800000u))');
  const terrainTrace = getVirtualDepthCameraTraceDeclarations(2, 2, 1, 1);
  expect(terrainTrace).toContain(CAMERA_RANGE_QUANTISATION_WGSL);
  expect(terrainTrace).toContain('quantiseSensorDepth(depth, camera.depthResolution)');
  expect(getStorageBindingCount(sources.get('splat-depth-camera-status') ?? '')).toBe(4);

  const empty = makeViews(0);
  const emptyProducer = new GPUSplatDepthCamera(empty.props);
  const emptyNodes = emptyProducer.getCommandNodes(empty.graph);
  expect(emptyNodes).toHaveLength(1);
  expect(emptyNodes).toHaveLength(emptyProducer.estimatedCommandNodeCount);
  expect(getParsedKernelSources(emptyNodes).has('splat-depth-camera-status')).toBe(true);
});

it('declares the operation ports with fixed formats and rejects conflicting value names', () => {
  const props: SplatDepthCameraOperationProps = {
    rayCount: 2,
    directions: 'directions',
    parameters: 'settings',
    raycast: {
      hitDistances: 'cleanRanges',
      hitNormals: 'normals',
      rowStatus: 'rayCodes',
      status: {candidateOverflow: 'rayLoss'}
    },
    output: {
      range: 'measuredRanges',
      incidenceAngle: 'angles',
      validity: 'validity',
      status: {candidateOverflow: 'sensorLoss', complete: 'complete'}
    }
  };
  const operation = new GPUSplatDepthCameraOperation(props);
  expect(operation.outputs['range']).toEqual({
    format: 'float32',
    length: 2,
    value: 'measuredRanges'
  });
  expect(operation.outputs['complete']).toEqual({format: 'uint32', length: 1, value: 'complete'});
  expect(new GPUSplatDepthCameraOperation({...props, rayCount: 0}).outputs['range'].length).toBe(0);
  expect(() => new GPUSplatDepthCameraOperation({...props, rayCount: -1})).toThrow(
    'splat-depth-camera rayCount must be an integer in [0, 2097152]'
  );
  expect(
    () =>
      new GPUSplatDepthCameraOperation({...props, output: {...props.output, range: 'cleanRanges'}})
  ).toThrow(
    'splat-depth-camera outputs.range must name a graph value ("cleanRanges") that no other port uses'
  );
});

it('distinguishes optical depth, ray range, occlusion and an uncovered pixel in the plane oracle', () => {
  const front = CAMERA_RAYS.map(ray => traceCameraPlanes(ray, [FRONT_PLANE]));
  const combined = CAMERA_RAYS.map(ray => traceCameraPlanes(ray, [BACK_PLANE, FRONT_PLANE]));
  expect(front.map(hit => hit?.range)).toEqual([4, 5, undefined, undefined]);
  expect(combined.map(hit => hit?.range)).toEqual([4, 5, 10, undefined]);
  expect(measureCameraReturn(1, combined[1]).incidenceAngle).toBeCloseTo(Math.atan(3 / 4), 12);
  expect(measureCameraReturn(3, combined[3])).toEqual({
    validity: 0,
    range: NaN,
    incidenceAngle: NaN
  });
});

it('distinguishes half-up ties, clean clipping, grazing dropout and full-seed replay in the oracle', () => {
  const settings = {minimumRange: 1, maximumRange: 3, rangeResolution: 0.5};
  const normalHit = {range: 1.25, incidenceCosine: 1};
  expect(measureCameraReturn(0, normalHit, settings).range).toBe(1.5);
  expect(measureCameraReturn(0, {...normalHit, range: 1.25 - 2 ** -23}, settings).range).toBe(1);
  expect(measureCameraReturn(0, {...normalHit, range: 0.75}, settings).validity).toBe(0);
  expect(
    measureCameraReturn(0, {...normalHit, range: 3}, {...settings, rangeResolution: 2}).validity
  ).toBe(0);
  expect(
    measureCameraReturn(0, {...normalHit, incidenceCosine: 0}, {incidenceDropout: 1}).validity
  ).toBe(0);
  expect(measureCameraReturn(0, normalHit, {incidenceDropout: 1}).validity).toBe(1);
  const seed = 0xffffabcd;
  const noise = {seed, rangeSigmaIntercept: 0.125, rangeSigmaSlope: 0.0625};
  const seeded = measureCameraReturn(0, normalHit, noise);
  // Random123 Philox4x32-10, counter (0, 0, 3, 0), key (0xffffabcd, 0x534c4944).
  // The first two open uniforms yield Z = 1.0671438859073195. With sigma 0.203125,
  // the represented float32 range is 1.4667636156082153.
  expect(getCameraRandomWords(0, seed)).toEqual([0x6fa6a77f, 0x183a0ef8, 0xc5999351, 0x51ea18a1]);
  expect(seeded).toEqual({range: 1.4667636156082153, incidenceAngle: 0, validity: 1});
  expect(measureCameraReturn(0, normalHit, {...noise, rangeResolution: 0.25}).range).toBe(1.5);
  expect(seeded).toEqual(measureCameraReturn(0, normalHit, noise));
  expect(getCameraRandomWords(0, seed)).not.toEqual(getCameraRandomWords(0, seed & 0xffff));
  expect(getCameraRandomWords(0, seed)).not.toEqual(getCameraRandomWords(1, seed));
});

it('rounds the boundary ranges against the represented bin spacing in the oracle', () => {
  const {ranges, settings} = CAMERA_QUANTISATION_BOUNDARY;
  // In units of 1/64, the three ranges are 536870880, 536870912 and 536870976.
  // The first two select 536870882; the last selects 536871004. Rounding those
  // products back to float32 gives 2^23 - 0.5 and 2^23 + 1 respectively.
  const returns = ranges.map((range, pixel) =>
    measureCameraReturn(pixel, {range, incidenceCosine: 1}, settings)
  );
  expect(returns.map(result => result.range)).toEqual([2 ** 23 - 0.5, 2 ** 23 - 0.5, 2 ** 23 + 1]);
  expect(returns.map(result => result.validity)).toEqual([1, 1, 1]);
});

it('returns literal missing rows for nonfinite ranges, invalid cosines and nonfinite measurements', () => {
  const missing = {validity: 0, range: NaN, incidenceAngle: NaN};
  expect(measureCameraReturn(0, {range: NaN, incidenceCosine: 1})).toEqual(missing);
  for (const incidenceCosine of [NaN, Infinity, -0.1, 1.1]) {
    expect(measureCameraReturn(0, {range: 2, incidenceCosine})).toEqual(missing);
  }
  expect(
    measureCameraReturn(0, {range: 2, incidenceCosine: 1}, {rangeSigmaIntercept: NaN})
  ).toEqual(missing);
});
