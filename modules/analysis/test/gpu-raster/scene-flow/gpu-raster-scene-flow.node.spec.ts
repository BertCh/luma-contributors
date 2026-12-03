// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {afterEach, expect, it} from 'vitest';
import {
  GPURasterSceneFlow,
  type GPURasterSceneFlowProps
} from '../../../src/raster-analysis/optical-flow/scene-flow/gpu-raster-scene-flow';
import {
  GPURasterSceneFlowOperation,
  type RasterSceneFlowOperationProps
} from '../../../src/raster-analysis/optical-flow/scene-flow/gpu-raster-scene-flow-operation';
import {
  getGPURasterSceneFlowParameterValues,
  GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH
} from '../../../src/raster-analysis/optical-flow/scene-flow/scene-flow-parameters';
import {
  getGPUSplatPerspectiveCameraCalibration,
  getGPUSplatPerspectiveCameraFromCalibration
} from '../../../src/splat-analysis/operations/splat-camera';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  computeSceneFlowReference,
  createCorrectedCommonCentre,
  createDepthEdges,
  createFourTapDepth,
  createMovingForeground,
  createNonfiniteFlows,
  createOffCentreSubpixelFlows,
  createRotatingCamera,
  createSmallSubpixelFlows,
  createTranslatingPlane,
  encodeSceneFlowCamera
} from './scene-flow-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function createFixture() {
  const context = createKernelAuditContext('scene-flow');
  const {device, view} = context;
  devices.push(device);
  const depth = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', 6)},
    validity: view('uint32', 6)
  });
  const props = {
    id: 'scene-flow-test',
    grid: {width: 3, height: 2},
    firstDepth: depth('first'),
    secondDepth: depth('second'),
    flow: {u: view('float32', 6), v: view('float32', 6)},
    mask: view('uint32', 6),
    inputComplete: view('uint32', 1),
    parameters: view('float32', GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH),
    output: {
      displacement: view('float32x3', 6),
      validity: view('uint32', 6),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  } satisfies GPURasterSceneFlowProps;
  return {...context, props};
}

it('matches the analytic translating plane and distinguishes the out-of-image border', () => {
  const result = computeSceneFlowReference(createTranslatingPlane());
  expect(result.validity).toEqual([1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0]);
  expect(result.displacement.slice(0, 9)).toEqual([0.75, 0.5, 0, 0.75, 0.5, 0, 0.75, 0.5, 0]);
  expect(result.displacement.slice(9, 12).every(Number.isNaN)).toBe(true);
});

it('distinguishes foreground motion, occluded background and stationary background', () => {
  const scene = createMovingForeground();
  const result = computeSceneFlowReference(scene);
  expect(result.validity).toEqual([1, 1, 1, 0, 1, 1, 1, 1, 1, 0]);
  expect(result.displacement.slice(0, 9)).toEqual([0, 0, 0, 4, 0, 2, 0, 0, 0]);
  expect(result.displacement.slice(9, 12).every(Number.isNaN)).toBe(true);
  // Without the supplied visibility evidence, this depth alone describes the occluder.
  const unmasked = computeSceneFlowReference({...scene, mask: undefined});
  expect(unmasked.displacement.slice(9, 12)).toEqual([-4, 0, -4]);
});

it('matches reciprocal-depth interpolation and checks zero-weight neighbours and depth limits', () => {
  const result = computeSceneFlowReference(createDepthEdges());
  expect(result.validity).toEqual([1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1]);
  expect(result.displacement[0]).toBeCloseTo(1 / 3, 12);
  expect(result.displacement[1]).toBe(0);
  expect(result.displacement[2]).toBeCloseTo(2 / 3, 12);
  expect(result.displacement.slice(-6)).toEqual([0, 0, 0, 0, 0, 0]);
  const fourTaps = computeSceneFlowReference(createFourTapDepth());
  expect(fourTaps.validity).toEqual([1, 1, 1, 1]);
  // Quarter-column and three-quarter-row give weights [3, 1, 9, 3] / 16.
  // Their weighted reciprocal depth is 49 / 256.
  expect(fourTaps.displacement[2] + 2).toBeCloseTo(256 / 49, 12);
  expect(fourTaps.displacement[0]).toBeCloseTo(-47 / 49, 12);
  expect(fourTaps.displacement[1]).toBeCloseTo(48 / 49, 12);
});

it('rejects tiny boundary crossings, missing positive-weight taps and isolated nonfinite flow', () => {
  const small = computeSceneFlowReference(createSmallSubpixelFlows());
  expect(small.validity[0]).toBe(0);
  expect(small.validity.slice(4090)).toEqual([0, 1, 1, 0, 0, 0]);
  expect(small.displacement.slice(3 * 4091, 3 * 4093)).toEqual([
    -(2 ** -13), 0, 0, 2 ** -13, 0, 0
  ]);
  const nonfinite = computeSceneFlowReference(createNonfiniteFlows());
  expect(nonfinite.validity).toEqual([0, 0, 0, 1]);
  expect(nonfinite.displacement.slice(0, 9).every(Number.isNaN)).toBe(true);
  expect(nonfinite.displacement.slice(9)).toEqual([0, 0, 0]);
});

it('pins off-centre subpixel motion that rounds away in absolute float32 coordinates', () => {
  const result = computeSceneFlowReference(createOffCentreSubpixelFlows());
  const step = 2 ** -15;
  expect(Math.fround(1024 + step)).toBe(1024);
  expect(Math.fround(1025 - step)).toBe(1025);
  expect(result.validity.slice(1024)).toEqual([1, 1]);
  expect(result.displacement.slice(1024 * 3)).toEqual([step, 0, 0, -step, 0, 0]);
});

it('uses the scene basis rather than reporting displacement in the rotated image axes', () => {
  const scene = createRotatingCamera();
  const result = computeSceneFlowReference(scene);
  expect(result.validity).toEqual([1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0]);
  expect(result.displacement.slice(0, 9)).toEqual(new Array(9).fill(0));
  expect(result.displacement.slice(21, 24)).toEqual([0, 0.5, 0]);
  const rejected = computeSceneFlowReference(scene, 2);
  expect(rejected).toMatchObject({complete: 0, approximation: 0, validity: new Array(15).fill(0)});
  expect(rejected.displacement.every(Number.isNaN)).toBe(true);
});

it('preserves the supplied camera centre when correcting the ray basis', () => {
  const scene = createCorrectedCommonCentre();
  const parameters = getGPURasterSceneFlowParameterValues({
    firstCamera: encodeSceneFlowCamera(scene.firstCamera),
    secondCamera: {...encodeSceneFlowCamera(scene.secondCamera), viewMatrix: scene.secondViewMatrix}
  });
  // The first camera's right basis is already unit length. The packed second basis is corrected.
  expect(parameters[4]).toBe(1);
  expect(parameters[19]).toBe(1);
  expect(parameters[30]).toBeCloseTo(0, 8);
  expect(parameters[31]).toBe(0);
  expect(parameters[32]).toBe(0);
  expect(computeSceneFlowReference(scene).displacement).toEqual(new Array(9).fill(0));
});

it('uses the same integer-centered pinhole for row-major and splat camera records', () => {
  const intrinsics = [8, 0, 1.25, 0, 12, 2.75, 0, 0, 1];
  const extrinsics = [0, -1, 0, 2, 1, 0, 0, -3, 0, 0, 1, 4];
  const depthRange = {near: 0.5, far: 16};
  const splatCamera = getGPUSplatPerspectiveCameraFromCalibration(intrinsics, extrinsics, depthRange);
  expect(splatCamera.principalPoint).toEqual([1.75, 3.25]);
  expect(splatCamera.viewMatrix).toEqual([0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 2, -3, 4, 1]);
  const calibration = getGPUSplatPerspectiveCameraCalibration(splatCamera);
  expect(Array.from(calibration.intrinsics)).toEqual(intrinsics);
  expect(Array.from(calibration.extrinsics)).toEqual(extrinsics);
  const rasterCamera = {...calibration, ...depthRange};
  const packed = getGPURasterSceneFlowParameterValues({firstCamera: rasterCamera, secondCamera: splatCamera});
  expect(Array.from(packed.slice(0, 4))).toEqual([8, 12, 1.25, 2.75]);
  expect(packed.slice(0, 15)).toEqual(packed.slice(15, 30));
  expect(Array.from(packed.slice(30, 33))).toEqual([0, 0, 0]);
});

it('packs relative origins before float32 and rejects invalid live-calibration inputs', () => {
  const plane = createTranslatingPlane();
  const firstCamera = encodeSceneFlowCamera(plane.firstCamera);
  const secondCamera = encodeSceneFlowCamera(plane.secondCamera);
  const values = getGPURasterSceneFlowParameterValues({firstCamera, secondCamera, maximumDepthDifference: 2});
  expect(values).toHaveLength(GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH);
  expect(Array.from(values.slice(30))).toEqual([0.25, -0.5, 0, 2]);
  const packFirst = (change: Partial<typeof firstCamera>) =>
    getGPURasterSceneFlowParameterValues({firstCamera: {...firstCamera, ...change}, secondCamera});
  expect(() => packFirst({kind: 'slice' as 'perspective'})).toThrow(
    /^raster-scene-flow firstCamera.kind must be 'perspective'/
  );
  expect(() => packFirst({viewMatrix: new Array(16).fill(0)})).toThrow(
    /^raster-scene-flow firstCamera camera.viewMatrix must be a rigid transform/
  );
  expect(() => packFirst({focalLength: [0, 1]})).toThrow(
    /^raster-scene-flow firstCamera camera.focalLength\[0\] must be positive/
  );
  expect(() => packFirst({focalLength: [2 ** -140, 1]})).toThrow(
    /^raster-scene-flow firstCamera.focalLength\[0\] must be a finite number in/
  );
  expect(() => packFirst({near: 2 ** -140})).toThrow(
    /^raster-scene-flow firstCamera.near must be a finite number in/
  );
  expect(() => packFirst({far: 2 ** 127})).toThrow(
    /^raster-scene-flow firstCamera.far must be a finite number in/
  );
  expect(() => packFirst({far: firstCamera.near})).toThrow(
    /^raster-scene-flow firstCamera camera.near.*camera.far/
  );
  expect(() =>
    getGPURasterSceneFlowParameterValues({firstCamera, secondCamera, maximumDepthDifference: -1})
  ).toThrow(/^raster-scene-flow maximumDepthDifference must be a finite number in \[0,/);
  const withTranslation = (camera: typeof firstCamera, translation: number) => {
    const viewMatrix = [...camera.viewMatrix];
    viewMatrix[12] = translation;
    return {...camera, viewMatrix};
  };
  expect(() =>
    getGPURasterSceneFlowParameterValues({
      firstCamera: withTranslation(firstCamera, 2 ** 127),
      secondCamera: withTranslation(secondCamera, -(2 ** 127))
    })
  ).toThrow(/^raster-scene-flow camera origin difference\[0\] must be a finite number in/);
});

it('refuses invalid image dimensions, coordinate context and view layouts', () => {
  const {props, graph, view, buffer} = createFixture();
  const refusal = (change: Partial<GPURasterSceneFlowProps>, message: RegExp) =>
    expect(() => new GPURasterSceneFlow({...props, ...change})).toThrow(message);
  refusal({grid: undefined}, /^scene-flow-test grid must declare width and height/);
  refusal({grid: {width: 0, height: 2}}, /^scene-flow-test grid.width.*1.*8192/);
  refusal({grid: {width: 2, height: 1.5}}, /^scene-flow-test grid.height.*1.*8192/);
  refusal({grid: {width: 8193, height: 1}}, /^scene-flow-test grid.width.*1.*8192/);
  refusal({grid: {width: 4096, height: 2049}}, /^scene-flow-test grid pixel count.*8388608/);
  refusal(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle', units: 'meters'}},
    /^scene-flow-test spatialContext does not support longitude-latitude/
  );
  refusal(
    {spatialContext: {coordinateSpace: 'planar', metric: 'native'}},
    /^scene-flow-test spatialContext.units must be 'meters'/
  );
  refusal({flow: undefined}, /^scene-flow-test flow must supply packed float32 u and v views/);
  refusal(
    {flow: {...props.flow, u: view('uint32', 6) as unknown as GraphDataView<'float32'>}},
    /^scene-flow-test flow.u must be packed, uint32-aligned float32/
  );
  const strided = graph.createDataView(buffer(48), {format: 'float32', length: 6, byteStride: 8});
  refusal({flow: {...props.flow, v: strided}}, /^scene-flow-test flow.v must be packed, uint32-aligned float32/);
  refusal({mask: view('uint32', 5)}, /^scene-flow-test mask must have 6 rows/);
  refusal({inputComplete: view('uint32', 2)}, /^scene-flow-test inputComplete must have 1 rows/);
  refusal({parameters: view('float32', 33)}, /^scene-flow-test parameters must have 34 rows/);
});

it('refuses uncalibrated depth bands and unwritable or overlapping output layouts', () => {
  const {props, view} = createFixture();
  const {firstDepth, secondDepth, output} = props;
  const refusal = (change: Partial<GPURasterSceneFlowProps>, message: RegExp) =>
    expect(() => new GPURasterSceneFlow({...props, ...change})).toThrow(message);
  refusal({firstDepth: undefined}, /^scene-flow-test firstDepth must be a packed float32 buffer band/);
  refusal(
    {secondDepth: {...secondDepth, format: 'uint32' as 'float32'}},
    /^scene-flow-test secondDepth must be a packed float32 buffer band/
  );
  refusal(
    {firstDepth: {...firstDepth, scale: 2}},
    /^scene-flow-test firstDepth.scale and offset must be identity/
  );
  refusal(
    {secondDepth: {...secondDepth, noDataValue: -1}},
    /^scene-flow-test secondDepth.noDataValue must be NaN or omitted/
  );
  refusal(
    {firstDepth: {...firstDepth, storage: {...firstDepth.storage, values: view('float32', 1)}}},
    /^scene-flow-test firstDepth.storage.values must have 6 rows/
  );
  refusal(
    {secondDepth: {...secondDepth, validity: view('uint32', 1)}},
    /^scene-flow-test secondDepth.validity must have 6 rows/
  );
  refusal({output: undefined}, /^scene-flow-test output must supply displacement, validity and status/);
  refusal(
    {output: {...output, status: undefined as unknown as typeof output.status}},
    /^scene-flow-test output.status must supply complete and approximation/
  );
  refusal(
    {output: {...output, displacement: view('float32x3', 5)}},
    /^scene-flow-test output.displacement must have 6 rows/
  );
  refusal(
    {output: {...output, validity: view('uint32', 5)}},
    /^scene-flow-test output.validity must have 6 rows/
  );
  refusal(
    {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
    /^scene-flow-test output.status.complete must have 1 rows/
  );
  refusal(
    {output: {...output, status: {...output.status, approximation: view('uint32', 2)}}},
    /^scene-flow-test output.status.approximation must have 1 rows/
  );
  refusal(
    {output: {...output, status: {...output.status, overflow: view('uint32', 1)} as typeof output.status}},
    /^scene-flow-test output.status.overflow/
  );
  refusal(
    {output: {...output, status: {...output.status, approximation: output.status.complete}}},
    /^scene-flow-test output.status.complete.*output.status.approximation.*must not overlap/
  );
  refusal(
    {output: {...output, validity: props.mask}},
    /^scene-flow-test.*output.validity conflicts with mask/
  );
});

it('snapshots masks, dimensions and status bindings and uses at most eight bindings per pass', () => {
  const {props, graph, view} = createFixture();
  const originalDepth = props.secondDepth.storage.values;
  const originalFlow = props.flow.u;
  const originalMask = props.mask;
  const originalComplete = props.output.status.complete;
  const contributor = new GPURasterSceneFlow(props);
  props.grid.width = 200;
  props.secondDepth.storage.values = view('float32', 6);
  props.flow.u = view('float32', 6);
  props.mask = view('uint32', 6);
  props.output.status.complete = view('uint32', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual([
    'scene-flow-test-prepare',
    'scene-flow-test-gather',
    'scene-flow-test-lift'
  ]);
  const [prepareNode, gatherNode, liftNode] = nodes;
  const uses = (
    node: (typeof nodes)[number],
    port: GraphDataView,
    usage: 'storage-read' | 'storage-read-write'
  ) =>
    node.resources?.some(
      resource => 'buffer' in resource && resource.buffer === port && resource.usage === usage
    );
  expect(uses(prepareNode, originalComplete, 'storage-read-write')).toBe(true);
  expect(uses(gatherNode, originalComplete, 'storage-read')).toBe(true);
  expect(uses(gatherNode, originalMask, 'storage-read')).toBe(true);
  expect(uses(gatherNode, originalDepth, 'storage-read')).toBe(true);
  expect(uses(gatherNode, originalFlow, 'storage-read')).toBe(true);
  expect(uses(liftNode, originalFlow, 'storage-read')).toBe(true);
  const [prepare, gather, lift] = getGPUCommandNodeKernelSources(nodes).map(kernel => kernel.source);
  expect([prepare, gather, lift].map(source => source.match(/@binding\(/g)?.length)).toEqual([4, 8, 8]);
  expect(prepare).toContain('inputComplete[inputCompleteOffset] == 1u');
  expect(gather).toContain('const WIDTH = 3u;');
  expect(gather).toContain('var<storage, read> secondDepthValues');
  const finiteCheck = gather.indexOf('if (!isFiniteValue(flow.x) || !isFiniteValue(flow.y))');
  expect(finiteCheck).toBeGreaterThanOrEqual(0);
  expect(gather.indexOf('let whole = vec2i(flow)')).toBeGreaterThan(finiteCheck);
  expect(gather).toContain('if (fraction.x > 0.0)');
  const depthProductCheck = lift.indexOf('if (any(largestLateral > maximum / max(depth, 1.0)))');
  expect(depthProductCheck).toBeGreaterThanOrEqual(0);
  expect(lift.indexOf('vec3f(anchorLateral * depth, depth)')).toBeGreaterThan(depthProductCheck);
  expect(lift.indexOf('vec3f(fractionalLateral * depth, 0.0)')).toBeGreaterThan(depthProductCheck);
  expect(lift).toContain('let word = displacementOffset + 3u * index;');
  expect(lift).toContain('var result = vec3f(getNaN());');
});

it('checks the device binding limit before declaring scratch or nodes', () => {
  const {props, graph, device} = createFixture();
  Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {value: 7});
  const before = getAuditResourceCounts({graph, device});
  const contributor = new GPURasterSceneFlow(props);
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^scene-flow-test kernel storage binding count.*7/
  );
  expect(getAuditResourceCounts({graph, device})).toEqual(before);
});

it('declares packed operation outputs and rejects aliased or missing graph value names', () => {
  const props: RasterSceneFlowOperationProps = {
    grid: {width: 3, height: 2},
    firstDepth: {values: 'first-depth'},
    secondDepth: {values: 'second-depth'},
    flow: {u: 'horizontal', v: 'vertical'},
    parameters: 'camera-words',
    output: {
      displacement: 'motion',
      validity: 'valid',
      status: {complete: 'complete-word', approximation: 'approximation-word'}
    }
  };
  const operation = new GPURasterSceneFlowOperation(props);
  expect(operation.outputs['displacement']).toEqual({value: 'motion', format: 'float32x3', length: 6});
  expect(operation.outputs['complete']).toEqual({value: 'complete-word', format: 'uint32', length: 1});
  expect(() =>
    new GPURasterSceneFlowOperation({...props, output: {...props.output, displacement: 'horizontal'}})
  ).toThrow(/^raster-scene-flow outputs.displacement must name a graph value/);
  expect(() => new GPURasterSceneFlowOperation({...props, flow: {...props.flow, v: ''}})).toThrow(
    /^raster-scene-flow inputs.flowV must be a non-empty graph value name/
  );
});
