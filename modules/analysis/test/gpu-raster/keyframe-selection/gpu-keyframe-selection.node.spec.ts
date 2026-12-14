// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUCompactOutput} from '@luma-contributors/analysis/analysis-core';
import {afterEach, expect, it} from 'vitest';
import {
  getGPUKeyframeSelectionParameterValues,
  GPUKeyframeSelection,
  type GPUKeyframeSelectionProps
} from '../../../src/raster-analysis/image-feature-match/keyframe-selection/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  CERTIFIED_INPUTS,
  createKeyframeScene,
  createKeyframeThresholdScene,
  PARAMETERS,
  QUARTER_TURN_PARALLAX,
  referenceKeyframes,
  THRESHOLD_PARAMETERS
} from './keyframe-selection-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture() {
  const context = createKernelAuditContext('keyframe-node');
  const {device, view} = context;
  devices.push(device);
  const scalar = () => view('uint32', 1);
  const props: GPUKeyframeSelectionProps = {
    id: 'keyframe-node',
    frameCount: 4,
    trackCount: 2,
    poses: view('float32', 48),
    positions: view('float32', 16),
    mask: view('uint32', 8),
    parameters: view('float32', 7),
    observationStatus: {complete: scalar()},
    matches: {
      frameRows: view('uint32', 5),
      status: {count: scalar(), complete: scalar(), overflow: scalar()}
    },
    output: {
      ids: view('uint32', 3),
      poses: view('float32', 36),
      matches: {validity: view('uint32', 5)},
      status: {
        count: scalar(),
        requiredCount: scalar(),
        overflow: scalar(),
        invalidCount: scalar(),
        iterationCount: scalar(),
        iterationLimitReached: scalar(),
        complete: scalar(),
        approximation: scalar()
      }
    }
  };
  return {...context, props};
}

it('chooses translation, survival loss and overlap loss and skips stationary or rotating frames', () => {
  const scene = createKeyframeScene();
  // Frames 1 and 2 keep all four seed tracks. Translation is one world unit at depth four,
  // giving angular displacements below 0.25 rad and a mean above 0.1 rad at frame 3.
  // Frame 4 has overlap 2/4 > 0.45, but survival 2/4 < 0.75.
  // Frame 6 has survival 2/2 and overlap 2/5 < 0.45. Frames 5 and 7 pause at those references.
  const result = referenceKeyframes(scene, CERTIFIED_INPUTS);
  expect(result.frameRows).toEqual([0, 3, 4, 6]);
  expect(result.matchValidity).toEqual([1, 1, 0, 1, 1, 1, 0, 0, 1]);
  expect(result.status).toEqual({
    count: 4,
    requiredCount: 4,
    overflow: 0,
    invalidCount: 0,
    iterationCount: 8,
    iterationLimitReached: 0,
    complete: 1,
    approximation: 1
  });
  const disallowParallax = {...PARAMETERS, minimumParallax: 0.4};
  expect(referenceKeyframes(scene, {parameters: disallowParallax}).frameRows).toEqual([0, 4, 6]);
  expect(
    referenceKeyframes(scene, {
      parameters: {...PARAMETERS, minimumTrackSurvival: 0.5, minimumOverlap: 0.5},
      budget: 5
    }).frameRows
  ).toEqual([0, 3]);
});

it('keeps the chronological prefix under truncation and publishes zero on an empty budget', () => {
  const scene = createKeyframeScene();
  const short = referenceKeyframes(scene, {capacity: 2, budget: 7});
  expect(short.frameRows).toEqual([0, 3]);
  expect(short.poses).toEqual([
    ...scene.poseWords.subarray(0, 12),
    ...scene.poseWords.subarray(36, 48)
  ]);
  expect(short.poses[1]).toBe(0x80000000);
  expect(short.matchValidity).toEqual([0, 0, 0, 1, 1, 0, 0, 0, 1]);
  expect(short.status).toMatchObject({
    count: 2,
    requiredCount: 4,
    overflow: 1,
    iterationCount: 7,
    iterationLimitReached: 1,
    complete: 0
  });
  expect(referenceKeyframes(scene, {budget: 0}).status).toEqual({
    count: 0,
    requiredCount: 0,
    overflow: 0,
    invalidCount: 0,
    iterationCount: 0,
    iterationLimitReached: 1,
    complete: 0,
    approximation: 0
  });
});

it('rejects a reflection and skips a frame whose only advertised observation is non-finite', () => {
  const scene = createKeyframeScene();
  scene.poseWords[0] = 0xbf800000;
  for (let trackRow = 0; trackRow < scene.trackCount; trackRow++) {
    scene.mask[trackRow * scene.frameCount + 1] = 0;
  }
  scene.mask[1] = 1;
  scene.positions[2] = NaN;
  const result = referenceKeyframes(scene);
  expect(result.frameRows).toEqual([2, 3, 4, 6]);
  expect(result.status).toMatchObject({invalidCount: 2, complete: 0, iterationCount: 8});
});

it('leaves supplied but uncertified matches and observations outside the completeness certificate', () => {
  const scene = createKeyframeThresholdScene([[0]]);
  const certified = referenceKeyframes(scene, CERTIFIED_INPUTS);
  expect(certified.status.complete).toBe(1);
  for (const options of [{observationComplete: 1}, {matchComplete: 1}, {}]) {
    expect(referenceKeyframes(scene, options)).toEqual({
      ...certified,
      status: {...certified.status, complete: 0}
    });
  }
  expect(
    referenceKeyframes({...scene, matchFrameRows: new Uint32Array()}, {observationComplete: 1})
      .status.complete
  ).toBe(1);
});

it('pins exact count thresholds and the positive quantized angular boundary', () => {
  const survival = createKeyframeThresholdScene([
    [0, 1, 2],
    [0, 1]
  ]);
  const threshold = Math.fround(2 / 3);
  expect(threshold).toBe(0.6666666865348816);
  expect(
    referenceKeyframes(survival, {
      parameters: {...THRESHOLD_PARAMETERS, minimumTrackSurvival: threshold}
    }).frameRows
  ).toEqual([0, 1]);
  const changedTracks = createKeyframeThresholdScene([
    [0, 1],
    [1, 2]
  ]);
  expect(
    referenceKeyframes(changedTracks, {
      parameters: {...THRESHOLD_PARAMETERS, minimumOverlap: 0.5, minimumTrackSurvival: 0.5}
    }).frameRows
  ).toEqual([0, 1]);
  expect(
    referenceKeyframes(changedTracks, {
      parameters: {...THRESHOLD_PARAMETERS, minimumTrackSurvival: 0.5}
    }).frameRows
  ).toEqual([0]);
  const quarterTurn = createKeyframeThresholdScene([[0], [0]], 'quarter-turn');
  expect(
    referenceKeyframes(quarterTurn, {
      parameters: {...THRESHOLD_PARAMETERS, minimumParallax: QUARTER_TURN_PARALLAX}
    }).frameRows
  ).toEqual([0, 1]);
  expect(
    referenceKeyframes(quarterTurn, {
      parameters: {...THRESHOLD_PARAMETERS, minimumParallax: QUARTER_TURN_PARALLAX + 2 ** -20}
    }).frameRows
  ).toEqual([0]);
});

it('gives identical rays zero angle and excludes pixels outside the documented range', () => {
  const translation = createKeyframeThresholdScene([[0], [0]], 'along-ray');
  expect(referenceKeyframes(translation, {parameters: THRESHOLD_PARAMETERS}).frameRows).toEqual([
    0
  ]);
  const extreme = createKeyframeThresholdScene([[0], [0]]);
  extreme.positions[2] = 1e38;
  expect(
    referenceKeyframes(extreme, {
      ...CERTIFIED_INPUTS,
      parameters: {...THRESHOLD_PARAMETERS, focalLengthX: 1e-6}
    }).status
  ).toMatchObject({invalidCount: 1, complete: 0});
});

it.each([
  ['focalLengthX', 0],
  ['focalLengthY', Infinity],
  ['principalPointX', -1e10],
  ['principalPointY', NaN],
  ['minimumOverlap', -0.01],
  ['minimumParallax', Math.PI + 0.01],
  ['minimumTrackSurvival', 1.01]
] as const)('checks the calibration or threshold bound for %s', (field, value) => {
  expect(() => getGPUKeyframeSelectionParameterValues({...PARAMETERS, [field]: value})).toThrow(
    new RegExp(`^keyframe-selection ${field}.*\\[`)
  );
});

it('packs intrinsics before the three thresholds', () => {
  expect(Array.from(getGPUKeyframeSelectionParameterValues(PARAMETERS))).toEqual([
    8,
    12,
    20,
    24,
    Math.fround(0.45),
    Math.fround(0.1),
    0.75
  ]);
  const edges = getGPUKeyframeSelectionParameterValues({
    ...PARAMETERS,
    focalLengthX: 1e-6,
    minimumParallax: Math.PI
  });
  expect(edges[0]).toBe(Math.fround(1e-6));
  expect(edges[5]).toBe(Math.fround(Math.PI));
});

it.each([
  [{frameCount: 65}, /frameCount.*\[1, 64\]/],
  [{trackCount: 257}, /trackCount.*\[1, 256\]/],
  [{trackCount: 0}, /trackCount.*\[1, 256\]/],
  [{maximumIterations: 5}, /maximumIterations.*\[0, 4\]/],
  [{spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}}, /spatialContext/],
  [{spatialContext: {coordinateSpace: 'planar', metric: 'native'}}, /spatialContext/],
  [
    {spatialContext: {coordinateSpace: 'planar', metric: 'none', datum: 'EPSG:4326'}},
    /spatialContext.*without a frame or datum/
  ],
  [{matches: undefined}, /matches and output.matches must be supplied together/]
] as const)('refuses unsupported construction options %j', (patch, message) => {
  const {props} = fixture();
  expect(() => new GPUKeyframeSelection({...props, ...patch})).toThrow(
    new RegExp(`^keyframe-node.*${message.source}`)
  );
});

it('checks required formats, lengths, optional scalar ports and storage usage', () => {
  const {props, view, graph} = fixture();
  const matchValidity = view('uint32', 4);
  const cases: readonly [Partial<GPUKeyframeSelectionProps>, RegExp][] = [
    [{parameters: view('float32', 6)}, /parameters must have 7 rows/],
    [{poses: view('uint32', 48) as unknown as GraphDataView<'float32'>}, /poses must be packed/],
    [{positions: view('float32', 15)}, /positions must have 16 rows/],
    [{mask: view('uint32', 7)}, /mask must have 8 rows/],
    [
      {observationStatus: {complete: view('uint32', 2)}},
      /observationStatus.complete must have 1 rows/
    ],
    [{output: {...props.output, ids: view('uint32', 5)}}, /output.ids length.*\[1, 4\]/],
    [{output: {...props.output, poses: view('float32', 35)}}, /output.poses must have 36 rows/],
    [
      {output: {...props.output, matches: {validity: matchValidity}}},
      /output.matches.validity must have 5 rows/
    ],
    [{matches: {frameRows: view('uint32', 262_145)}}, /matches.frameRows length.*262144/],
    [
      {matches: {frameRows: view('uint32', 5), status: {count: view('uint32', 3)}}},
      /matches.status.count must have 1 rows/
    ],
    [
      {
        mask: graph.createDataView(
          graph.createTransientBuffer({
            id: 'no-storage',
            byteLength: 32,
            usage: Buffer.COPY_DST
          }),
          {format: 'uint32', length: 8}
        )
      },
      /mask buffer usage must include Buffer.STORAGE/
    ]
  ];
  for (const [patch, message] of cases) {
    expect(() => new GPUKeyframeSelection({...props, ...patch})).toThrow(
      new RegExp(`^keyframe-node.*${message.source}`)
    );
  }
});

it('rejects unsupported status destinations, physical aliases and foreign graphs', () => {
  const {props, view} = fixture();
  const {output} = props;
  const status = {...output.status, converged: view('uint32', 1)};
  expect(() => new GPUKeyframeSelection({...props, output: {...output, status}})).toThrow(
    /^keyframe-node.*output.status.converged has no writer/
  );
  expect(
    () =>
      new GPUKeyframeSelection({
        ...props,
        output: {...output, status: {...output.status, overflow: output.status.count}}
      })
  ).toThrow(/^keyframe-node.*output.status.(count|overflow).*overlap/);
  expect(
    () =>
      new GPUKeyframeSelection({
        ...props,
        output: {
          ...output,
          status: {...output.status, complete: props.observationStatus!.complete!}
        }
      })
  ).toThrow(/^keyframe-node.*outputs must not share buffers with inputs/);
  const foreign = fixture();
  expect(() => new GPUKeyframeSelection({...props, poses: foreign.props.poses})).toThrow(
    /^keyframe-node.*poses must belong to the parameters graph/
  );
  expect(() => new GPUKeyframeSelection(props).getCommandNodes(foreign.graph)).toThrow(
    /^keyframe-node.*views must belong to the target graph/
  );
});

it('snapshots the schedule and nested destinations and declares bounded gated kernels', () => {
  const {graph, props, view} = fixture();
  props.maximumIterations = 2;
  const producer = new GPUKeyframeSelection(props);
  props.maximumIterations = 0;
  props.trackCount = 999;
  props.output.status.complete = view('uint32', 2);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
  const decisions = nodes.filter(node => /^keyframe-node-select-/.test(node.id));
  expect(decisions.map(node => node.id)).toEqual([
    'keyframe-node-select-0',
    'keyframe-node-select-1'
  ]);
  const gate = decisions[0]?.condition;
  if (gate?.source !== 'gpu') throw new Error('Missing keyframe round dispatch condition');
  expect(gate).toMatchObject({id: 'keyframe-node-dispatch-0', mode: 'indirect', byteOffset: 0});
  expect(gate.buffer.id).toBe('keyframe-node-dispatch');
  for (const frameRow of [0, 1]) {
    for (const id of [
      `keyframe-node-compare-${frameRow}`,
      `keyframe-node-select-${frameRow}`,
      `keyframe-node-reduce-counts-${frameRow}-level-0`,
      `keyframe-node-reduce-counts-${frameRow}-finalize`,
      `keyframe-node-reduce-angles-${frameRow}-level-0`,
      `keyframe-node-reduce-angles-${frameRow}-finalize`
    ]) {
      const node = nodes.find(candidate => candidate.id === id);
      expect(node?.condition).toEqual(gate);
      expect(node?.resources).toContainEqual(
        expect.objectContaining({
          usage: 'indirect',
          buffer: expect.objectContaining({buffer: gate.buffer})
        })
      );
    }
  }
  const bearingGate = nodes.find(node => node.id === 'keyframe-node-prepare-bearings')?.condition;
  expect(bearingGate).toMatchObject({
    id: 'keyframe-node-dispatch-1',
    buffer: gate.buffer,
    byteOffset: 12
  });
  const sources = getParsedKernelSources(nodes);
  expect(sources.constantsById.get('keyframe-node-prepare-bearings')).toMatchObject({
    BUDGET: 2,
    FRAME_COUNT: 4
  });
  expect(sources.get('keyframe-node-compare-1')).toContain(
    'guardedAtan2(length(cross(first, second))'
  );
  expect(sources.get('keyframe-node-publish-keyframes')).toContain('= poses[posesOffset + index]');
  const compact: GPUCompactOutput = props.output;
  expect(compact.ids).toBe(props.output.ids);
  expect(sources.get('keyframe-node-publish-keyframes')).toContain(
    'retainedIds[retainedIdsOffset + rank]'
  );
});

it('preflights device binding limits for caller views and bearing scratch', () => {
  const {device, graph, props, view} = fixture();
  const ordinary = new GPUKeyframeSelection(props);
  const manyTracks = new GPUKeyframeSelection({
    ...props,
    trackCount: 64,
    positions: view('float32', 512),
    mask: view('uint32', 256)
  });
  Object.assign(device.limits, {maxStorageBufferBindingSize: 128});
  expect(() => ordinary.getCommandNodes(graph)).toThrow(
    /^keyframe-node.*input and output storage bindings needs 192 bytes.*limit 128/
  );
  Object.assign(device.limits, {maxStorageBufferBindingSize: 3000});
  expect(() => manyTracks.getCommandNodes(graph)).toThrow(
    /^keyframe-node.*keyframe scratch storage bindings needs 4096 bytes.*limit 3000/
  );
});

it.each([
  ['maxStorageBuffersPerShaderStage', 6, 7],
  ['maxComputeWorkgroupSizeX', 128, 256],
  ['maxComputeInvocationsPerWorkgroup', 128, 256],
  ['maxComputeWorkgroupStorageSize', 2048, 3072]
] as const)('preflights %s before registration and permits a same-ID retry', (limit, available, required) => {
  const context = fixture();
  const {device, graph, props} = context;
  const positiveBudget = new GPUKeyframeSelection(props);
  Object.assign(device.limits, {[limit]: available});
  const before = getAuditResourceCounts(context);
  expect(() => positiveBudget.getCommandNodes(graph)).toThrow(
    new RegExp(`^keyframe-node device\\.${limit} must be at least ${required}`)
  );
  expect(getAuditResourceCounts(context)).toEqual(before);

  const retry = new GPUKeyframeSelection({...props, maximumIterations: 0});
  expect(retry.getCommandNodes(graph)).toHaveLength(retry.estimatedCommandNodeCount);
});

it('declares the zero-budget route without match or observation status ports', () => {
  const {graph, props} = fixture();
  const producer = new GPUKeyframeSelection({
    ...props,
    maximumIterations: 0,
    matches: undefined,
    observationStatus: undefined,
    output: {...props.output, matches: undefined}
  });
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes.map(node => node.id)).toEqual([
    'keyframe-node-initialize',
    'keyframe-node-initialize-frames',
    'keyframe-node-publish-keyframes',
    'keyframe-node-publish-count',
    'keyframe-node-publish-completeness'
  ]);
  expect(getParsedKernelSources(nodes).get('keyframe-node-initialize')).toContain(
    'let suppliedMatchCount = 0u;'
  );
});
