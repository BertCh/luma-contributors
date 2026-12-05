// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUMultiCameraAssociation,
  GPU_MULTI_CAMERA_VISIBILITY,
  MULTI_CAMERA_MISSING,
  getGPUMultiCameraAssociationParameterValues,
  getGPUMultiCameraAssociationTrackStateWordCount,
  type GPUMultiCameraAssociationCamera,
  type GPUMultiCameraAssociationProps
} from '../../../src/pointcloud-analysis/multi-camera-association/index';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS} from '../../../src/raster-analysis/cross-view-point-query/index';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  createAssociationReference,
  makeAppearanceHandoverScenes,
  makeDiagonalBaselineScene,
  makeGateScenes,
  makeHandoverScenes,
  makeMixedConflictScene,
  makeShortBaselineAttachmentScene,
  makeUninformativePairScene,
  MISSING
} from './multi-camera-association-reference';

function makeViews() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const uints = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const floats = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const scalar = (name: string) => uints(name, 1);
  const importedState = (id: string, length: number) =>
    graph.createDataView(graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}), {
      format: 'uint32',
      length
    });
  const props: GPUMultiCameraAssociationProps = {
    cameras: [
      {
        width: 32,
        height: 32,
        detections: uints('detections', 10),
        embeddings: floats('embedding', 2)
      },
      {
        width: 32,
        height: 32,
        objectBoxes: uints('boxes', GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
        occlusionDepth: floats('depth', 1024)
      }
    ],
    calibration: floats('calibration', 32),
    cameraValidity: uints('camera-validity', 2),
    parameters: uints('parameters', 9),
    trackCapacity: 2,
    embeddingDimension: 2,
    inputComplete: scalar('input-complete'),
    trackState: importedState('state', getGPUMultiCameraAssociationTrackStateWordCount(2, 2)),
    output: {
      objectIds: uints('object-ids', 2),
      validity: uints('validity', 2),
      tracks: uints('tracks', 16),
      membership: uints('membership', 4),
      visibility: uints('visibility', 4),
      status: {
        count: scalar('count'),
        requiredCount: scalar('required-count'),
        overflow: scalar('overflow'),
        invalidCount: scalar('invalid-count'),
        unresolvedCount: scalar('unresolved-count'),
        iterationLimitReached: scalar('iteration-limit'),
        complete: scalar('complete'),
        converged: scalar('converged')
      }
    }
  };
  return {graph, uints, floats, importedState, props};
}

it('refuses invalid shapes, formats, coordinate spaces and tuple alignment at construction', () => {
  const {props, uints, floats, importedState} = makeViews();
  const [first, second] = props.cameras;
  const oneCameraCalibration = floats('one-camera-calibration', 16);
  const oneCamera = {calibration: oneCameraCalibration, cameraValidity: undefined};
  const refusals: [Partial<GPUMultiCameraAssociationProps>, string][] = [
    [{cameras: []}, 'cameras.length must be an integer in [1, 8]'],
    [{cameras: Array(9).fill(first)}, 'cameras.length must be an integer in [1, 8]'],
    [{cameras: [undefined as never], ...oneCamera}, 'cameras[0] must supply width and height'],
    [{cameras: [{...first, width: 0}, second]}, 'cameras[0].width must be an integer in [1, 4096]'],
    [
      {cameras: [first, {...second, height: 4097}]},
      'cameras[1].height must be an integer in [1, 4096]'
    ],
    [
      {cameras: [{...first, detections: uints('broken-slot', 11)}, second]},
      'cameras[0].detections must contain whole 10-word records'
    ],
    [
      {cameras: [first, {...second, objectBoxes: uints('broken-record', 15)}]},
      'cameras[1].objectBoxes must contain whole 16-word records'
    ],
    [
      {cameras: [{...first, objectBoxes: uints('extra-box-slot', 32)}, second]},
      'cameras[0].objectBoxes must contain the same number of slots as detections'
    ],
    [
      {cameras: [{width: 32, height: 32}], ...oneCamera},
      'total camera detection slots must be an integer in [1, 64]'
    ],
    [
      {cameras: [{width: 32, height: 32, detections: uints('too-many', 650)}], ...oneCamera},
      'total camera detection slots must be an integer in [1, 64]'
    ],
    [{embeddingDimension: 1537}, 'embeddingDimension must be an integer in [0, 1536]'],
    [
      {embeddingDimension: 0, trackState: importedState('no-embedding-state', 18)},
      'cameras[0].embeddings requires positive embeddingDimension and detection slots'
    ],
    [{embeddingDimension: 3}, 'trackState must have 24 rows'],
    [
      {cameras: [{...first, embeddings: floats('short-embedding', 1)}, second]},
      'cameras[0].embeddings must have 2 rows'
    ],
    [
      {cameras: [first, {...second, occlusionDepth: floats('short-depth', 1)}]},
      'cameras[1].occlusionDepth must have 1024 rows'
    ],
    [{trackCapacity: 65}, 'trackCapacity must be an integer in [1, 64]'],
    [
      {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'kilometers'}},
      'spatialContext'
    ],
    [{calibration: floats('short-calibration', 33)}, 'calibration must have 32 or 34 rows'],
    [{cameraValidity: uints('short-camera-validity', 1)}, 'cameraValidity must have 2 rows'],
    [
      {cameraValidity: floats('wrong-camera-validity-format', 2) as never},
      'cameraValidity must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {calibration: uints('wrong-calibration', 34) as never},
      'calibration must be packed, uint32-aligned float32 GPU data'
    ],
    [{parameters: uints('short-parameters', 8)}, 'parameters must have 9 rows'],
    [{trackState: uints('short-state', 1)}, 'trackState must have 22 rows'],
    [{trackState: uints('transient-state', 22)}, 'trackState must use non-transient storage'],
    [{inputComplete: uints('long-certificate', 2)}, 'inputComplete must have 1 rows'],
    [{output: undefined as never}, 'output must supply caller-owned association destinations'],
    [
      {output: {...props.output, status: undefined as never}},
      'output.status must supply named scalar destinations'
    ],
    [
      {output: {...props.output, objectIds: uints('short-ids', 1)}},
      'output.objectIds must have 2 rows'
    ],
    [
      {output: {...props.output, validity: uints('short-validity', 1)}},
      'output.validity must have 2 rows'
    ],
    [
      {output: {...props.output, tracks: uints('short-tracks', 15)}},
      'output.tracks must have 16 rows'
    ],
    [
      {output: {...props.output, membership: uints('short-membership', 3)}},
      'output.membership must have 4 rows'
    ],
    [
      {output: {...props.output, visibility: uints('short-visibility', 3)}},
      'output.visibility must have 4 rows'
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, complete: uints('long-complete', 2)}
        }
      },
      'output.status.complete must have 1 rows'
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, candidateOverflow: uints('long-candidate-overflow', 2)}
        }
      },
      'output.status.candidateOverflow must have 1 rows'
    ],
    [
      {output: {...props.output, status: {...props.output.status, complete: props.inputComplete!}}},
      'outputs must not share buffers with inputs: output.status.complete conflicts with inputComplete'
    ]
  ];
  for (const [change, message] of refusals) {
    expect(() => new GPUMultiCameraAssociation({...props, ...change})).toThrow(
      `multi-camera-association ${message}`
    );
  }
  expect(
    () =>
      new GPUMultiCameraAssociation({
        ...props,
        output: {...props.output, validity: props.output.objectIds}
      })
  ).toThrow(/multi-camera-association .*output\.(objectIds|validity)/);
  const unsupportedStatus = {...props.output.status, approximation: uints('unsupported', 1)};
  expect(
    () =>
      new GPUMultiCameraAssociation({
        ...props,
        output: {...props.output, status: unsupportedStatus}
      })
  ).toThrow(/multi-camera-association .*approximation/);
});

it('names each packed parameter refusal and retains the full integer settings words', () => {
  for (const [name, value] of [
    ['maximumDistance', 0],
    ['maximumReprojectionError', Infinity],
    ['minimumCosineSimilarity', -2],
    ['appearanceWeight', -1],
    ['minimumScore', 1.1],
    ['occlusionTolerance', NaN],
    ['maximumMissedFrames', 65536],
    ['reset', 2],
    ['frameGap', 0],
    ['frameGap', 1.5],
    ['frameGap', 0x100000000]
  ] as const) {
    expect(() => getGPUMultiCameraAssociationParameterValues({[name]: value})).toThrow(
      `multi-camera-association ${name} must`
    );
  }
  const words = getGPUMultiCameraAssociationParameterValues({
    maximumDistance: 0.125,
    maximumReprojectionError: 7.5,
    maximumMissedFrames: 65535,
    reset: 1,
    frameGap: 0xffffffff
  });
  expect(new Float32Array(words.buffer).slice(0, 2)).toEqual(Float32Array.of(0.125, 7.5));
  expect(words.slice(6)).toEqual(Uint32Array.of(65535, 1, 0xffffffff));
});

it('snapshots ports, emits both input routes and preflights graph ownership and binding limits', () => {
  const {graph, props} = makeViews();
  const contributor = new GPUMultiCameraAssociation(props);
  props.cameras[0].width = 7;
  props.output.tracks = props.output.objectIds;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('multi-camera-association-normalize-0')).toContain('vec2<f32>(32.0, 32.0)');
  expect(sources.get('multi-camera-association-normalize-0')).toContain('index * 10u');
  expect(sources.get('multi-camera-association-normalize-1')).toContain('index * 16u');
  expect(sources.get('multi-camera-association-spatial-cost')).toContain('getSymmetricEigen_4');
  expect(sources.get('multi-camera-association-group')).toContain('fitMembers(members)');
  expect(sources.get('multi-camera-association-group')).toContain(
    'cameraValidity[cameraValidityOffset + cameraIndex]'
  );
  expect(sources.get('multi-camera-association-publish-visibility-1')).toContain(
    'floor(pixel + vec2<f32>(0.5))'
  );
  expect(sources.get('multi-camera-association-temporal-cost')).toContain(
    'reprojectionCost(readObservation(row), previous)'
  );
  expect(sources.get('multi-camera-association-publish-visibility-1')).toContain(
    'localPoint.z - depth'
  );
  expect(() => contributor.getCommandNodes(makeViews().graph)).toThrow(
    'multi-camera-association views must belong to the target graph'
  );

  const constrained = makeViews();
  Object.assign(constrained.graph.device.limits, {maxStorageBuffersPerShaderStage: 7});
  expect(() =>
    new GPUMultiCameraAssociation(constrained.props).getCommandNodes(constrained.graph)
  ).toThrow('multi-camera-association storage bindings must be at most 7');
  const smallBinding = makeViews();
  Object.assign(smallBinding.graph.device.limits, {maxStorageBufferBindingSize: 100});
  expect(() =>
    new GPUMultiCameraAssociation(smallBinding.props).getCommandNodes(smallBinding.graph)
  ).toThrow('multi-camera-association calibration needs 128 bytes in one binding (limit 100)');
});

it('derives rig centres and stable handover IDs independently of the GPU fit', () => {
  const frames = makeHandoverScenes();
  const oracle = createAssociationReference(3, {maximumMissedFrames: 1});
  const first = oracle(frames[0]);
  expect(first.ids).toEqual([0, 1, 0, MISSING, MISSING, 1, 0, 1]);
  expect(first.membership.slice(0, 4)).toEqual([0, 2, MISSING, 6]);
  expect(first.visibility.slice(0, 4)).toEqual([1, 1, 2, 1]);
  expect(first.tracks[0]!.point[0]).toBeCloseTo(1, 10);
  expect(first.tracks[0]!.point[1]).toBeCloseTo(0, 10);
  expect(first.tracks[0]!.point[2]).toBeCloseTo(4, 10);
  expect(first.tracks[1]!.point).toEqual([-0.5, 1, 5]);

  const handover = oracle(frames[1]);
  expect(handover.ids[4]).toBe(0);
  expect(handover.visibility.slice(0, 4)).toEqual([0, 0, 1, 0]);
  expect(handover.tracks[0]!.point).toEqual([1.25, 0.25, 4]);
  expect(handover.tracks[1]!.missed).toBe(1);
  const bearing = oracle(frames[2]);
  expect(bearing.ids[4]).toBe(0);
  expect(bearing.tracks[0]!.centerUpdated).toBe(0);
  expect(bearing.tracks[1]).toBeUndefined();
  expect(oracle(frames[3]).status.complete).toBe(0);
  expect(oracle(frames[4]).ids[0]).toBe(2);
});

it('counts dropped localized groups and rejects rear, skewed and coincident rays', () => {
  const [tied, invalidRays, coincident, differentClassesAndDistance] = makeGateScenes();
  const oracle = createAssociationReference(1, {reset: 1, maximumReprojectionError: 1});
  const tieResult = oracle(tied);
  expect(tieResult.ids).toEqual([0, MISSING, 0, MISSING]);
  expect(tieResult.status).toMatchObject({
    count: 1,
    requiredCount: 3,
    overflow: 1,
    unresolvedCount: 2
  });
  expect(oracle(invalidRays).status).toMatchObject({count: 0, unresolvedCount: 4});
  expect(oracle(coincident).status).toMatchObject({count: 0, unresolvedCount: 2});
  expect(oracle(differentClassesAndDistance).status).toMatchObject({
    requiredCount: 4,
    unresolvedCount: 3
  });
});

it('keeps the original camera count when a nested getter removes a later camera', () => {
  const {graph, props} = makeViews();
  const [first, second] = props.cameras;
  const supplied: GPUMultiCameraAssociationCamera[] = [
    {
      ...first,
      get width() {
        supplied.pop();
        return first.width;
      }
    },
    second
  ];
  const contributor = new GPUMultiCameraAssociation({...props, cameras: supplied});
  expect(supplied).toHaveLength(1);
  const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
  expect(sources.get('multi-camera-association-publish-visibility-1')).toContain(
    'const CAMERA_COUNT = 2u;'
  );
});

it('localizes all redundant bearings and accepts a diagonal 11.3 micrometre baseline', () => {
  const redundant = createAssociationReference(2)(makeUninformativePairScene());
  expect(redundant.ids).toEqual([0, MISSING, 0, MISSING, 0, MISSING]);
  expect(redundant.membership.slice(0, 3)).toEqual([0, 2, 4]);
  expect(redundant.tracks[0]?.point[2]).toBeCloseTo(4, 10);

  const diagonal = createAssociationReference(2)(makeDiagonalBaselineScene());
  expect(diagonal.ids).toEqual([0, MISSING, 0, MISSING]);
  expect(diagonal.tracks[0]?.point[2]).toBeCloseTo(0.00004, 10);
});

it('retains a conflicting singleton bearing as unresolved and hands over using the chosen descriptor', () => {
  const conflicting = createAssociationReference(2)(makeMixedConflictScene(true));
  expect(conflicting.status).toMatchObject({
    count: 0,
    invalidCount: 1,
    unresolvedCount: 1,
    complete: 0
  });

  const [first, next] = makeAppearanceHandoverScenes();
  const oracle = createAssociationReference(3, {minimumCosineSimilarity: 0.7});
  expect(oracle(first).ids).toEqual([0, 1, 0, MISSING, MISSING, MISSING]);
  expect(oracle(next).ids[4]).toBe(0);
});

it('retains legacy inline camera flags and supports all-available bare calibration', () => {
  const {props, graph, floats} = makeViews();
  const legacy = new GPUMultiCameraAssociation({
    ...props,
    id: 'legacy-association',
    calibration: floats('legacy-calibration', 34),
    cameraValidity: undefined
  });
  const bare = new GPUMultiCameraAssociation({
    ...props,
    id: 'bare-association',
    cameraValidity: undefined
  });
  const legacySources = getParsedKernelSources(legacy.getCommandNodes(graph));
  const bareSources = getParsedKernelSources(bare.getCommandNodes(graph));
  expect(legacySources.get('legacy-association-group')).toContain('CALIBRATION_STRIDE + 16u');
  expect(bareSources.get('bare-association-group')).toContain(
    'fn readCameraValidity(cameraIndex: u32) -> u32 {\n  return CAMERA_AVAILABLE;'
  );
  expect(bareSources.get('bare-association-group')).not.toContain(
    'calibrationOffset + cameraIndex * CALIBRATION_STRIDE + 16u'
  );
});

it('uses the outer baseline when a lower-row bearing cannot localize with either neighbour', () => {
  const actual = createAssociationReference(2)(makeShortBaselineAttachmentScene());
  expect(actual.ids).toEqual([0, MISSING, 0, MISSING, 0, MISSING]);
  expect(actual.membership.slice(0, 3)).toEqual([0, 2, 4]);
  expect(actual.tracks[0]?.point[2]).toBeCloseTo(0.00004, 10);
});

it('binds separate shared camera records and refuses ambiguous or undersized ports', () => {
  const {props, graph, floats, uints} = makeViews();
  const cameraToRig = floats('camera-to-rig', 2 * GPU_POSE_RECORD_LAYOUT.wordCount);
  const intrinsics = createTransientView(graph, 'pinhole', 'float32x4', 2);
  const frameStamp = uints('frame-stamp', GPU_FRAME_STAMP_LAYOUT.wordCount);
  const shared = {
    ...props,
    calibration: undefined,
    cameraToRig,
    intrinsics,
    frameStamp,
    output: {
      ...props.output,
      boxes: uints('fused-boxes', 2 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords)
    }
  };
  const contributor = new GPUMultiCameraAssociation(shared);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('multi-camera-association-pack-camera')).toContain(
    'cameraPoses[cameraPosesOffset'
  );
  expect(sources.get('multi-camera-association-group')).toContain('poseRecordRotation(pose)');
  expect(sources.get('multi-camera-association-resolve-frame-gap')).toContain(
    'currentHigh - previousHigh - borrow'
  );
  expect(sources.get('multi-camera-association-publish-boxes')).toContain(
    'mergedCount[mergedCountOffset]'
  );
  for (const [overrides, message] of [
    [{calibration: props.calibration}, 'calibration cannot be combined'],
    [{cameraToWorld: cameraToRig}, 'exactly one of cameraToRig and cameraToWorld'],
    [{cameraToRig: floats('short-pose', 12)}, 'cameraToRig must have 24 rows'],
    [{intrinsics: undefined}, 'intrinsics must be supplied'],
    [{intrinsics: floats('short-pinhole', 4)}, 'intrinsics must have 8 rows'],
    [{frameStamp: uints('short-stamp', 3)}, 'frameStamp must have 4 rows'],
    [
      {output: {...props.output, boxes: uints('short-box-output', 16)}},
      'output.boxes must have 32 rows'
    ]
  ] as const) {
    expect(() => new GPUMultiCameraAssociation({...shared, ...overrides})).toThrow(
      `multi-camera-association ${message}`
    );
  }
});

it('uses shared missing IDs and matching numeric visibility codes across the two camera queries', () => {
  expect(MULTI_CAMERA_MISSING).toBe(MISSING);
  expect(GPU_MULTI_CAMERA_VISIBILITY.unavailable).toBe(
    GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.unavailable
  );
  expect(GPU_MULTI_CAMERA_VISIBILITY.observed).toBe(GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.visible);
  expect(GPU_MULTI_CAMERA_VISIBILITY.centerOccluded).toBe(
    GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.hidden
  );
  expect(GPU_MULTI_CAMERA_VISIBILITY.outsideImage).toBe(
    GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.outsideImage
  );
});
