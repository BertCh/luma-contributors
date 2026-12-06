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
import {
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {GPU_OBJECT_BOX_TRANSFORM_FLAGS} from '../../../src/pointcloud-analysis/object-box-transform/index';
import {PUBLISH_BOXES_BODY} from '../../../src/pointcloud-analysis/multi-camera-association/multi-camera-association-tracking-wgsl';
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
  makeNearestCentreScene,
  makeShortBaselineAttachmentScene,
  makeSeededAssociationScenes,
  makeUninformativePairScene,
  MISSING
} from './multi-camera-association-reference';
import {dispatchTrackKernel} from '../object-tracks-3d/track-kernel-audit';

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
    [{embeddingDimension: 3}, 'trackState must have 30 rows or 24 rows for legacy state'],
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
    [
      {trackState: uints('short-state', 1)},
      'trackState must have 28 rows or 22 rows for legacy state'
    ],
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
  // The reflection parser accepts "target" as an identifier, but WGSL reserves it.
  for (const {id, source} of sources.configurations) {
    const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, '');
    expect(code.match(/\btarget\b/g), id).toBeNull();
  }
  expect(sources.get('multi-camera-association-normalize-0')).toContain('vec2<f32>(32.0, 32.0)');
  expect(sources.get('multi-camera-association-normalize-0')).toContain('index * 10u');
  expect(sources.get('multi-camera-association-normalize-1')).toContain('index * 16u');
  expect(sources.get('multi-camera-association-spatial-cost')).toContain('getSymmetricEigen_4');
  expect(sources.get('multi-camera-association-group')).toContain('fitMembers(members)');
  expect(sources.get('multi-camera-association-group')).toContain(
    'cameraValidity[cameraValidityOffset + cameraIndex]'
  );
  const visibilityNode = nodes.find(
    node => node.id === 'multi-camera-association-publish-visibility-1'
  );
  expect(
    visibilityNode?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === props.cameras[1].occlusionDepth
    )
  ).toBe(true);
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

it('requires metre frame units even with no top-level unit declaration', () => {
  const {props} = makeViews();
  const makeContext = (name: string, metersPerUnit?: number) => ({
    coordinateSpace: 'planar' as const,
    metric: 'native' as const,
    frame: {kind: 'crs' as const, id: name, unit: {name, metersPerUnit}}
  });
  expect(
    () =>
      new GPUMultiCameraAssociation({
        ...props,
        spatialContext: makeContext('feet', 0.3048)
      })
  ).toThrow(/multi-camera-association spatialContext .*metersPerUnit.*0\.3048/);
  expect(
    () =>
      new GPUMultiCameraAssociation({
        ...props,
        spatialContext: makeContext('meters', 1)
      })
  ).not.toThrow();
  expect(
    () => new GPUMultiCameraAssociation({...props, spatialContext: makeContext('feet')})
  ).toThrow(/multi-camera-association spatialContext.*feet.*met(er|re)/i);
  expect(
    () =>
      new GPUMultiCameraAssociation({
        ...props,
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {id: 'projected-feet', kind: 'crs', crs: '+proj=tmerc +units=ft'}
        }
      })
  ).toThrow(/multi-camera-association spatialContext.*(ft|feet|foot).*met(er|re)/i);
  expect(
    () => new GPUMultiCameraAssociation({...props, spatialContext: makeContext('metre')})
  ).not.toThrow();
});

it('rejects copy-only parameters without reserving nodes or blocking a corrected retry', () => {
  const {graph, props, floats} = makeViews();
  const cameraToWorld = floats('world-poses', 24);
  const intrinsics = floats('intrinsics', 8);
  const copyOnly = graph.createDataView(
    graph.importBuffer({
      id: 'copy-only-parameters',
      byteLength: 36,
      usage: Buffer.COPY_DST
    }),
    {format: 'uint32', length: 9}
  );
  const settings = {
    ...props,
    calibration: undefined,
    cameraToWorld,
    intrinsics
  };
  expect(() =>
    graph.add(new GPUMultiCameraAssociation({...settings, parameters: copyOnly}))
  ).toThrow('multi-camera-association parameters buffer usage must include Buffer.STORAGE');
  expect(() => graph.add(new GPUMultiCameraAssociation(settings))).not.toThrow();
});

it('filters scores strictly below the threshold and ignores negative depth in the CPU twin', () => {
  const scene = makeNearestCentreScene(0.75, 1);
  const oracle = createAssociationReference(1, {
    reset: 1,
    minimumScore: 0.5,
    occlusionTolerance: 0
  });
  const frame = (score: number, depth: number) => ({
    ...scene,
    rows: [{...scene.rows[0]!, score}, ...scene.rows.slice(1)],
    cameras: [scene.cameras[0], {...scene.cameras[1], occluders: {[16 * 32 + 1]: depth}}]
  });
  const low = oracle(frame(0.25, 0.25));
  expect(low.ids).toEqual([MISSING, MISSING, MISSING, MISSING]);
  expect(low.status).toMatchObject({
    count: 0,
    invalidCount: 0,
    unresolvedCount: 0,
    complete: 1
  });
  for (const [depth, code] of [
    [0.25, 2],
    [-1, 4],
    [NaN, 4],
    [Infinity, 4],
    [0, 4]
  ]) {
    const accepted = oracle(frame(0.5, depth));
    expect(accepted.ids).toEqual([0, MISSING, MISSING, MISSING]);
    expect(accepted.visibility).toEqual([1, code]);
  }
});

it('checks the float64 CPU twin against labelled shuffled-camera groups from 24 seeded scenes', () => {
  const oracle = createAssociationReference(2, {reset: 1});
  for (const scene of makeSeededAssociationScenes()) {
    const actual = oracle(scene);
    expect(actual.ids).toEqual([0, 1, 1, 0]);
    expect(actual.membership).toEqual([0, 3, 1, 2]);
    expect(actual.visibility).toEqual([1, 1, 1, 1]);
    expect(actual.tracks.map(track => track?.point)).toEqual(
      scene.rows.slice(0, 2).map(row => row?.point)
    );
    expect(actual.status).toMatchObject({
      count: 2,
      requiredCount: 2,
      invalidCount: 0,
      unresolvedCount: 0,
      complete: 1
    });
  }
});

it('declares the maximum camera, image, embedding, observation and track sizes together', () => {
  const {props, graph, uints, floats, importedState} = makeViews();
  const cameras = Array.from({length: 8}, (_, camera) => ({
    width: 4096,
    height: 4096,
    objectBoxes: uints(`bound-boxes-${camera}`, 8 * 16),
    detections: uints(`bound-detections-${camera}`, 8 * 10),
    embeddings: floats(`bound-descriptors-${camera}`, 8 * 1536)
  }));
  const trackCapacity = 64;
  const embeddingDimension = 1536;
  const stateWords = getGPUMultiCameraAssociationTrackStateWordCount(
    trackCapacity,
    embeddingDimension
  );
  expect(stateWords).toBe(4 + 64 * (10 + 1536));
  const contributor = new GPUMultiCameraAssociation({
    ...props,
    cameras,
    trackCapacity,
    embeddingDimension,
    calibration: floats('bound-calibration', 8 * 16),
    cameraValidity: uints('bound-camera-validity', 8),
    trackState: importedState('bound-track-state', stateWords),
    output: {
      ...props.output,
      objectIds: uints('bound-ids', 64),
      validity: uints('bound-valid', 64),
      tracks: uints('bound-tracks', 64 * 8),
      membership: uints('bound-members', 64 * 8),
      visibility: uints('bound-visibility', 64 * 8)
    }
  });
  expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
});

it('encodes all nine parameter words over the seeded range without swapping formats or fields', () => {
  let seed = 0xf54d26cc;
  const next = (limit: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % limit;
  };
  for (let index = 0; index < 24; index++) {
    const values = [
      (1 + next(99)) / 16,
      1 + next(99),
      (next(33) - 16) / 16,
      next(27) / 4,
      next(17) / 16,
      next(33) / 8
    ];
    const [
      maximumDistance,
      maximumReprojectionError,
      minimumCosineSimilarity,
      appearanceWeight,
      minimumScore,
      occlusionTolerance
    ] = values;
    const maximumMissedFrames = next(65536);
    const frameGap = 0x80000000 + next(65536);
    const reset = (index % 2) as 0 | 1;
    const result = getGPUMultiCameraAssociationParameterValues({
      maximumDistance,
      maximumReprojectionError,
      minimumCosineSimilarity,
      appearanceWeight,
      minimumScore,
      occlusionTolerance,
      maximumMissedFrames,
      reset,
      frameGap
    });
    expect(new Float32Array(result.buffer, result.byteOffset, 6)).toEqual(
      Float32Array.from(values)
    );
    expect(result.slice(6)).toEqual(Uint32Array.of(maximumMissedFrames, reset, frameGap));
  }
});

it('audits the emitted pixel-cell helper around the internal boundary', () => {
  const {graph, props} = makeViews();
  const nodes = new GPUMultiCameraAssociation(props).getCommandNodes(graph);
  const [kernel] = getParsedKernelSources(nodes).getConfigurations(
    'multi-camera-association-publish-visibility-1'
  );
  const helper = kernel.source.match(/fn nearestImageCell\([^{}]+\{[^{}]+\}/)?.[0];
  expect(helper).toBeDefined();
  const pixels = Float32Array.of(-0.5, 0.5 - 2 ** -25, 0.5, 31.5 - 2 ** -19);
  const cells = new Uint32Array(pixels.length).fill(0xdeadbeef);
  dispatchTrackKernel(
    {
      ...kernel,
      constants: {},
      source: `
    @group(0) @binding(0) var<storage, read> pixels: array<f32>;
    @group(0) @binding(1) var<storage, read_write> cells: array<u32>;
    ${helper}
    @compute @workgroup_size(4) fn ${kernel.entryPoint}(@builtin(global_invocation_id) index: vec3u) {
      cells[index.x] = nearestImageCell(pixels[index.x]);
    }
  `
    },
    {pixels, cells}
  );
  expect(cells).toEqual(Uint32Array.of(0, 0, 1, 31));
});

it('keeps legacy resident track views usable at their original stride', () => {
  const {graph, props, importedState} = makeViews();
  const contributor = new GPUMultiCameraAssociation({
    ...props,
    trackState: importedState('legacy-track-layout', 22)
  });
  const shaders = getParsedKernelSources(contributor.getCommandNodes(graph));
  expect(shaders.get('multi-camera-association-temporal-cost')).toContain(
    'const STATE_WORDS = 9u;'
  );
  expect(shaders.get('multi-camera-association-temporal-cost')).toContain(
    'const HAS_STATE_RESIDUAL = false;'
  );
});

it('assigns one-slot observations to separate cameras in the CPU reference', () => {
  const axes = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ] as const;
  const result = createAssociationReference(2)({
    cameras: [0, 1].map(origin => ({axes, origin: [origin, 0, 0], available: true})),
    rows: [
      {classId: 5, point: [0, 0, 4]},
      {classId: 5, point: [0, 0, 4]}
    ]
  });
  expect(result.ids).toEqual([0, 0]);
  expect(result.membership.slice(0, 2)).toEqual([0, 1]);
  expect(result.status).toMatchObject({count: 1, complete: 1});
});

it('rejects reserved availability when certifying a vacant reference scene', () => {
  const axes = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ] as const;
  for (const [available, complete] of [
    [false, 1],
    [true, 1],
    [2, 0]
  ] as const) {
    const result = createAssociationReference(1)({
      cameras: [{axes, origin: [0, 0, 0], available}],
      rows: [null, null]
    });
    expect(result.status).toMatchObject({count: 0, complete});
  }
});

it('publishes v1 missing geometry while retaining the failed box transform identity and flags', () => {
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const transformedBoxes = new Uint32Array(layout.strideWords);
  const diagnosticFloats = new Float32Array(transformedBoxes.buffer);
  diagnosticFloats.set([NaN, NaN, NaN, 2, 1, 0.5, NaN]);
  diagnosticFloats[layout.confidence] = 1;
  transformedBoxes[layout.objectId] = 0;
  transformedBoxes[layout.status] = GPU_OBJECT_BOX_STATUS.partial;
  transformedBoxes[layout.flags] = GPU_OBJECT_BOX_TRANSFORM_FLAGS.invalidPose;
  const trackBoxes = new Uint32Array(layout.strideWords);
  dispatchTrackKernel(
    {
      id: 'publish-box-diagnostic',
      operation: 'Multi-camera association',
      constants: {},
      configurationKey: '',
      entryPoint: 'main',
      source: `
      const MISSING = 0xffffffffu;
      const MISSING_FLOAT = 0x7fc00000u;
      const DETECTION_COUNT = 1u;
      const mergedBoxesOffset = 0u;
      const mergedCountOffset = 0u;
      const transformedBoxesOffset = 0u;
      const trackBoxesOffset = 0u;
      @group(0) @binding(0) var<storage, read> state: array<u32>;
      @group(0) @binding(1) var<storage, read> mergedBoxes: array<u32>;
      @group(0) @binding(2) var<storage, read> mergedCount: array<u32>;
      @group(0) @binding(3) var<storage, read> transformedBoxes: array<u32>;
      @group(0) @binding(4) var<storage, read_write> trackBoxes: array<u32>;
      fn stateStart(index: u32) -> u32 { return index; }
      fn isFiniteValue(value: f32) -> bool {
        return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
      }
      @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) invocation: vec3u) {
        let index = invocation.x;
        ${PUBLISH_BOXES_BODY}
      }
    `
    },
    {
      state: Uint32Array.of(1),
      mergedBoxes: new Uint32Array(layout.strideWords),
      mergedCount: Uint32Array.of(0),
      transformedBoxes,
      trackBoxes
    }
  );
  const result = new Float32Array(trackBoxes.buffer);
  expect(trackBoxes[layout.objectId]).toBe(0);
  expect(trackBoxes[layout.flags]).toBe(GPU_OBJECT_BOX_TRANSFORM_FLAGS.invalidPose);
  expect(trackBoxes[layout.status]).toBe(GPU_OBJECT_BOX_STATUS.degenerate);
  expect(result[layout.confidence]).toBe(0);
  expect(Array.from(result.slice(layout.center, layout.yaw + 1))).toEqual(Array(7).fill(NaN));
});
