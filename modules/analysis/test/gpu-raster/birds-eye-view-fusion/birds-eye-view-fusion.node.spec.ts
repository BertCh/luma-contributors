// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type VertexFormat} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUBirdsEyeViewFusion,
  getGPUBirdsEyeViewFusionCameraParameterValues,
  getGPUBirdsEyeViewFusionParameterValues,
  getGPUBirdsEyeViewFusionRasterGrid,
  getGPUBirdsEyeViewFusionRigPoseParameterValues,
  type GPUBirdsEyeViewFusionProps
} from '../../../src/raster-analysis/birds-eye-view-fusion/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeBirdsEyeViewOnCPU,
  createCornerRay,
  createFloorPlan,
  createGramBoundaryPose,
  createSeededGroundRays,
  createGridFaceRay
} from './birds-eye-view-fusion-oracle';

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends VertexFormat>(id: string, format: Format, length: number) =>
    createTransientView(graph, id, format, length);
  const camera = {
    imageGrid: {width: 2, height: 2},
    cameraParameters: view('camera', 'float32', 16),
    depth: {
      id: 'depth',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view('depth', 'float32', 4)},
      validity: view('depth-validity', 'uint32', 4)
    },
    classProbabilities: view('probabilities', 'float32', 8),
    inputComplete: view('camera-input-complete', 'uint32', 1)
  };
  const cameras = [camera];
  const props: GPUBirdsEyeViewFusionProps = {
    grid: {width: 5, height: 4},
    cameras,
    classCount: 2,
    rigPose: view('rig', 'float32', 12),
    parameters: view('parameters', 'uint32', 7),
    output: {
      logOdds: view('log-odds', 'sint32', 20),
      validity: view('validity', 'uint32', 20),
      maximumHeight: view('maximum-height', 'float32', 20),
      coverageMask: view('coverage-mask', 'uint32', 20),
      coverageCount: view('coverage-count', 'uint32', 20),
      lastSeenFrame: graph.createDataView(
        graph.importBuffer({id: 'last-seen-frame', byteLength: 80, usage: Buffer.STORAGE}),
        {format: 'uint32', length: 20}
      ),
      classProbabilities: view('class-output', 'float32', 40),
      friction: view('friction', 'float32', 20),
      status: {
        invalidCount: view('invalid-count', 'uint32', 1),
        invalidParameters: view('invalid-parameters', 'uint32', 1),
        inputIncomplete: view('incomplete', 'uint32', 1),
        approximation: view('approximation', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    }
  };
  return {graph, props, cameras, camera, view};
}

describe('bird’s-eye fusion CPU oracle', () => {
  it('distinguishes height-band evidence, depth validity, semantic support and distinct cameras', () => {
    const result = computeBirdsEyeViewOnCPU(createFloorPlan());
    expect(result.logOdds).toEqual([
      0,
      0,
      0,
      0,
      0,
      -1536,
      -1024,
      -1024,
      3072,
      -512,
      ...Array(10).fill(0)
    ]);
    expect(result.validity).toEqual([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, ...Array(10).fill(0)]);
    expect(result.coverageMask.slice(5, 10)).toEqual([1, 1, 1, 3, 2]);
    expect(result.coverageCount.slice(5, 10)).toEqual([1, 1, 1, 2, 1]);
    expect(result.maximumHeight.slice(5, 10)).toEqual([NaN, NaN, -0.75, 1.25, NaN]);
    expect(result.classProbabilities.slice(10, 20)).toEqual([
      NaN,
      NaN,
      NaN,
      NaN,
      0,
      1,
      0.5,
      0.5,
      NaN,
      NaN
    ]);
    expect(result.friction.slice(5, 10)).toEqual([1, 1, 1, NaN, 1]);
    expect(result.lastSeenFrame.slice(4, 11)).toEqual([0xffffffff, 17, 17, 17, 17, 17, 0xffffffff]);
    expect(result.status).toEqual({
      invalidCount: 0,
      invalidParameters: 0,
      inputIncomplete: 0,
      approximation: 0,
      complete: 1
    });
  });

  it('requires positive clipped overlap, skips exact corners, and retains overhead return coverage', () => {
    const result = computeBirdsEyeViewOnCPU(createCornerRay());
    const expected = Array(16).fill(0);
    expected[0] = expected[5] = -512;
    expect(result.logOdds).toEqual(expected);
    expect(result.coverageMask.flatMap((mask, index) => (mask ? [index] : []))).toEqual([0, 5, 15]);
    expect(result.lastSeenFrame[15]).toBe(0);
    expect(result.validity[15]).toBe(0);
    expect(result.maximumHeight[15]).toBe(3.5);
  });

  it('assigns a ray along a shared face to one row and accepts a return at the lower corner', () => {
    const result = computeBirdsEyeViewOnCPU(createGridFaceRay());
    expect(result.logOdds).toEqual([0, 0, 0, 1024, -512, -512]);
    expect(result.coverageMask).toEqual([0, 0, 0, 1, 1, 1]);
    expect(result.maximumHeight).toEqual([NaN, NaN, NaN, 0.25, NaN, NaN]);
  });

  it('treats unavailable cameras as neutral even when every camera is unavailable', () => {
    const frame = createFloorPlan();
    const previous = computeBirdsEyeViewOnCPU(frame);
    const empty = computeBirdsEyeViewOnCPU(
      {
        ...frame,
        settings: {...frame.settings, frameIndex: 18, reset: false},
        cameras: frame.cameras.map(camera => ({...camera, availability: 0, inputComplete: 0}))
      },
      previous.lastSeenFrame
    );
    expect(empty.coverageMask).toEqual(Array(20).fill(0));
    expect(empty.friction).toEqual(Array(20).fill(NaN));
    expect(empty.lastSeenFrame).toEqual(previous.lastSeenFrame);
    expect(empty.status).toEqual({
      invalidCount: 0,
      invalidParameters: 0,
      inputIncomplete: 0,
      approximation: 0,
      complete: 1
    });
  });

  it('saturates once after fusing conflicting evidence and retains the highest camera bit', () => {
    const frame = createCornerRay();
    const hit = frame.cameras[0];
    const result = computeBirdsEyeViewOnCPU({
      ...frame,
      settings: {...frame.settings, maximumHeight: 4},
      cameras: Array.from({length: 32}, (_, cameraIndex) =>
        cameraIndex < 10 ? {...hit, depth: [1.75]} : hit
      )
    });
    // Ten short rays end at (1.25, 1.25) in grid units; 22 longer rays cross that cell.
    expect(result.logOdds[5]).toBe(-1024);
    expect(result.logOdds[0]).toBe(-4096);
    expect(result.logOdds[15]).toBe(4096);
    expect(result.coverageCount[5]).toBe(32);
    expect(result.coverageMask[5]).toBe(0xffffffff);
    expect(result.friction[5]).toBeNaN();
  });
});

describe('GPUBirdsEyeViewFusion construction', () => {
  it('rejects unsupported spatial context, grid and capacity shapes', () => {
    const {props, camera, view} = createFixture();
    const make = (patch: Partial<GPUBirdsEyeViewFusionProps>) =>
      new GPUBirdsEyeViewFusion({...props, ...patch});
    expect(() =>
      make({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}})
    ).toThrow('birds-eye-view-fusion does not support longitude-latitude coordinates');
    expect(() =>
      make({
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {id: 'feet', kind: 'crs', unit: {name: 'feet', metersPerUnit: 0.3048}}
        }
      })
    ).toThrow('birds-eye-view-fusion spatialContext.frame units must be metres');
    const metreFrame = {
      id: 'rig-frame',
      kind: 'crs',
      unit: {name: 'metres', metersPerUnit: 1}
    } as const;
    expect(() =>
      make({
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {...metreFrame, axisOrder: 'ned'}
        }
      })
    ).toThrow(
      'birds-eye-view-fusion spatialContext.frame.axisOrder must declare two horizontal axes and, if present, an up axis third'
    );
    expect(() =>
      make({
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {...metreFrame, axisOrder: 'enu'}
        }
      })
    ).not.toThrow();
    expect(() => make({grid: undefined as never})).toThrow(
      'birds-eye-view-fusion grid must be given'
    );
    expect(() => make({grid: {width: 0, height: 4}})).toThrow(
      'birds-eye-view-fusion grid.width must be an integer in [1, 1024]'
    );
    expect(() => make({grid: {width: 2, height: 1025}})).toThrow(
      'birds-eye-view-fusion grid.height must be an integer in [1, 1024]'
    );
    expect(() => make({grid: {width: 1024, height: 257}})).toThrow(
      'birds-eye-view-fusion grid.width * grid.height must be at most 262144'
    );
    expect(() => make({cameras: {} as never})).toThrow(
      'birds-eye-view-fusion cameras must be an array'
    );
    expect(() => make({cameras: []})).toThrow(
      'birds-eye-view-fusion cameras.length must be an integer in [1, 32]'
    );
    expect(() => make({cameras: Array(33).fill(camera)})).toThrow(
      'birds-eye-view-fusion cameras.length must be an integer in [1, 32]'
    );
    expect(() => make({classCount: 33})).toThrow(
      'birds-eye-view-fusion classCount must be an integer in [0, 32]'
    );
    expect(() => make({cameras: [{...camera, classProbabilities: undefined}]})).toThrow(
      'birds-eye-view-fusion classCount must be positive exactly when a camera supplies classProbabilities'
    );
    const depthOnly = {...camera, classProbabilities: undefined};
    const largeCamera = (width: number, height: number) => ({
      ...depthOnly,
      imageGrid: {width, height},
      depth: {
        ...depthOnly.depth,
        validity: undefined,
        storage: {
          ...depthOnly.depth.storage,
          values: view(`large-${width}-${height}`, 'float32', width * height)
        }
      }
    });
    const million = largeCamera(1024, 1024);
    expect(() => make({cameras: [million, million], classCount: 0})).toThrow(
      'birds-eye-view-fusion cameras total pixel count must be at most 2097151'
    );
    expect(() =>
      make({grid: {width: 1024, height: 256}, cameras: [largeCamera(1024, 256)], classCount: 0})
    ).toThrow(
      'birds-eye-view-fusion cameras total pixels * (grid.width + grid.height - 1) must be at most 268435456'
    );
    expect(() =>
      make({
        grid: {width: 84, height: 84},
        cameras: Array(6).fill(largeCamera(518, 518)),
        classCount: 0
      })
    ).toThrow(
      'birds-eye-view-fusion cameras total pixels * (grid.width + grid.height - 1) must be at most 268435456'
    );
  });

  it('names bad camera fields, depth metadata, optional views and lengths', () => {
    const {props, camera, view} = createFixture();
    const make = (
      patch: Partial<
        Extract<
          GPUBirdsEyeViewFusionProps['cameras'][number],
          {cameraParameters: typeof camera.cameraParameters}
        >
      >
    ) => new GPUBirdsEyeViewFusion({...props, cameras: [{...camera, ...patch}]});
    expect(() => new GPUBirdsEyeViewFusion({...props, cameras: [undefined as never]})).toThrow(
      'birds-eye-view-fusion cameras[0] must be given'
    );
    expect(() => make({imageGrid: undefined as never})).toThrow(
      'birds-eye-view-fusion cameras[0].imageGrid must be given'
    );
    expect(() => make({imageGrid: {width: 8193, height: 1}})).toThrow(
      'birds-eye-view-fusion cameras[0].imageGrid.width must be an integer in [1, 8192]'
    );
    expect(() => make({imageGrid: {width: 1, height: 0}})).toThrow(
      'birds-eye-view-fusion cameras[0].imageGrid.height must be an integer in [1, 8192]'
    );
    expect(() => make({imageGrid: {width: 2048, height: 1024}})).toThrow(
      'birds-eye-view-fusion cameras[0].imageGrid pixel count must be at most 2097151'
    );
    expect(() => make({cameraParameters: view('short-camera', 'float32', 15)})).toThrow(
      'birds-eye-view-fusion cameras[0].cameraParameters must have 16 rows'
    );
    expect(() => make({depth: undefined as never})).toThrow(
      'birds-eye-view-fusion cameras[0].depth must be given'
    );
    expect(() => make({depth: {...camera.depth, format: 'uint32' as never}})).toThrow(
      'birds-eye-view-fusion cameras[0].depth.format must be float32'
    );
    expect(() => make({depth: {...camera.depth, storage: {kind: 'texture'} as never}})).toThrow(
      'birds-eye-view-fusion cameras[0].depth.storage.kind must be buffer'
    );
    expect(() => make({depth: {...camera.depth, scale: 0.001}})).toThrow(
      'birds-eye-view-fusion cameras[0].depth.scale must be omitted or 1'
    );
    expect(() => make({depth: {...camera.depth, offset: 1}})).toThrow(
      'birds-eye-view-fusion cameras[0].depth.offset must be omitted or 0'
    );
    expect(() => make({depth: {...camera.depth, noDataValue: 0}})).toThrow(
      'birds-eye-view-fusion cameras[0].depth.noDataValue must be encoded in depth.validity'
    );
    expect(() =>
      make({
        depth: {
          ...camera.depth,
          storage: {...camera.depth.storage, values: camera.depth.validity as never}
        }
      })
    ).toThrow(/birds-eye-view-fusion cameras\[0\]\.depth\.storage\.values must be packed.*float32/);
    expect(() =>
      make({depth: {...camera.depth, validity: view('short-depth-validity', 'uint32', 3)}})
    ).toThrow('birds-eye-view-fusion cameras[0].depth.validity must have 4 rows');
    expect(() => new GPUBirdsEyeViewFusion({...props, classCount: 0})).toThrow(
      'birds-eye-view-fusion cameras[0].classProbabilities requires a positive classCount'
    );
    expect(() => make({classProbabilities: view('short-probabilities', 'float32', 7)})).toThrow(
      'birds-eye-view-fusion cameras[0].classProbabilities must have 8 rows'
    );
    expect(() => make({availability: view('wide-availability', 'uint32', 2)})).toThrow(
      'birds-eye-view-fusion cameras[0].availability must have 1 rows'
    );
    expect(() => make({availability: view('float-availability', 'float32', 1) as never})).toThrow(
      /birds-eye-view-fusion cameras\[0\]\.availability must be packed.*uint32/
    );
    expect(() => make({availability: props.output.status.complete})).toThrow(
      'output.status.complete conflicts with cameras[0].availability'
    );
    expect(() => make({inputComplete: view('wide-input-complete', 'uint32', 2)})).toThrow(
      'birds-eye-view-fusion cameras[0].inputComplete must have 1 rows'
    );
  });

  it('checks caller views, state lifetime and writable aliasing', () => {
    const {props, camera, view} = createFixture();
    const {output} = props;
    const make = (patch: Partial<GPUBirdsEyeViewFusionProps['output']>) =>
      new GPUBirdsEyeViewFusion({...props, output: {...output, ...patch}});
    expect(
      () => new GPUBirdsEyeViewFusion({...props, rigPose: view('short-pose', 'float32', 11)})
    ).toThrow('birds-eye-view-fusion rigPose must have 12 rows');
    expect(
      () => new GPUBirdsEyeViewFusion({...props, parameters: view('short-parameters', 'uint32', 6)})
    ).toThrow('birds-eye-view-fusion parameters must have 7 rows');
    expect(() => new GPUBirdsEyeViewFusion({...props, output: undefined as never})).toThrow(
      'birds-eye-view-fusion output must be given'
    );
    expect(() => make({logOdds: output.validity as never})).toThrow(
      /birds-eye-view-fusion output\.logOdds must be packed.*sint32/
    );
    const shortOutputs = [
      ['logOdds', {logOdds: view('short-odds', 'sint32', 19)}],
      ['validity', {validity: view('short-validity', 'uint32', 19)}],
      ['maximumHeight', {maximumHeight: view('short-height', 'float32', 19)}],
      ['coverageMask', {coverageMask: view('short-coverage-mask', 'uint32', 19)}],
      ['coverageCount', {coverageCount: view('short-coverage-count', 'uint32', 19)}],
      ['lastSeenFrame', {lastSeenFrame: view('short-last-seen-frame', 'uint32', 19)}]
    ] as const;
    for (const [name, patch] of shortOutputs) {
      expect(() => make(patch)).toThrow(`birds-eye-view-fusion output.${name} must have 20 rows`);
    }
    expect(() => make({lastSeenFrame: output.coverageCount})).toThrow(
      'birds-eye-view-fusion output.lastSeenFrame must use an imported nontransient buffer for replay'
    );
    expect(() => make({classProbabilities: undefined})).toThrow(
      'birds-eye-view-fusion output.classProbabilities must be supplied exactly when classCount is positive'
    );
    expect(() => make({classProbabilities: view('short-class-output', 'float32', 39)})).toThrow(
      'birds-eye-view-fusion output.classProbabilities must have 40 rows'
    );
    expect(() => make({friction: view('short-friction', 'float32', 19)})).toThrow(
      'birds-eye-view-fusion output.friction must have 20 rows'
    );
    expect(() => make({coverageMask: output.coverageCount})).toThrow(
      /birds-eye-view-fusion .*aligned binding byte ranges must not overlap/
    );
    expect(() => make({status: undefined as never})).toThrow(
      'birds-eye-view-fusion output.status must be given'
    );
    expect(() => make({status: {...output.status, complete: camera.inputComplete}})).toThrow(
      'birds-eye-view-fusion outputs must not share buffers with inputs: output.status.complete conflicts with cameras[0].inputComplete'
    );
    expect(() =>
      make({status: {...output.status, complete: view('wide-complete', 'uint32', 2)}})
    ).toThrow('birds-eye-view-fusion output.status.complete must have 1 rows');
    const unsupported = {...output.status, overflow: view('overflow', 'uint32', 1)};
    expect(() => make({status: unsupported})).toThrow(
      'birds-eye-view-fusion output.status.overflow has no writer'
    );
  });

  it('validates device bindings before declaring scratch and captures nested options before replay', () => {
    const {graph, props, cameras, camera, view} = createFixture();
    const originalDepth = camera.depth.storage.values;
    const originalComplete = props.output.status.complete;
    const fusion = new GPUBirdsEyeViewFusion(props);
    Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {
      value: 7,
      configurable: true
    });
    expect(() => fusion.getCommandNodes(graph)).toThrow(
      'birds-eye-view-fusion fusion storage binding count must be at most 7'
    );
    Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {value: 8});
    props.grid.width = 1;
    camera.imageGrid.width = 3;
    camera.depth.storage.values = view('late-depth', 'float32', 12);
    cameras.push(camera);
    props.output.status.complete = view('late-complete', 'uint32', 1);
    props.classCount = 10;
    const nodes = fusion.getCommandNodes(graph);
    expect(nodes).toHaveLength(fusion.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const id = 'birds-eye-view-fusion-fuse-camera-0';
    expect(sources.constantsById.get(id)).toMatchObject({
      GRID_WIDTH: 5,
      GRID_HEIGHT: 4,
      IMAGE_WIDTH: 2,
      CLASS_COUNT: 2,
      MAXIMUM_CELL_VISITS: 8,
      EVIDENCE_STRIDE: 6
    });
    expect(sources.get(id)).toContain('atomicMax(&evidence[base + HEIGHT_WORD], heightKey)');
    expect(sources.get(id)).toContain('compareGroundCrossings');
    expect(sources.has('birds-eye-view-fusion-fuse-camera-1')).toBe(false);
    const statusId = 'birds-eye-view-fusion-status';
    const fuseNode = nodes.find(node => node.id === id);
    const statusNode = nodes.find(node => node.id === statusId);
    expect(
      fuseNode?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === originalDepth
      )
    ).toBe(true);
    expect(
      statusNode?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === originalComplete
      )
    ).toBe(true);
    expect(sources.get(statusId)).toContain('select(0u, 1u, isFrameComplete())');
    expect(sources.get('birds-eye-view-fusion-publish-history')).toContain(
      'isFrameComplete() && freeOnly'
    );
    expect(sources.get(id)).toContain('getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(value))');
    expect(sources.get('birds-eye-view-fusion-publish-grid')).toContain(
      'decodeOrderedKey(heightKey)'
    );
  });

  it('keeps the validated camera count when a camera getter appends to the source array', () => {
    const {graph, props, camera} = createFixture();
    const cameras = Array<GPUBirdsEyeViewFusionProps['cameras'][number]>(32).fill(camera);
    cameras[0] = {
      ...camera,
      get imageGrid() {
        cameras.push(camera);
        return camera.imageGrid;
      }
    };
    const fusion = new GPUBirdsEyeViewFusion({...props, cameras});
    expect(cameras).toHaveLength(33);
    const nodes = fusion.getCommandNodes(graph);
    expect(nodes).toHaveLength(5 + 2 * 32 + 1);
    expect(nodes.some(node => node.id === 'birds-eye-view-fusion-fuse-camera-31')).toBe(true);
    expect(nodes.some(node => node.id === 'birds-eye-view-fusion-fuse-camera-32')).toBe(false);

    const sources = getParsedKernelSources(nodes);
    for (const stage of ['prepare', 'fuse']) {
      const prefix = `birds-eye-view-fusion-${stage}-camera-`;
      const first = `${prefix}0`;
      expect(sources.get(first)).toBeDefined();
      for (let cameraIndex = 1; cameraIndex < 32; cameraIndex++) {
        const cameraNode = `${prefix}${cameraIndex}`;
        expect(sources.get(cameraNode)).toBe(sources.get(first));
        expect(sources.constantsById.get(cameraNode)).toEqual(sources.constantsById.get(first));
      }
    }
  });

  it('validates standalone pinhole, pose and frame-stamp views', () => {
    const {props, camera, view} = createFixture();
    const {cameraParameters, ...cameraFields} = camera;
    const cameraToRig = view('shared-camera-pose', 'float32', 12);
    const intrinsics = view('shared-intrinsics', 'float32', 4);
    const rigToWorld = view('shared-world-pose', 'float32', 12);
    const sharedCamera = {...cameraFields, intrinsics, cameraToRig};
    const sharedProps = {...props, rigPose: undefined, rigToWorld, cameras: [sharedCamera]};
    expect(() => new GPUBirdsEyeViewFusion(sharedProps)).not.toThrow();
    expect(
      () =>
        new GPUBirdsEyeViewFusion({
          ...sharedProps,
          cameras: [{...sharedCamera, cameraToRig: cameraParameters}]
        })
    ).toThrow('birds-eye-view-fusion cameras[0].cameraToRig must have 12 rows');
    expect(
      () =>
        new GPUBirdsEyeViewFusion({
          ...sharedProps,
          cameras: [{...sharedCamera, intrinsics: view('short-pinhole', 'float32', 3)}]
        })
    ).toThrow('birds-eye-view-fusion cameras[0].intrinsics must have 4 rows');
    expect(
      () =>
        new GPUBirdsEyeViewFusion({
          ...sharedProps,
          frameStamp: view('short-stamp', 'uint32', 3)
        })
    ).toThrow('birds-eye-view-fusion frameStamp must have 4 rows');
    expect(
      () =>
        new GPUBirdsEyeViewFusion({
          ...sharedProps,
          frameStamp: view('unpaired-stamp', 'uint32', 4)
        })
    ).toThrow(
      'birds-eye-view-fusion frameStamp and output.lastSeenFrameStamp must be supplied together'
    );
  });
});

describe('bird’s-eye fusion parameter layouts', () => {
  it('uses the exact Gram tolerance for both packed transform types', () => {
    const {calibration} = createCornerRay().cameras[0];
    const inside = createGramBoundaryPose(Math.fround(0.03162277));
    const outside = createGramBoundaryPose(Math.fround(0.03162278));
    expect(Math.fround(1 + inside[1] ** 2) - 1).toBeGreaterThan(0.001);
    expect(Array.from(getGPUBirdsEyeViewFusionRigPoseParameterValues(inside))).toEqual(inside);
    expect(
      Array.from(
        getGPUBirdsEyeViewFusionCameraParameterValues({...calibration, cameraToRig: inside}).slice(
          4
        )
      )
    ).toEqual(inside);
    expect(() => getGPUBirdsEyeViewFusionRigPoseParameterValues(outside)).toThrow(
      'birds-eye-view-fusion rigToWorld rotation must have positive determinant'
    );
    expect(() =>
      getGPUBirdsEyeViewFusionCameraParameterValues({...calibration, cameraToRig: outside})
    ).toThrow('birds-eye-view-fusion cameraToRig rotation must have positive determinant');
  });

  it('packs matching raster metadata, float words and exact 32-bit frame ordinals', () => {
    const frame = createCornerRay();
    const settings = {...frame.settings, frameIndex: 0xfffffffe};
    const words = getGPUBirdsEyeViewFusionParameterValues(settings);
    expect(Array.from(new Float32Array(words.buffer, 0, 5))).toEqual([-2, 3, 0.5, 0.5, 2]);
    expect(Array.from(words.slice(5))).toEqual([0xfffffffe, 1]);
    expect(
      getGPUBirdsEyeViewFusionRasterGrid({width: 4, height: 4}, {origin: [-2, 3], cellSize: 0.5})
    ).toEqual(settings.grid);
    const first = frame.cameras[0].calibration;
    expect(Array.from(getGPUBirdsEyeViewFusionCameraParameterValues(first))).toEqual([
      2,
      2,
      -1,
      -1,
      ...first.cameraToRig
    ]);
    expect(Array.from(getGPUBirdsEyeViewFusionRigPoseParameterValues(frame.rigPose))).toEqual(
      frame.rigPose
    );
  });

  it('rejects bad frame words and malformed calibration before upload', () => {
    const frame = createCornerRay();
    const settings = frame.settings;
    const calibration = frame.cameras[0].calibration;
    const {grid} = settings;
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({
        ...settings,
        grid: {...grid, affine: [0, 0, -2, 0, 0, 3]}
      })
    ).toThrow('birds-eye-view-fusion grid.affine[0] must be a finite number');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({
        ...settings,
        grid: {...grid, affine: [0.5, 0, Infinity, 0, 0.5, 3]}
      })
    ).toThrow('birds-eye-view-fusion grid.affine[2] must be a finite number');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({...settings, grid: {...grid, affine: [0] as never}})
    ).toThrow('birds-eye-view-fusion grid.affine must have exactly 6 coefficients');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({
        ...settings,
        grid: {...grid, affine: [0.5, 1, -2, 0, 1, 3]}
      })
    ).toThrow('birds-eye-view-fusion grid.affine must describe axis-aligned square cells');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({
        ...settings,
        grid: {...grid, pixelInterpretation: 'point'}
      })
    ).toThrow('birds-eye-view-fusion grid must use area pixels');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({...settings, minimumHeight: NaN})
    ).toThrow('birds-eye-view-fusion minimumHeight must be a finite number');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({...settings, maximumHeight: Infinity})
    ).toThrow('birds-eye-view-fusion maximumHeight must be a finite number');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({...settings, maximumHeight: 0.500000001})
    ).toThrow('birds-eye-view-fusion maximumHeight must be greater than minimumHeight in float32');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({...settings, frameIndex: 0xffffffff})
    ).toThrow('birds-eye-view-fusion frameIndex must be an integer in [0, 4294967294]');
    expect(() =>
      getGPUBirdsEyeViewFusionParameterValues({
        ...settings,
        reset: 1 as never
      })
    ).toThrow('birds-eye-view-fusion reset must be a boolean');
    expect(() =>
      getGPUBirdsEyeViewFusionCameraParameterValues({
        ...calibration,
        focalLengthX: 0
      })
    ).toThrow('birds-eye-view-fusion intrinsics.fx must be a finite number');
    expect(() =>
      getGPUBirdsEyeViewFusionRigPoseParameterValues(frame.rigPose.slice(0, 11))
    ).toThrow('birds-eye-view-fusion rigToWorld must have exactly 12 row-major components');
    expect(() =>
      getGPUBirdsEyeViewFusionRigPoseParameterValues([-1, ...frame.rigPose.slice(1)])
    ).toThrow(
      'birds-eye-view-fusion rigToWorld rotation must have positive determinant and Gram error per component at most 0.001'
    );
  });
});

it('rejects distinct wrappers over one native status allocation at construction', ({
  onTestFinished
}) => {
  const {graph, props} = createFixture();
  const first = graph.device.createBuffer({
    byteLength: 260,
    usage: Buffer.STORAGE
  });
  const second = graph.device.createBuffer({
    byteLength: 260,
    usage: Buffer.STORAGE
  });
  onTestFinished(() => {
    first.destroy();
    second.destroy();
  });
  const status = {
    ...props.output.status,
    complete: importGraphBuffer(graph, 'aliased-complete', first, 'uint32', 1),
    invalidParameters: importGraphBuffer(graph, 'aliased-invalid-parameters', second, 'uint32', 1)
  };
  const construct = (invalidParameters = status.invalidParameters) =>
    new GPUBirdsEyeViewFusion({
      ...props,
      output: {...props.output, status: {...status, invalidParameters}}
    });
  expect(construct).not.toThrow();
  const nativeHandle = {};
  Object.defineProperty(first, 'handle', {value: nativeHandle});
  Object.defineProperty(second, 'handle', {value: nativeHandle});
  expect(construct).toThrow(
    /birds-eye-view-fusion .*output\.status\.(complete|invalidParameters).*output\.status\.(complete|invalidParameters).*overlap/
  );
  const statusAt = (byteOffset: number) =>
    graph.createDataView(status.invalidParameters.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset
    });
  // Distinct words within the same aligned binding still overlap. The next
  // 256-byte binding starts after the complete status's range.
  expect(() => construct(statusAt(4))).toThrow(/aligned binding byte ranges must not overlap/);
  expect(() => construct(statusAt(256))).not.toThrow();
});

it('matches closed-form asymmetric ground rows and camera calibration words on seeded cases', () => {
  for (const {frame, expected} of createSeededGroundRays()) {
    // The signed permutation and dyadic ray coordinates are exact, as are integer votes.
    expect(computeBirdsEyeViewOnCPU(frame)).toEqual(expected);
    const {grid, minimumHeight, maximumHeight, frameIndex} = frame.settings;
    const packed = getGPUBirdsEyeViewFusionParameterValues(frame.settings);
    expect([...new Float32Array(packed.buffer, 0, 5)]).toEqual([
      0,
      0,
      1,
      minimumHeight,
      maximumHeight
    ]);
    expect([...packed.slice(5)]).toEqual([frameIndex, 1]);
    const {calibration} = frame.cameras[0];
    expect([...getGPUBirdsEyeViewFusionCameraParameterValues(calibration)]).toEqual([
      2,
      5,
      0,
      0,
      ...calibration.cameraToRig
    ]);
    expect([...getGPUBirdsEyeViewFusionRigPoseParameterValues(frame.rigPose)]).toEqual(
      frame.rigPose
    );
    expect(getGPUBirdsEyeViewFusionRasterGrid(grid, {origin: [0, 0], cellSize: 1})).toEqual(grid);
  }
});

it('admits exact BEV output and input capacities and diagnoses one past each fixed shape', () => {
  const {graph, props, camera, view} = createFixture();
  const grid = {width: 1024, height: 256};
  const length = grid.width * grid.height;
  const output = {
    ...props.output,
    logOdds: view('maximum-log-odds', 'sint32', length),
    validity: view('maximum-validity', 'uint32', length),
    maximumHeight: view('capacity-height', 'float32', length),
    coverageMask: view('maximum-mask', 'uint32', length),
    coverageCount: view('maximum-count', 'uint32', length),
    lastSeenFrame: graph.createDataView(
      graph.importBuffer({
        id: 'maximum-seen',
        byteLength: length * 4,
        usage: Buffer.STORAGE
      }),
      {format: 'uint32', length}
    ),
    classProbabilities: undefined,
    friction: undefined
  };
  const depthOnly = {...camera, classProbabilities: undefined};
  expect(
    () =>
      new GPUBirdsEyeViewFusion({
        ...props,
        grid,
        classCount: 0,
        output,
        cameras: [depthOnly]
      })
  ).not.toThrow();
  expect(
    () =>
      new GPUBirdsEyeViewFusion({
        ...props,
        grid: {width: 481, height: 545},
        classCount: 0,
        output,
        cameras: [depthOnly]
      })
  ).toThrow('birds-eye-view-fusion grid.width * grid.height must be at most 262144');

  const largeCamera = (width: number, height: number) => ({
    ...depthOnly,
    imageGrid: {width, height},
    depth: {
      ...depthOnly.depth,
      storage: {
        kind: 'buffer' as const,
        values: view(`depth-${width}-${height}`, 'float32', width * height)
      },
      validity: undefined
    }
  });
  const singleCell = {
    ...props,
    grid: {width: 1, height: 1},
    classCount: 0,
    output: {
      logOdds: view('single-log-odds', 'sint32', 1),
      validity: view('single-validity', 'uint32', 1),
      maximumHeight: view('single-height', 'float32', 1),
      coverageMask: view('single-mask', 'uint32', 1),
      coverageCount: view('single-count', 'uint32', 1),
      lastSeenFrame: graph.createDataView(
        graph.importBuffer({
          id: 'single-seen',
          byteLength: 4,
          usage: Buffer.STORAGE
        }),
        {format: 'uint32' as const, length: 1}
      ),
      status: output.status
    }
  };
  const cameras = [largeCamera(1024, 1024), largeCamera(1024, 1023)];
  expect(
    () =>
      new GPUBirdsEyeViewFusion({
        ...singleCell,
        cameras: [...cameras, largeCamera(1023, 1)]
      })
  ).not.toThrow();
  expect(
    () =>
      new GPUBirdsEyeViewFusion({
        ...singleCell,
        cameras: [...cameras, largeCamera(1024, 1)]
      })
  ).toThrow('birds-eye-view-fusion cameras total pixel count must be at most 2097151');
});

it('validates mutually exclusive camera and history layouts and each writable status length', () => {
  const {props, camera, view} = createFixture();
  const refused = (patch: Partial<GPUBirdsEyeViewFusionProps>, message: string) =>
    expect(() => new GPUBirdsEyeViewFusion({...props, ...patch})).toThrow(
      `birds-eye-view-fusion ${message}`
    );
  const intrinsics = view('extra-intrinsics', 'float32', 4);
  const cameraToRig = view('extra-camera-to-rig', 'float32', 12);
  refused({rigToWorld: props.rigPose}, 'supply exactly one of rigToWorld and rigPose');
  refused(
    {cameras: [{...camera, intrinsics} as never]},
    'cameras[0].cameraParameters must be supplied without intrinsics and cameraToRig'
  );
  refused(
    {cameras: [{...camera, cameraParameters: undefined, cameraToRig} as never]},
    'cameras[0].intrinsics must be given'
  );
  refused(
    {cameras: [{...camera, cameraParameters: undefined, intrinsics} as never]},
    'cameras[0].cameraToRig must be given'
  );
  const stamps = view('all-stamps', 'uint32', 80);
  const output = props.output;
  refused(
    {output: {...output, lastSeenFrameStamp: stamps} as never},
    'supply exactly one of output.lastSeenFrame and output.lastSeenFrameStamp'
  );
  refused(
    {output: {...output, lastSeenFrame: undefined, lastSeenFrameStamp: stamps} as never},
    'output.lastSeenFrameStamp and output.lastSeenValidity must be supplied together'
  );
  for (const field of Object.keys(output.status)) {
    const status = {...output.status, [field]: view(`wide-status-${field}`, 'uint32', 2)};
    refused({output: {...output, status}}, `output.status.${field} must have 1 rows`);
  }
});
