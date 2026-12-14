// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {afterEach, describe, expect, it} from 'vitest';
import {
  getGPUSemanticVoxelFusionParameterValues,
  GPUSemanticVoxelFusion,
  type GPUSemanticVoxelFusionProps
} from '../../../src/raster-analysis/voxelization/semantic-voxel-fusion/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CLIP_GRID,
  COLLISION_GRID,
  createCancellationFrame,
  createCentralFrame,
  createCollisionFrame,
  createEncodedFaceFrame,
  createNadirEndpointFrames,
  createPlaneFrames,
  ENCODED_FACE_GRID,
  NADIR_GRID,
  PLANE_GRID
} from './semantic-voxel-fusion-fixtures';
import {createSemanticVoxelOracle} from './semantic-voxel-fusion-oracle';

const IDENTIFIER = 'semantic-voxel-fusion';
const devices: ReturnType<typeof createNullWebGPUDevice>[] = [];

afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function createFixture() {
  const device = createNullWebGPUDevice();
  devices.push(device);
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const stateView = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) =>
    graph.createDataView(graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}), {
      format,
      length
    });
  const dimensions: [number, number, number] = [2, 1, 1];
  const props: GPUSemanticVoxelFusionProps = {
    imageGrid: {width: 2, height: 1},
    featureCount: 2,
    grid: {dimensions, parameters: view('grid', 'float32', 4)},
    cameraKind: 'perspective',
    splatCameraParameters: view('camera', 'float32', 24),
    depth: {
      id: 'depth',
      format: 'float32',
      storage: {kind: 'buffer', values: view('depth', 'float32', 2)},
      validity: view('depth-validity', 'uint32', 2)
    },
    values: view('values', 'float32', 4),
    mask: view('mask', 'uint32', 2),
    pixelWeights: view('weights', 'float32', 2),
    inputComplete: view('input-complete', 'uint32', 1),
    occupancy: view('occupancy', 'uint32', 1),
    occupancyComplete: view('occupancy-complete', 'uint32', 1),
    parameters: view('settings', 'float32', 1),
    output: {
      mean: stateView('mean', 'float32', 4),
      weightSum: stateView('weight-sum', 'float32', 2),
      validity: stateView('validity', 'uint32', 2),
      status: {
        invalidCount: view('invalid-count', 'uint32', 1),
        inputIncomplete: view('input-incomplete', 'uint32', 1),
        approximation: view('approximation', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    }
  };
  return {graph, props, view, dimensions};
}

describe('semantic voxel fusion CPU reference', () => {
  it('keeps the rear surface when the same ray later hits a nearer labelled plane', () => {
    const oracle = createSemanticVoxelOracle(PLANE_GRID);
    for (const frame of createPlaneFrames()) {
      expect(oracle.submit(frame)).toEqual({invalidCount: 0, inputIncomplete: 0, complete: 1});
    }
    const {mean, weightSum, validity} = oracle.read();
    expect(Array.from(weightSum)).toEqual([
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 3, 1, 1, 3, 5, 0, 0, 0, 0, 0
    ]);
    expect(Array.from(mean.subarray(24, 38))).toEqual([
      1, 0, 0.1875, 0.8125, 0, 1, 1, 0, 0.75, 0.25, 0, 1, 0, 1
    ]);
    expect(validity[6]).toBe(0);
    expect(mean[12]).toBeNaN();
    expect(validity[18]).toBe(1);
  });

  it('groups multiple pixels under a rotated pose and excludes the whole malformed vector', () => {
    const oracle = createSemanticVoxelOracle(COLLISION_GRID);
    const frame = createCollisionFrame();
    expect(oracle.submit(frame)).toEqual({invalidCount: 1, inputIncomplete: 0, complete: 0});
    const {mean, weightSum, validity} = oracle.read();
    expect(Array.from(weightSum)).toEqual([4, Math.fround(0.3)]);
    expect(Array.from(validity)).toEqual([1, 1]);
    expect(Array.from(mean)).toEqual([-1, 2, -0.5, -0, 2 ** -149, Math.fround(-3.123)]);
    const held = oracle.submit({...frame, occupancyComplete: 0});
    expect(held).toEqual({invalidCount: 0, inputIncomplete: 1, complete: 0});
    expect(Array.from(oracle.read().mean)).toEqual(Array.from(mean));
  });

  it('keeps the exact numerator in a signed weighted cancellation', () => {
    const oracle = createSemanticVoxelOracle(CLIP_GRID);
    expect(oracle.submit(createCancellationFrame()).complete).toBe(1);
    expect(oracle.read().mean[1]).toBe(Math.fround(1 / 8195));
    expect(oracle.read().weightSum[1]).toBe(8195);
  });

  it('excludes a zero-weight pixel before assessing invalid depth', () => {
    const oracle = createSemanticVoxelOracle(CLIP_GRID);
    expect(oracle.submit(createCentralFrame(NaN, NaN, 0))).toEqual({
      invalidCount: 0,
      inputIncomplete: 0,
      complete: 1
    });
    expect(Array.from(oracle.read().validity)).toEqual([0, 0, 0, 0]);
  });

  it('assigns an exactly encoded camera-z hit to the upper voxel face', () => {
    const oracle = createSemanticVoxelOracle(ENCODED_FACE_GRID);
    expect(oracle.submit(createEncodedFaceFrame()).complete).toBe(1);
    expect(Array.from(oracle.read().validity)).toEqual([0, 1]);
    expect(oracle.read().mean[0]).toBeNaN();
    expect(oracle.read().mean[1]).toBe(6);
  });

  it('includes ordinary clip endpoints and enforces the nadir cutoff on a voxel face', () => {
    const clip = createSemanticVoxelOracle(CLIP_GRID);
    for (const depth of [0.5, 1, 2, 3]) {
      expect(clip.submit(createCentralFrame(depth, depth)).complete).toBe(1);
    }
    expect(Array.from(clip.read().validity)).toEqual([0, 1, 1, 0]);
    const nadir = createSemanticVoxelOracle(NADIR_GRID);
    const [roundedBelow, exactFace] = createNadirEndpointFrames();
    expect(roundedBelow.depth[0]).toBe(3);
    expect(nadir.submit(roundedBelow).complete).toBe(1);
    expect(Array.from(nadir.read().validity)).toEqual([0, 0, 0]);
    expect(nadir.submit(exactFace).complete).toBe(1);
    expect(Array.from(nadir.read().validity)).toEqual([0, 1, 0]);
  });
});

describe('GPUSemanticVoxelFusion construction', () => {
  it('refuses unsupported coordinate spaces, grid dimensions, view count and feature size', () => {
    const {props} = createFixture();
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
        })
    ).toThrow(/^semantic-voxel-fusion does not support longitude-latitude/);
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'none'}
        })
    ).toThrow(/^semantic-voxel-fusion does not support the none metric/);
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          grid: {...props.grid, dimensions: [1, 0, 1]}
        })
    ).toThrow(/^semantic-voxel-fusion grid\.dimensions\[1\].*8192/);
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          grid: {...props.grid, dimensions: [512, 512, 512]}
        })
    ).toThrow(/^semantic-voxel-fusion grid\.dimensions accumulation byte length.*33554432/);
    expect(
      () => new GPUSemanticVoxelFusion({...props, imageGrid: {...props.imageGrid, width: 0}})
    ).toThrow(/^semantic-voxel-fusion imageGrid\.width.*8192/);
    expect(
      () => new GPUSemanticVoxelFusion({...props, imageGrid: {...props.imageGrid, height: 8193}})
    ).toThrow(/^semantic-voxel-fusion imageGrid\.height.*8192/);
    expect(
      () => new GPUSemanticVoxelFusion({...props, imageGrid: {width: 8192, height: 8192}})
    ).toThrow(/^semantic-voxel-fusion imageGrid\.width \* imageGrid\.height.*4194304/);
    expect(() => new GPUSemanticVoxelFusion({...props, featureCount: 1025})).toThrow(
      /^semantic-voxel-fusion featureCount.*1024/
    );
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          imageGrid: {width: 4096, height: 64},
          featureCount: 1024
        })
    ).toThrow(/^semantic-voxel-fusion values byte length.*33554432/);
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          cameraKind: 'slice' as unknown as GPUSemanticVoxelFusionProps['cameraKind']
        })
    ).toThrow(/^semantic-voxel-fusion cameraKind must be 'perspective' or 'orthographic'/);
  });

  it('validates packed formats, exact lengths and external geometry evidence', () => {
    const {props, view} = createFixture();
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          splatCameraParameters: view('short-camera', 'float32', 23)
        })
    ).toThrow(/^semantic-voxel-fusion splatCameraParameters must have 24 rows/);
    const wrongFormat = view(
      'wrong-depth-format',
      'uint32',
      2
    ) as unknown as GraphDataView<'float32'>;
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          depth: {...props.depth, storage: {kind: 'buffer', values: wrongFormat}}
        })
    ).toThrow(
      /^semantic-voxel-fusion depth\.storage\.values must be packed, uint32-aligned float32 GPU data/
    );
    expect(() => new GPUSemanticVoxelFusion({...props, depth: {...props.depth, scale: 2}})).toThrow(
      /^semantic-voxel-fusion depth\.scale must be omitted or 1/
    );
    expect(
      () => new GPUSemanticVoxelFusion({...props, depth: {...props.depth, offset: 1}})
    ).toThrow(/^semantic-voxel-fusion depth\.offset must be omitted or 0/);
    expect(
      () => new GPUSemanticVoxelFusion({...props, depth: {...props.depth, noDataValue: -1}})
    ).toThrow(/^semantic-voxel-fusion depth\.noDataValue must be encoded in depth\.validity/);
    expect(() => new GPUSemanticVoxelFusion({...props, occupancy: undefined})).toThrow(
      /^semantic-voxel-fusion occupancyComplete requires occupancy/
    );
    expect(
      () => new GPUSemanticVoxelFusion({...props, occupancy: view('long-occupancy', 'uint32', 2)})
    ).toThrow(/^semantic-voxel-fusion occupancy must have 1 rows/);
    expect(
      () => new GPUSemanticVoxelFusion({...props, values: view('short-values', 'float32', 3)})
    ).toThrow(/^semantic-voxel-fusion values must have 4 rows/);
    expect(
      () => new GPUSemanticVoxelFusion({...props, mask: view('short-mask', 'uint32', 1)})
    ).toThrow(/^semantic-voxel-fusion mask must have 2 rows/);
    expect(
      () => new GPUSemanticVoxelFusion({...props, parameters: view('long-reset', 'float32', 2)})
    ).toThrow(/^semantic-voxel-fusion parameters must have 1 rows/);
    const output = {
      ...props.output,
      status: {...props.output.status, count: view('count', 'uint32', 1)}
    };
    expect(() => new GPUSemanticVoxelFusion({...props, output})).toThrow(
      /^semantic-voxel-fusion output\.status\.count/
    );
    expect(() => new GPUSemanticVoxelFusion({...props, values: props.output.mean})).toThrow(
      /^semantic-voxel-fusion outputs must not share buffers with inputs: output\.mean conflicts with values/
    );
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, complete: props.output.status.invalidCount}
          }
        })
    ).toThrow(/^semantic-voxel-fusion .*output\.status/);
  });

  it('refuses graph-transient mean, weight and validity state individually', () => {
    const {props, view} = createFixture();
    const transient = {
      mean: view('transient-mean', 'float32', 4),
      weightSum: view('transient-weight-sum', 'float32', 2),
      validity: view('transient-validity', 'uint32', 2)
    };
    for (const name of ['mean', 'weightSum', 'validity'] as const) {
      expect(
        () =>
          new GPUSemanticVoxelFusion({
            ...props,
            output: {...props.output, [name]: transient[name]}
          })
      ).toThrow(`${IDENTIFIER} output.${name} must use an imported nontransient buffer for replay`);
    }
  });

  it('names required records and view destinations at untyped call sites', () => {
    const {props} = createFixture();
    for (const [name, invalid] of [
      ['grid', {...props, grid: undefined}],
      ['grid.dimensions', {...props, grid: {...props.grid, dimensions: [1, 1]}}],
      ['imageGrid', {...props, imageGrid: undefined}],
      ['depth', {...props, depth: undefined}],
      ['depth.format', {...props, depth: {...props.depth, format: 'uint32'}}],
      ['depth.storage.kind', {...props, depth: {...props.depth, storage: {kind: 'texture'}}}],
      ['output', {...props, output: undefined}],
      ['output.status', {...props, output: {...props.output, status: undefined}}],
      ['output.mean', {...props, output: {...props.output, mean: undefined}}]
    ] as const) {
      expect(
        () => new GPUSemanticVoxelFusion(invalid as unknown as GPUSemanticVoxelFusionProps)
      ).toThrow(`${IDENTIFIER} ${name} must`);
    }
  });

  it('packs the reset word and parses the captured maximal binding route within the node budget', () => {
    expect(Array.from(getGPUSemanticVoxelFusionParameterValues())).toEqual([0]);
    expect(Array.from(getGPUSemanticVoxelFusionParameterValues({reset: true}))).toEqual([1]);
    expect(() =>
      getGPUSemanticVoxelFusionParameterValues({reset: 2 as unknown as boolean})
    ).toThrow(/^semantic-voxel-fusion reset must be a boolean/);

    const {graph, props, dimensions} = createFixture();
    const contributor = new GPUSemanticVoxelFusion(props);
    const originalComplete = props.output.status.complete;
    dimensions[0] = 7;
    props.imageGrid.width = 7;
    props.featureCount = 50;
    props.output.status.complete = props.output.status.approximation;
    const nodes = contributor.getCommandNodes(graph);
    const kernels = getParsedKernelSources(nodes);
    const accumulationID = `${IDENTIFIER}-accumulate`;
    const integrationID = `${IDENTIFIER}-integrate`;
    const accumulation = kernels.get(accumulationID) ?? '';
    const integration = kernels.get(integrationID) ?? '';
    expect(contributor.cellCount).toBe(2);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(kernels.constantsById.get(accumulationID)).toMatchObject({
      WIDTH: 2,
      FEATURE_COUNT: 2,
      FIRST_SUM_CELL: 4
    });
    const unprojection = kernels.get(`${IDENTIFIER}-internal-depth-unproject`);
    expect(unprojection).toContain('unprojectDepth');
    expect(unprojection).toMatch(/let column = \(?index % 2u\)?;/);
    expect(unprojection).toMatch(/let row = \(?index \/ 2u\)?;/);
    expect(getStorageBindingCount(accumulation)).toBe(8);
    expect(accumulation).toContain('getPointVoxelAxis');
    expect(accumulation).toContain('atomicMax(&scratch[metadata + 1u], pixel)');
    expect(integration).toContain('mean: array<u32>');
    expect(integration).toContain('mean[destination] = frameBits');
    const statusNode = nodes.find(node => node.id === `${IDENTIFIER}-publish-status`);
    expect(
      statusNode?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === originalComplete
      )
    ).toBe(true);
  });

  it('declares the unit-weight route with the optional frame and geometry bindings absent', () => {
    const {graph, props} = createFixture();
    const contributor = new GPUSemanticVoxelFusion({
      ...props,
      depth: {...props.depth, validity: undefined},
      mask: undefined,
      pixelWeights: undefined,
      inputComplete: undefined,
      occupancy: undefined,
      occupancyComplete: undefined,
      parameters: undefined
    });
    const kernels = getParsedKernelSources(contributor.getCommandNodes(graph));
    const accumulation = kernels.get(`${IDENTIFIER}-accumulate`) ?? '';
    expect(getStorageBindingCount(accumulation)).toBe(6);
    expect(accumulation).toContain('let weight = 1.0;');
  });
});
