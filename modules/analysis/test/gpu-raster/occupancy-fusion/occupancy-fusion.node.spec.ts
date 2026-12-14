// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type VertexFormat} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  GPUVolumeOccupancyFusion,
  getGPUVolumeOccupancyFusionParameterValues,
  type GPUVolumeOccupancyFusionProps
} from '../../../src/raster-analysis/voxelization/occupancy-fusion/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {fuseOccupancyOnLattice, type LatticeRay} from './occupancy-fusion-oracle';

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends VertexFormat>(id: string, format: Format, length: number) =>
    createTransientView(graph, id, format, length);
  const dimensions: [number, number, number] = [4, 2, 1];
  const stateView = <Format extends 'sint32' | 'uint32'>(id: string, format: Format) =>
    graph.createDataView(graph.importBuffer({id, byteLength: 32, usage: Buffer.STORAGE}), {
      format,
      length: 8
    });
  const props: GPUVolumeOccupancyFusionProps = {
    grid: {dimensions, parameters: view('placement', 'float32', 4)},
    origins: view('origins', 'float32x3', 4),
    endpoints: view('endpoints', 'float32x3', 4),
    hits: view('hits', 'uint32', 4),
    mask: view('mask', 'uint32', 4),
    parameters: view('settings', 'uint32', 3),
    output: {
      logOdds: stateView('odds', 'sint32'),
      validity: stateView('validity', 'uint32'),
      status: {
        invalidCount: view('invalid-count', 'uint32', 1),
        invalidParameters: view('invalid-parameters', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    }
  };
  return {graph, props, dimensions, view};
}

describe('dense volume occupancy fusion CPU oracle', () => {
  it('accumulates only up to the return and distinguishes cancellation from unobserved space', () => {
    const hit: LatticeRay = {start: [1, 1, 1], endpoint: [9, 1, 1]};
    const miss: LatticeRay = {start: [9, 1, 1], endpoint: [11, 1, 1], hit: false};
    const first = fuseOccupancyOnLattice([4, 1, 1], [hit]);
    expect(first).toEqual({
      logOdds: [-512, -512, 1024, 0],
      validity: [1, 1, 1, 0],
      invalidCount: 0
    });
    expect(fuseOccupancyOnLattice([4, 1, 1], [hit], first).logOdds).toEqual([
      -1024, -1024, 2048, 0
    ]);
    expect(fuseOccupancyOnLattice([4, 1, 1], [miss, miss], first)).toEqual({
      logOdds: [-512, -512, 0, 0],
      validity: [1, 1, 1, 0],
      invalidCount: 0
    });
  });

  it('bounds an observed prior before adding the frame evidence', () => {
    const frame = fuseOccupancyOnLattice(
      [1, 1, 1],
      [{start: [1, 1, 1], endpoint: [3, 1, 1], hit: false}],
      {logOdds: [33792], validity: [1], invalidCount: 0},
      {freeUnits: 512, occupiedUnits: 1024, maximumUnits: 32768}
    );
    expect(frame).toEqual({logOdds: [32256], validity: [1], invalidCount: 0});
  });

  it('assigns a face ray to the upper column and skips cells touched only at a corner', () => {
    const face = fuseOccupancyOnLattice(
      [3, 2, 1],
      [
        {start: [12, 4, 2], endpoint: [4, 4, 2]},
        {start: [0, 8, 2], endpoint: [12, 8, 2]}
      ]
    );
    expect(face.logOdds).toEqual([0, 0, 0, 0, 1024, -512]);
    expect(face.validity).toEqual([0, 0, 0, 0, 1, 1]);
    const corner = fuseOccupancyOnLattice(
      [3, 3, 3],
      [{start: [-2, -2, -2], endpoint: [10, 10, 10]}]
    );
    expect(corner.logOdds.filter(Boolean)).toEqual([-512, -512, 1024]);
    expect(corner.validity.flatMap((valid, index) => (valid ? [index] : []))).toEqual([0, 13, 26]);
  });

  it('distinguishes a lower-face hit, an upper-face no-hit, and zero-length contact', () => {
    const frame = fuseOccupancyOnLattice(
      [2, 1, 1],
      [
        {start: [-4, 1, 1], endpoint: [0, 1, 1]},
        {start: [4, 1, 1], endpoint: [8, 1, 1]},
        {start: [4, 1, 1], endpoint: [4, 1, 1]},
        {start: [NaN, 1, 1], endpoint: [4, 1, 1], mask: 0}
      ]
    );
    expect(frame).toEqual({logOdds: [1024, -512], validity: [1, 1], invalidCount: 1});
  });
});

describe('GPUVolumeOccupancyFusion construction', () => {
  it('validates grid rank, axis length, cell count, and placement view length', () => {
    const {props, view} = createFixture();
    const make = (grid: GPUVolumeOccupancyFusionProps['grid']) =>
      new GPUVolumeOccupancyFusion({...props, grid});
    expect(() => make(undefined as never)).toThrow('volume-occupancy-fusion grid must be given');
    expect(() => make({...props.grid, dimensions: [1, 1] as never})).toThrow(
      'volume-occupancy-fusion grid.dimensions must have exactly 3 axes'
    );
    expect(() => make({...props.grid, dimensions: [1, 8193, 1]})).toThrow(
      'volume-occupancy-fusion grid.dimensions[1] must be an integer in [1, 8192]'
    );
    expect(() => make({...props.grid, dimensions: [4096, 1025, 1]})).toThrow(
      'volume-occupancy-fusion grid cell count must be at most 4194304'
    );
    expect(() => make({...props.grid, parameters: view('short-placement', 'float32', 3)})).toThrow(
      'volume-occupancy-fusion grid.parameters must have 4 rows'
    );
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
        })
    ).toThrow('volume-occupancy-fusion does not support longitude-latitude coordinates');
  });

  it('validates ray formats, matching lengths, and both work caps', () => {
    const {props, view} = createFixture();
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          origins: view('bad-origin-format', 'uint32x3', 4) as unknown as GraphDataView<'float32x3'>
        })
    ).toThrow(/volume-occupancy-fusion origins must be packed.*float32x3/);
    expect(
      () =>
        new GPUVolumeOccupancyFusion({...props, origins: view('too-many', 'float32x3', 1048577)})
    ).toThrow('volume-occupancy-fusion origins.length must be at most 1048576');
    expect(
      () => new GPUVolumeOccupancyFusion({...props, endpoints: view('short-ends', 'float32x3', 3)})
    ).toThrow('volume-occupancy-fusion endpoints must have 4 rows');
    expect(
      () => new GPUVolumeOccupancyFusion({...props, hits: view('short-hits', 'uint32', 3)})
    ).toThrow('volume-occupancy-fusion hits must have 4 rows');
    expect(
      () => new GPUVolumeOccupancyFusion({...props, mask: view('short-mask', 'uint32', 3)})
    ).toThrow('volume-occupancy-fusion mask must have 4 rows');
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          grid: {...props.grid, dimensions: [8192, 1, 1]},
          origins: view('origins-over-work-budget', 'float32x3', 4097),
          endpoints: view('endpoints-over-work-budget', 'float32x3', 4097),
          hits: undefined,
          mask: undefined
        })
    ).toThrow(
      'volume-occupancy-fusion origins.length * (grid width + height + depth - 2) must be at most 33554432'
    );
  });

  it('validates settings, output/status shape and aliases', () => {
    const {props, view} = createFixture();
    const {output} = props;
    expect(
      () =>
        new GPUVolumeOccupancyFusion({...props, parameters: view('short-settings', 'uint32', 2)})
    ).toThrow('volume-occupancy-fusion parameters must have 3 rows');
    expect(() => new GPUVolumeOccupancyFusion({...props, reset: 'yes' as never})).toThrow(
      'volume-occupancy-fusion reset must be a boolean'
    );
    expect(() => new GPUVolumeOccupancyFusion({...props, output: undefined as never})).toThrow(
      'volume-occupancy-fusion output must be given'
    );
    expect(
      () =>
        new GPUVolumeOccupancyFusion({...props, output: {...output, status: undefined as never}})
    ).toThrow('volume-occupancy-fusion output.status must be given');
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          output: {...output, logOdds: view('short-odds', 'sint32', 7)}
        })
    ).toThrow('volume-occupancy-fusion output.logOdds must have 8 rows');
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          output: {...output, validity: view('short-validity', 'uint32', 7)}
        })
    ).toThrow('volume-occupancy-fusion output.validity must have 8 rows');
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          output: {
            ...output,
            status: {...output.status, complete: view('wide-complete', 'uint32', 2)}
          }
        })
    ).toThrow('volume-occupancy-fusion output.status.complete must have 1 rows');
    const unsupported = {...output.status, overflow: view('overflow', 'uint32', 1)};
    expect(
      () => new GPUVolumeOccupancyFusion({...props, output: {...output, status: unsupported}})
    ).toThrow('volume-occupancy-fusion output.status.overflow has no writer');
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          output: {
            ...output,
            status: {...output.status, complete: props.grid.parameters as never}
          }
        })
    ).toThrow(/volume-occupancy-fusion output.status.complete must be packed.*uint32/);
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          output: {...output, status: {...output.status, complete: output.status.invalidCount}}
        })
    ).toThrow(/volume-occupancy-fusion .*aligned binding byte ranges must not overlap/);
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          origins: view('single-start', 'float32x3', 1),
          endpoints: view('single-end', 'float32x3', 1),
          hits: undefined,
          mask: output.status.invalidCount
        })
    ).toThrow(
      'volume-occupancy-fusion outputs must not share buffers with inputs: output.status.invalidCount conflicts with mask'
    );
  });

  it('checks graph membership and device binding limits before declaring kernels', () => {
    const {graph, props} = createFixture();
    const fusion = new GPUVolumeOccupancyFusion(props);
    const otherGraph = new GPUCommandGraph(graph.device);
    expect(() => fusion.getCommandNodes(otherGraph)).toThrow(
      'volume-occupancy-fusion views must belong to the target graph'
    );
    Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {value: 6});
    expect(() => fusion.getCommandNodes(graph)).toThrow(
      'volume-occupancy-fusion occupancy fusion storage binding count must be at most 6'
    );
  });

  it('refuses transient storage for each persistent state port', () => {
    const {props, view} = createFixture();
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          output: {...props.output, logOdds: view('transient-odds', 'sint32', 8)}
        })
    ).toThrow(
      'volume-occupancy-fusion output.logOdds must use an imported nontransient buffer for replay'
    );
    expect(
      () =>
        new GPUVolumeOccupancyFusion({
          ...props,
          reset: true,
          output: {...props.output, validity: view('transient-validity', 'uint32', 8)}
        })
    ).toThrow(
      'volume-occupancy-fusion output.validity must use an imported nontransient buffer for replay'
    );
  });

  it('validates live setting packer bounds and writes fixed-point magnitudes', () => {
    expect(Array.from(getGPUVolumeOccupancyFusionParameterValues())).toEqual([512, 1024, 4096]);
    expect(
      Array.from(
        getGPUVolumeOccupancyFusionParameterValues({freeLogOdds: -0.1, maximumLogOdds: 0.5})
      )
    ).toEqual([102, 1024, 512]);
    expect(() => getGPUVolumeOccupancyFusionParameterValues({freeLogOdds: 0})).toThrow(
      /getGPUVolumeOccupancyFusionParameterValues freeLogOdds must/
    );
    expect(() => getGPUVolumeOccupancyFusionParameterValues({occupiedLogOdds: 2})).toThrow(
      /getGPUVolumeOccupancyFusionParameterValues occupiedLogOdds must/
    );
    expect(() => getGPUVolumeOccupancyFusionParameterValues({maximumLogOdds: NaN})).toThrow(
      /getGPUVolumeOccupancyFusionParameterValues maximumLogOdds must/
    );
  });

  it('captures caller maps and declares bounded atomic traversal and a separate integration pass', () => {
    const {graph, props, dimensions, view} = createFixture();
    const fusion = new GPUVolumeOccupancyFusion(props);
    dimensions[0] = 1;
    props.reset = true;
    props.mask = undefined;
    props.output.status.complete = view('mutated-status', 'uint32', 2);
    const sources = getParsedKernelSources(fusion.getCommandNodes(graph));
    expect(fusion.cellCount).toBe(8);
    expect([...sources.keys()]).toEqual(
      ['prepare', 'clear-evidence', 'traverse', 'integrate', 'status'].map(
        stage => `volume-occupancy-fusion-${stage}`
      )
    );
    const traversal = 'volume-occupancy-fusion-traverse';
    expect(sources.constantsById.get(traversal)).toMatchObject({
      WIDTH: 4,
      MAXIMUM_CELL_VISITS: 5,
      INVOCATION_COUNT: 4
    });
    expect(sources.get(traversal)).toContain('evidence: array<atomic<u32>>');
    expect(sources.get(traversal)).toContain('rayMask[rayMaskOffset + index] == 0u');
    expect(sources.get(traversal)).toContain(
      'let orientation = orientVoxelGridProjection(start, endpoint, origin, ray.voxelSize, planes);'
    );
    expect(sources.get('volume-occupancy-fusion-integrate')).toContain('previous = clamp(logOdds');
  });
});
