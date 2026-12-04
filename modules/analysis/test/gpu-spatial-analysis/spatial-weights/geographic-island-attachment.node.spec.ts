// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUIslandAttachment,
  type GPUIslandAttachmentProps
} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createGeographicIslandScene,
  createThreeRepresentativeScene,
  getGeographicIslandAttachments
} from './geographic-island-attachment-oracle';
import {ISLAND_ATTACHMENT_NONE} from './island-attachment-test-utils';

function createShape(rowCount = 20) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${serial++}`, format, length);
  const props: GPUIslandAttachmentProps = {
    id: 'test-islands',
    spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'},
    positions: view('float32x2', rowCount),
    weights: {
      offsets: view('uint32', rowCount + 1),
      neighbors: view('uint32', rowCount),
      weights: view('float32', rowCount)
    },
    output: {
      offsets: view('uint32', rowCount + 1),
      neighbors: view('uint32', rowCount * 2),
      weights: view('float32', rowCount * 2),
      attachment: view('uint32', rowCount),
      added: view('uint32', rowCount * 2),
      status: {overflow: view('uint32', 1), uncertainCount: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

describe('geographic island attachment', () => {
  it('finds the hand-checkable spherical neighbors and excludes unusable representatives', () => {
    const scene = createGeographicIslandScene();
    const expected = new Array<number>(20).fill(ISLAND_ATTACHMENT_NONE);
    expected[0] = 1;
    expected[1] = 0;
    expected[4] = 5;
    expected[7] = 8;
    expect(getGeographicIslandAttachments(scene)).toEqual(expected);

    const positions = scene.positions.slice().fill(NaN);
    positions.set([-180, 0, 180, 0]);
    expected.fill(ISLAND_ATTACHMENT_NONE);
    expected[0] = 1;
    expected[1] = 0;
    expect(getGeographicIslandAttachments({...scene, positions})).toEqual(expected);
    positions[3] = 91;
    expect(getGeographicIslandAttachments({...scene, positions})).toEqual(
      expected.fill(ISLAND_ATTACHMENT_NONE)
    );
  });

  it('distinguishes great-circle distance from a wrapped longitude scaled by latitude', () => {
    const scene = createThreeRepresentativeScene([0, 80, 120, 80, 0, 62]);
    expect(120 * Math.cos((80 * Math.PI) / 180)).toBeGreaterThan(18);
    expect(getGeographicIslandAttachments(scene)).toEqual([
      1,
      ISLAND_ATTACHMENT_NONE,
      ISLAND_ATTACHMENT_NONE
    ]);
  });

  it('documents the float32 squared-component floor with distinct float64 neighbors', () => {
    const scene = createThreeRepresentativeScene([0, 0, 2 ** -76, 0, 2 ** -77, 0]);
    expect(getGeographicIslandAttachments(scene)).toEqual([
      2,
      ISLAND_ATTACHMENT_NONE,
      ISLAND_ATTACHMENT_NONE
    ]);
    for (const longitude of [scene.positions[2], scene.positions[4]]) {
      const east = Math.fround(Math.sin((longitude * Math.PI) / 180));
      expect(east).toBeGreaterThan(0);
      expect(Math.fround(east * east)).toBe(0);
    }
  });

  it('refuses a geographic fallback schedule above the whole-job command budget', () => {
    const {device, props} = createShape(98_305);
    try {
      const plan = GPUIslandAttachment.getExecutionPlan(props);
      expect(plan.route).toBe('grid');
      expect(plan.estimatedCommandNodeCount).toBe(4096 + 3 * 769 * 13 + 49);
      expect(plan.feasible).toBe(false);
      expect(() => new GPUIslandAttachment(props)).toThrow(
        /^test-islands estimated command node count .*32768/
      );
    } finally {
      device.destroy();
    }
  });

  it('refuses unsupported coordinate spaces, metrics and invalid context declarations', () => {
    const {device, props} = createShape();
    const cases: readonly (readonly [GPUSpatialContext, string])[] = [
      [
        {coordinateSpace: 'topology-only', metric: 'none'},
        'does not support topology-only coordinates'
      ],
      [
        {coordinateSpace: 'longitude-latitude', metric: 'rhumb'},
        'longitude-latitude positions need the great-circle metric'
      ],
      [
        {coordinateSpace: 'longitude-latitude', metric: 'ellipsoidal'},
        'longitude-latitude positions need the great-circle metric'
      ],
      [
        {coordinateSpace: 'longitude-latitude', metric: 'none'},
        'longitude-latitude positions need the great-circle metric'
      ],
      [{coordinateSpace: 'planar', metric: 'none'}, 'planar positions need the native metric'],
      [
        {coordinateSpace: 'longitude-latitude', metric: 'great-circle', units: 'native'},
        'geographic metrics cannot use native units'
      ],
      [
        {coordinateSpace: 'longitude-latitude', metric: 'great-circle', sphereRadius: 0},
        'sphereRadius needs a spherical metric and a positive finite value'
      ]
    ];
    try {
      for (const [spatialContext, reason] of cases) {
        const invalid = {...props, spatialContext};
        const message = new RegExp(`^test-islands spatialContext ${reason}`);
        expect(() => new GPUIslandAttachment(invalid)).toThrow(message);
        expect(() => GPUIslandAttachment.getExecutionPlan(invalid)).toThrow(message);
      }
    } finally {
      device.destroy();
    }
  });

  it('checks the existing scan cap, representative shape and packed format', () => {
    const small = createShape();
    const large = createShape(65_536);
    try {
      expect(() => new GPUIslandAttachment({...large.props, nearestSearch: 'scan'})).toThrow(
        /^test-islands rows for nearestSearch scan must be at most 65535/
      );
      const plan = GPUIslandAttachment.getExecutionPlan(large.props);
      expect(plan.route).toBe('grid');
      expect(plan.feasible).toBe(true);
      expect(plan.estimatedCommandNodeCount).toBe(4096 + 3 * 512 * 8 + 32);
      expect(
        () => new GPUIslandAttachment({...small.props, positions: small.view('float32x2', 19)})
      ).toThrow(/^test-islands positions row count must equal input CSR rows/);
      expect(
        () =>
          new GPUIslandAttachment({
            ...small.props,
            positions: small.view('float32', 20) as unknown as GPUIslandAttachmentProps['positions']
          })
      ).toThrow(/^test-islands positions .*float32x2/);
    } finally {
      small.device.destroy();
      large.device.destroy();
    }
  });

  it('qualifies input evidence and refuses unresolved classifications under its own ID', () => {
    const {device, props, view} = createShape();
    try {
      const complete = view('uint32', 1);
      const inputIncomplete = view('uint32', 1);
      const contributor = new GPUIslandAttachment({
        ...props,
        weights: {...props.weights, status: {complete}},
        output: {...props.output, status: {...props.output.status, inputIncomplete}}
      });
      expect(contributor.outputWeights.status?.complete).toBeDefined();
      expect(contributor.outputWeights.status?.complete).not.toBe(complete);
      expect(contributor.props.output.status.inputIncomplete).toBe(inputIncomplete);
      expect(
        () =>
          new GPUIslandAttachment({
            ...props,
            weights: {...props.weights, status: {unresolvedCount: view('uint32', 1)}}
          })
      ).toThrow(/^test-islands weights.status.unresolvedCount cannot be qualified/);
    } finally {
      device.destroy();
    }
  });

  it('snapshots the context and declares a cooperative spherical scan that excludes self', () => {
    const {device, graph, props} = createShape(129);
    try {
      recordWGSLKernelNodes(graph);
      const spatialContext: GPUSpatialContext = {
        coordinateSpace: 'longitude-latitude',
        metric: 'great-circle',
        units: 'kilometers',
        sphereRadius: 6371
      };
      const contributor = new GPUIslandAttachment({
        ...props,
        spatialContext,
        nearestSearch: 'scan'
      });
      spatialContext.coordinateSpace = 'planar';
      spatialContext.metric = 'native';
      spatialContext.sphereRadius = 1;

      const nodes = contributor.getCommandNodes(graph);
      expect(contributor.outputWeights.spatialContext).toMatchObject({
        coordinateSpace: 'longitude-latitude',
        metric: 'great-circle',
        sphereRadius: 6371
      });
      const secondBatch = getWGSLKernelNodeRecord(graph, 'test-islands-resolve-unproven-1');
      expect(secondBatch?.invocationCount).toBe(128 * 256);
      expect(secondBatch?.body).toContain('cursor[cursorOffset + 1u] + querySlot');
      expect(secondBatch?.body).toContain('other != island && isGeographicIslandRepresentative');
      expect(secondBatch?.body).toContain('geodesicCentralAngle(position, candidate)');
      expect(getWGSLKernelNodeRecord(graph, 'test-islands-resolve-unproven-2')).toBeUndefined();
      expect(getWGSLKernelNodeRecord(graph, 'test-islands-uncertain-count-clear')).toBeDefined();
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    } finally {
      device.destroy();
    }
  });

  it('plans a bounded periodic neighborhood and preflights before declaring geographic work', () => {
    const {device, graph, props} = createShape();
    try {
      const grid = {...props, nearestSearch: 'grid' as const};
      const plan = GPUIslandAttachment.getExecutionPlan(grid);
      expect(plan.route).toBe('grid');
      expect(plan.feasible).toBe(true);
      expect(plan.bindings['geographic grid offsets']).toBe(17 * 4);
      expect(plan.bindings['geographic search rows']).toBe(20 * 4);
      const insufficientLimits = {maxBufferSize: 1024, maxStorageBufferBindingSize: 159};
      expect(GPUIslandAttachment.getExecutionPlan(grid, insufficientLimits).feasible).toBe(false);
      recordWGSLKernelNodes(graph);
      const contributor = new GPUIslandAttachment(grid);
      const originalLimit = device.limits.maxStorageBufferBindingSize;
      Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {
        value: insufficientLimits.maxStorageBufferBindingSize,
        configurable: true
      });
      expect(() => contributor.getCommandNodes(graph)).toThrow(/^test-islands .* needs 160 bytes/);
      expect(getWGSLKernelNodeRecord(graph, 'test-islands-geographic-keys')).toBeUndefined();
      Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: originalLimit});
      const nodes = contributor.getCommandNodes(graph);
      const search = getWGSLKernelNodeRecord(graph, 'test-islands-geographic-seed');
      expect(search?.declarations).toContain('const GRID_COLUMNS: i32 = 4');
      expect(search?.declarations).toContain('const CELL_CAPACITY: u32 = 32u');
      expect(search?.body).toContain('if (count > CELL_CAPACITY)');
      expect(search?.body).toContain('candidateSlot < CELL_CAPACITY');
      expect(search?.body).toContain('% GRID_COLUMNS');
      expect(getWGSLKernelNodeRecord(graph, 'test-islands-resolve-unproven-0')).toBeDefined();
      expect(nodes.length).toBeLessThanOrEqual(plan.estimatedCommandNodeCount);
    } finally {
      device.destroy();
    }
  });
});
