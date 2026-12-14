// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {GPUReliefBlend} from '../../src/gpu-terrain/relief-visualization/gpu-relief-blend';
import {GPUTerrainContours} from '../../src/gpu-terrain/terrain-analysis/gpu-terrain-contours';
import {GPUTerrainSpikeRepair} from '../../src/gpu-terrain/terrain-decode/gpu-terrain-spike-repair';
import {
  GPUTerrainTiledFlow,
  type GPUTerrainFlowTile
} from '../../src/gpu-terrain/terrain-processing/gpu-terrain-tiled-flow';
import {makeGPURasterMetadata} from '../../src/raster-analysis/raster-grid';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

function checkWritableFields<Fields extends object>(
  fields: Fields,
  supportedField: keyof Fields & string,
  unsupportedField: string,
  extraView: GraphDataView<'uint32'>,
  message: string,
  construct: (fields: Fields) => void
) {
  const {[supportedField]: view, ...otherFields} = fields;
  const readSupported = vi.fn(() => view);
  const readUnsupported = vi.fn(() => extraView);
  class SupportedFields {
    get [supportedField]() {
      return readSupported();
    }
  }
  class UnsupportedFields extends SupportedFields {}
  Object.defineProperty(UnsupportedFields.prototype, unsupportedField, {get: readUnsupported});

  const extra = {[unsupportedField]: extraView};
  for (const record of [
    {...fields, ...extra},
    Object.assign(Object.create(extra), fields),
    Object.defineProperty({...fields}, unsupportedField, {value: extraView})
  ]) {
    expect(() => construct(record)).toThrow(message);
  }
  expect(readUnsupported).not.toHaveBeenCalled();
  expect(readSupported).not.toHaveBeenCalled();

  construct(Object.assign(new SupportedFields(), otherFields) as Fields);
  expect(readSupported).toHaveBeenCalledTimes(1);
  // Lead rule of 2026-12-02 (round 5): an unsupported accessor is ignored without being read, as
  // at bed78b077; getter-installed destinations are the roadmap row "Accessor-mutating callers".
  construct(Object.assign(new UnsupportedFields(), otherFields) as Fields);
  expect(readUnsupported).not.toHaveBeenCalled();
  expect(readSupported).toHaveBeenCalledTimes(2);
  construct(Object.assign(Object.create(null), fields));
  construct(Object.assign(runInNewContext('({})'), fields));
  construct({...fields, [unsupportedField]: undefined});
  construct(Object.assign(Object.create({[unsupportedField]: undefined}), fields));
}

it('validates level and aggregate status before GPUTerrainContours captures them', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid = makeGPURasterMetadata({width: 2, height: 2});
    const elevation = {
      id: 'elevation',
      format: 'float32' as const,
      storage: {
        kind: 'buffer' as const,
        values: createTransientView(graph, 'elevation', 'float32', 4)
      }
    };
    const count = createTransientView(graph, 'count', 'uint32', 1);
    const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    const level = {
      level: 0.5,
      vertices: createTransientView(graph, 'vertices', 'float32x2', 4),
      status: {count}
    };
    const props = {grid, elevation, levels: [level], output: {status: {overflow}}};
    checkWritableFields(
      level.status,
      'count',
      'complete',
      complete,
      'terrain-contours levels[0].status.complete has no writer; supported fields: count, requiredCount, overflow',
      status => {
        const contributor = new GPUTerrainContours({...props, levels: [{...level, status}]});
        expect(contributor.props.levels[0].status.count).toBe(count);
      }
    );
    checkWritableFields(
      props.output.status,
      'overflow',
      'complete',
      complete,
      'terrain-contours output.status.complete has no writer; supported fields: overflow',
      status => {
        const contributor = new GPUTerrainContours({...props, output: {status}});
        expect(contributor.props.output.status.overflow).toBe(overflow);
      }
    );
  } finally {
    device.destroy();
  }
});

it('validates GPUTerrainSpikeRepair output and status before capture', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid = makeGPURasterMetadata({width: 2, height: 2});
    const elevation = {
      id: 'elevation',
      format: 'float32' as const,
      storage: {
        kind: 'buffer' as const,
        values: createTransientView(graph, 'elevation', 'float32', 4)
      }
    };
    const values = createTransientView(graph, 'values', 'float32', 4);
    const validity = createTransientView(graph, 'validity', 'uint32', 4);
    const converged = createTransientView(graph, 'converged', 'uint32', 1);
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    checkWritableFields(
      {converged},
      'converged',
      'complete',
      complete,
      'terrain-spike-repair output.status.complete has no writer; supported fields: converged, iterationLimitReached',
      status => {
        const contributor = new GPUTerrainSpikeRepair({
          grid,
          elevation,
          output: {values, validity, status}
        });
        expect(contributor.props.output.status?.converged).toBe(converged);
      }
    );
    checkWritableFields(
      {values, validity},
      'validity',
      'outputValidity',
      validity,
      'terrain-spike-repair output.outputValidity has no writer; supported fields: values, validity, labels, statistics, status',
      output => {
        const contributor = new GPUTerrainSpikeRepair({grid, elevation, output});
        expect(contributor.props.output.validity).toBe(validity);
      }
    );
  } finally {
    device.destroy();
  }
});

it('rejects the legacy relief-blend validity key and lists validity as a supported output', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid = makeGPURasterMetadata({width: 1, height: 1});
    const layers = [createTransientView(graph, 'layer', 'float32', 1)];
    const parameters = createTransientView(graph, 'parameters', 'float32', 5);
    const blend = createTransientView(graph, 'blend', 'float32', 1);
    const validity = createTransientView(graph, 'validity', 'uint32', 1);
    checkWritableFields(
      {blend},
      'blend',
      'outputValidity',
      validity,
      'relief-blend output.outputValidity has no writer; supported fields: blend, color, validity',
      output => {
        const contributor = new GPUReliefBlend({grid, layers, parameters, output});
        expect(contributor.props.output.blend).toBe(blend);
      }
    );
    const contributor = new GPUReliefBlend({grid, layers, parameters, output: {blend, validity}});
    expect(contributor.props.output.validity).toBe(validity);
  } finally {
    device.destroy();
  }
});

it('validates GPUTerrainTiledFlow aggregate status before capture', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid = makeGPURasterMetadata({width: 1, height: 1});
    const tile: GPUTerrainFlowTile = {
      column: 0,
      row: 0,
      width: 1,
      height: 1,
      owned: [0, 0, 1, 1],
      flowDirections: createTransientView(graph, 'directions', 'uint32', 1),
      runoff: createTransientView(graph, 'runoff', 'float32', 1),
      streams: createTransientView(graph, 'streams', 'uint32', 1),
      output: {
        accumulation: createTransientView(graph, 'accumulation', 'float32', 1),
        status: createTransientView(graph, 'status', 'uint32', 1),
        reachIds: createTransientView(graph, 'reach-ids', 'uint32', 1)
      }
    };
    const converged = createTransientView(graph, 'converged', 'uint32', 1);
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    checkWritableFields(
      {converged},
      'converged',
      'complete',
      complete,
      'terrain-tiled-flow output.status.complete has no writer; supported fields:',
      status => {
        const contributor = new GPUTerrainTiledFlow({grid, tiles: [tile], output: {status}});
        expect(contributor.props.output?.status.converged).toBe(converged);
      }
    );
  } finally {
    device.destroy();
  }
});
