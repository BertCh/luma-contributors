// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  captureWritableStatusFields,
  isGPUStatusDestination
} from '../../src/analysis-core/kernels/construction-snapshot';
import {GPUParameterBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {addDriveTimeCatchmentRecipe} from '../../src/gpu-network/recipes/drive-time-catchment-recipe';
import {GPUTransitionDiagnostics} from '../../src/gpu-spatial-analysis/distribution-dynamics/gpu-transition-diagnostics';
import {GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH} from '../../src/gpu-spatial-analysis/emerging-hot-spots/index';
import {addPreparedRecipe} from '../../src/gpu-spatial-analysis/recipes/prepared-recipe';
import {
  addSpaceTimeHotSpotsRecipe,
  type GPUSpaceTimeHotSpotsRecipeProps
} from '../../src/gpu-spatial-analysis/recipes/space-time-hot-spots-recipe';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {countStatusEdgeEventsOnCPU, createStatusMetadata} from './status-destination-oracle';

function createHotSpotProps(graph: GPUCommandGraph): GPUSpaceTimeHotSpotsRecipeProps {
  return {
    id: 'status-hot-spots',
    timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 2),
    calendarParameters: createTransientView(graph, 'calendar', 'sint32', 2),
    cells: {
      kind: 'lattice',
      positions: createTransientView(graph, 'positions', 'float32x2', 2),
      width: 2,
      height: 2,
      bounds: [0, 0, 2, 2]
    },
    slices: {step: 'month', origin: {year: 2024}, count: 6},
    settings: {temporalWindow: 1},
    parameters: new GPUParameterBuffer(graph.device, {
      id: 'settings',
      format: 'float32',
      length: GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH
    })
  };
}

it('rejects foreign graph destinations and distinguishes a registered handle from a copy', () => {
  const require = createRequire(import.meta.url);
  const foreignGraph: typeof import('@luma.gl/graph/api') = require('@luma.gl/graph/api');
  const foreignData: typeof import('@luma.gl/graph/api') = require('@luma.gl/graph/api');
  const foreignCore: typeof import('@luma.gl/core/test-utils') = require('@luma.gl/core/test-utils');
  const device = new foreignCore.NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  try {
    const graph = new foreignGraph.GPUCommandGraph(device);
    const converged = foreignGraph.createTransientView(graph, 'converged', 'uint32', 1);
    const props = {
      id: 'status-diagnostics',
      counts: foreignGraph.createTransientView(graph, 'counts', 'uint32', 4),
      classCount: 2
    };
    const steadyStates = foreignGraph.createTransientView(graph, 'steady-states', 'float32', 2);
    const chunk = new foreignData.GPUData({
      format: 'uint32',
      length: 1,
      buffer,
      bufferOwnership: 'borrow'
    });
    const vectorLike = {length: 1, data: [chunk]};
    const vector = graph.importGPUVector('vector', vectorLike);
    const foreignEmpty = graph.importGPUVector('empty', {
      format: 'uint32',
      length: 0,
      data: []
    });
    const localEmpty = new GPUCommandGraph(device).importGPUVector('empty', {
      format: 'uint32',
      length: 0,
      data: []
    });
    const descriptor = {format: 'uint32', byteOffset: 0, buffer: converged.buffer};
    expect(converged).not.toBeInstanceOf(GraphDataView);
    expect(foreignGraph.GPUCommandGraph).not.toBe(GPUCommandGraph);
    expect(vector).not.toBeInstanceOf(GraphVectorView);
    expect(buffer).not.toBeInstanceOf(Buffer);
    for (const complete of [
      converged,
      vector,
      vectorLike,
      {...vectorLike, format: 'uint32'},
      localEmpty,
      descriptor,
      buffer,
      {...vector}
    ]) {
      const status = {converged, complete};
      expect(
        () => new GPUTransitionDiagnostics({...props, output: {steadyStates, status}})
      ).toThrow(
        'status-diagnostics output.status.complete has no writer; supported fields: converged'
      );
    }
    const metadata = createStatusMetadata(converged);
    const EmptyManifest = class GraphVectorView {
      format = 'uint32';
      length = 0;
      valueLength = 0;
      stride = 1;
      byteStride = 4;
      rowByteLength = 4;
      data = [];
    };
    const status = {
      converged,
      notes: metadata.status.provenance,
      emptyManifest: new EmptyManifest(),
      foreignEmpty,
      copiedDescriptor: {...descriptor, buffer: {...converged.buffer}}
    };
    expect(isGPUStatusDestination(status.copiedDescriptor)).toBe(false);
    const diagnostics = new GPUTransitionDiagnostics({...props, output: {steadyStates, status}});
    expect(diagnostics.props.output.status).toEqual({converged});
    expect(diagnostics.props.output.status?.converged).toBe(converged);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('the default prepared facade validates stable effective Proxy destinations', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const count = createTransientView(graph, 'count', 'uint32', 1);
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    const status = new Proxy<Record<string, unknown>>(
      {count, complete: 'label'},
      {
        get(source, key, receiver) {
          return key === 'complete' ? complete : Reflect.get(source, key, receiver);
        }
      }
    );
    expect(() =>
      addPreparedRecipe(graph, {status}, (_preparation, captured) =>
        captureWritableStatusFields(
          'proxy-default',
          captured.status,
          ['count'],
          'output.pairs.status'
        )
      )
    ).toThrow('proxy-default output.pairs.status.complete has no writer; supported fields: count');
  } finally {
    device.destroy();
  }
});

it('hot-spots rejects inherited and hidden destinations before scheduling and ignores metadata', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createHotSpotProps(graph);
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  try {
    const skippedEventCount = createTransientView(graph, 'skipped-event-count', 'uint32', 1);
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    const add = vi.spyOn(graph, 'add');
    for (const status of [
      Object.assign(Object.create({complete}), {skippedEventCount}),
      Object.defineProperty({skippedEventCount}, 'complete', {value: complete}),
      {skippedEventCount, complete: buffer},
      {skippedEventCount, complete: {format: 'uint32', byteOffset: 0, buffer: complete.buffer}}
    ]) {
      expect(() => addSpaceTimeHotSpotsRecipe(graph, {...props, output: {status}})).toThrow(
        'status-hot-spots output.status.complete has no writer; supported fields: skippedEventCount, groupOverflow, groupRequiredCount'
      );
    }
    expect(add).not.toHaveBeenCalled();

    const metadata = createStatusMetadata(complete);
    let destinationReads = 0;
    const record = Object.defineProperties(
      {
        get skippedEventCount() {
          destinationReads++;
          return skippedEventCount;
        }
      },
      Object.getOwnPropertyDescriptors(metadata.status)
    );
    const status = new Proxy(record, {
      get(source, key, receiver) {
        if (
          key !== 'skippedEventCount' &&
          key !== 'groupOverflow' &&
          key !== 'groupRequiredCount'
        ) {
          throw new Error(`unexpected status read: ${String(key)}`);
        }
        return Reflect.get(source, key, receiver);
      }
    });
    const recipe = addSpaceTimeHotSpotsRecipe(graph, {...props, output: {status}});
    expect(recipe.status.stages[0].status.invalidCount).toBe(skippedEventCount);
    expect(destinationReads).toBe(1);
    expect(metadata.getReadCount()).toBe(0);
  } finally {
    buffer.destroy();
    props.parameters.destroy();
    device.destroy();
  }
});

it('hot-spots maps a consumed structural view with a stable buffer getter into preparation', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createHotSpotProps(graph);
  try {
    const timestamps = {
      ...props.timestamps,
      get buffer() {
        return props.timestamps.buffer;
      }
    };
    const recipe = addSpaceTimeHotSpotsRecipe(graph, {...props, timestamps});
    expect(recipe.status.stages[0].stage).toBe('slice-range');
  } finally {
    props.parameters.destroy();
    device.destroy();
  }
});

it('drive-time preserves snapping destinations with CPU attachments and view provenance', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const facilitiesOverflow = createTransientView(graph, 'facility-overflow', 'uint32', 1);
    const metadata = createStatusMetadata(facilitiesOverflow);
    const status = Object.defineProperties(
      {facilitiesOverflow},
      Object.getOwnPropertyDescriptors(metadata.status)
    );
    const recipe = addDriveTimeCatchmentRecipe(graph, {
      id: 'status-drive-time',
      topology: {
        offsets: createTransientView(graph, 'offsets', 'uint32', 5),
        neighbors: createTransientView(graph, 'neighbors', 'uint32', 8),
        weights: createTransientView(graph, 'weights', 'float32', 8),
        nodePositions: createTransientView(graph, 'node-positions', 'float32x2', 4)
      },
      facilities: createTransientView(graph, 'facilities', 'float32x2', 2),
      demand: createTransientView(graph, 'demand', 'float32x2', 6),
      maximumSnapDistance: createTransientView(graph, 'maximum-snap-distance', 'float32', 1),
      costBreaks: createTransientView(graph, 'cost-breaks', 'float32', 3),
      candidateCapacity: 16,
      output: {snapping: {status}}
    });
    expect(recipe.snapping?.status.facilitiesOverflow).toBe(facilitiesOverflow);
    expect(metadata.getReadCount()).toBe(0);
  } finally {
    device.destroy();
  }
});

it('the independent event count separates valid bins, time exclusions and spatial exclusions', () => {
  expect(countStatusEdgeEventsOnCPU()).toEqual({monthCounts: [1, 2], skippedEventCount: 2});
});
