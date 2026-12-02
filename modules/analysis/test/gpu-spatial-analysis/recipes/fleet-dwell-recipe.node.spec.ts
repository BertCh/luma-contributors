// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  addFleetDwellRecipe,
  addFleetDwellZoneEventsRecipe,
  type GPUFleetDwellRecipeProps,
  type GPUFleetDwellZoneEventsRecipeProps
} from '../../../src/gpu-spatial-analysis/recipes/fleet-dwell-recipe';
import {GPUTrajectoryMetrics} from '../../../src/gpu-spatial-analysis/trajectory-analysis/index';
import {GPUZoneEvents} from '../../../src/gpu-spatial-analysis/trajectory-zones/index';
import {GPUPointInPolygonJoin} from '../../../src/gpu-spatial-analysis/spatial-join/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  findNonFiniteBitcasts,
  findReservedIdentifiers
} from '../../../../../examples/deck/spatial-analysis-showcase/scripts/check-wgsl-identifiers.mjs';

function createProps(graph: GPUCommandGraph, zoneCount = 1): GPUFleetDwellRecipeProps {
  return {
    trajectories: {
      kind: 'trajectories',
      positions: createTransientView(graph, 'positions', 'float32x2', 2),
      timestamps: createTransientView(graph, 'timestamps', 'float32', 2),
      trackOffsets: createTransientView(graph, 'track-offsets', 'uint32', 2)
    },
    parameters: createTransientView(graph, 'parameters', 'float32', 4),
    stopCapacity: 64,
    zones: {
      kind: 'polygons',
      positions: createTransientView(graph, 'zone-positions', 'float32x2', zoneCount * 4),
      featureOffsets: createTransientView(graph, 'feature-offsets', 'uint32', zoneCount + 1),
      polygonOffsets: createTransientView(graph, 'polygon-offsets', 'uint32', zoneCount + 1),
      ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', zoneCount + 1),
      candidateCapacity: 1
    }
  };
}

it.each([
  'stops',
  'zone events'
] as const)('%s validates fleet table destinations and status', kind => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph, 2), id: 'fleet-contract'};
    const {positions, timestamps, trackOffsets} = props.trajectories;
    const capacity = kind === 'stops' ? 3 : 2;
    const build = (
      output: NonNullable<GPUFleetDwellRecipeProps['output']> &
        NonNullable<GPUFleetDwellZoneEventsRecipeProps['output']>
    ) =>
      kind === 'stops'
        ? addFleetDwellRecipe(graph, {...props, output, zoneCapacity: capacity})
        : addFleetDwellZoneEventsRecipe(graph, {
            id: props.id,
            zones: props.zones,
            trajectories: {kind: 'trajectories', positions, timestamps, trackOffsets},
            candidateCapacity: 4,
            trackEventCapacity: 4,
            output
          });
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    const count = createTransientView(graph, 'table-count', 'uint32', 1);
    const diagnostic = createTransientView(graph, 'diagnostic', 'uint32', 1);
    const compactCount = createTransientView(graph, 'compact-count', 'uint32', 1);
    const table = {
      keys: createTransientView(graph, 'keys', 'uint32', capacity),
      rowCount: createTransientView(graph, 'row-count', 'uint32', capacity),
      sum: createTransientView(graph, 'sum', 'float32', capacity),
      mean: createTransientView(graph, 'mean', 'float32', capacity),
      maximum: createTransientView(graph, 'maximum', 'float32', capacity),
      status: {count, label: 'trial'}
    };
    const add = vi.spyOn(graph, 'add');
    for (const [legacy, current] of [
      ['counts', 'rowCount'],
      ['sumValues', 'sum'],
      ['means', 'mean'],
      ['maximums', 'maximum']
    ] as const) {
      const read = vi.fn();
      const prototype = Object.defineProperty({}, legacy, {get: read});
      for (const invalid of [
        {...table, [legacy]: table[current]},
        {...table, [legacy]: undefined},
        Object.assign(Object.create(prototype), table)
      ]) {
        expect(() => build({table: invalid})).toThrow(
          `fleet-contract output.table.${legacy} was renamed to output.table.${current}`
        );
      }
      expect(read).not.toHaveBeenCalled();
    }

    const {status: tableStatus, ...columns} = table;
    for (const [name, view] of Object.entries(columns)) {
      for (const rows of [1, capacity + 1]) {
        const invalid = createTransientView(graph, `invalid-${name}-${rows}`, view.format, rows);
        expect(() => build({table: {...table, [name]: invalid}})).toThrow(
          `fleet-contract output.table.${name} must have exactly ${capacity} rows`
        );
      }
    }

    const status = {
      ...(kind === 'stops' ? {joinOverflow: diagnostic} : {trackOverflow: diagnostic}),
      label: 'trial'
    };
    const compactPath = kind === 'stops' ? 'stops' : 'events';
    const compactStatus = {count: compactCount, label: 'trial'};
    const invalid = {complete};
    expect(() => build({table: {...table, status: {...tableStatus, ...invalid}}})).toThrow(
      'fleet-contract output.table.status.complete has no writer'
    );
    const invalidStatus = {...status, ...invalid};
    expect(() => build({status: invalidStatus})).toThrow(
      'fleet-contract output.status.complete has no writer'
    );
    expect(() =>
      build({[compactPath]: {status: Object.assign(Object.create(invalid), compactStatus)}})
    ).toThrow(`fleet-contract output.${compactPath}.status.complete has no writer`);
    expect(add).not.toHaveBeenCalled();

    const result = build({table, status, [compactPath]: {status: compactStatus}});
    expect(result.table.keys).toBe(table.keys);
    expect(result.table.status.count).toBe(count);
    if ('stops' in result) {
      expect(result.stops.status.count).toBe(compactCount);
      expect(result.status.joinOverflow).toBe(diagnostic);
    } else {
      expect(result.events.status.count).toBe(compactCount);
      expect(result.status.trackOverflow).toBe(diagnostic);
    }
  } finally {
    device.destroy();
  }
});

it('rejects stop count overlap with later fleet table writes and accepts adjacent words', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph), id: 'fleet-writes'};
    const count = createTransientView(graph, 'stop-count-and-table-row-count', 'uint32', 2);
    const stops = {
      status: {count: graph.createDataView(count.buffer, {format: 'uint32', length: 1})}
    };
    const add = vi.spyOn(graph, 'add');
    for (const [path, table] of [
      ['output.table.rowCount', {rowCount: stops.status.count}],
      ['output.table.status.requiredCount', {status: {requiredCount: stops.status.count}}]
    ] as const) {
      const escapedPath = path.split('.').join('[.]');
      expect(() => addFleetDwellRecipe(graph, {...props, output: {stops, table}})).toThrow(
        new RegExp(
          `^fleet-writes output[.]stops[.]status[.]count .* ${escapedPath} .*must not overlap`
        )
      );
    }
    expect(add).not.toHaveBeenCalled();
    const rowCount = graph.createDataView(count.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const result = addFleetDwellRecipe(graph, {...props, output: {stops, table: {rowCount}}});
    expect(result.stops.status.count).toBe(stops.status.count);
    expect(result.table.rowCount).toBe(rowCount);
  } finally {
    device.destroy();
  }
});

it.each([
  'stops',
  'join',
  'zone events'
] as const)('keeps %s overflow separate from fleet table publication', variant => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph), id: 'fleet-writes'};
    const storage = createTransientView(graph, 'overflow-and-table-count', 'uint32', 2);
    const overflow = graph.createDataView(storage.buffer, {format: 'uint32', length: 1});
    const adjacent = graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const path = {
      stops: 'output.stops.status.overflow',
      join: 'output.status.joinOverflow',
      'zone events': 'output.events.status.overflow'
    }[variant];
    const build = (count: typeof overflow) => {
      const table = {status: {count}};
      if (variant === 'zone events') {
        return addFleetDwellZoneEventsRecipe(graph, {
          id: props.id,
          trajectories: {
            ...props.trajectories,
            timestampsLow: undefined,
            temporalContext: undefined
          },
          zones: props.zones,
          candidateCapacity: 4,
          trackEventCapacity: 4,
          output: {events: {status: {overflow}}, table}
        });
      }
      return addFleetDwellRecipe(graph, {
        ...props,
        output:
          variant === 'stops'
            ? {stops: {status: {overflow}}, table}
            : {status: {joinOverflow: overflow}, table}
      });
    };
    const add = vi.spyOn(graph, 'add');
    expect(() => build(overflow)).toThrow(
      new RegExp(
        `^fleet-writes (?=.*${path.split('.').join('[.]')})(?=.*output[.]table[.]status[.]count).*logical byte ranges must not overlap`
      )
    );
    expect(add).not.toHaveBeenCalled();
    const result = build(adjacent);
    expect(result.table.status.count).toBe(adjacent);
    if ('events' in result) expect(result.events.status.overflow).toBe(overflow);
    else if (variant === 'stops') expect(result.stops.status.overflow).toBe(overflow);
    else expect(result.status.joinOverflow).toBe(overflow);
  } finally {
    device.destroy();
  }
});

it.each([
  'stops',
  'zone events'
] as const)('%s protects imported trajectory offsets from table writes', variant => {
  const device = createNullWebGPUDevice();
  const buffer = device.createBuffer({
    data: Uint32Array.of(0, 2, 0),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph), id: 'fleet-inputs', stopCapacity: 1};
    const importStorage = (id: string) =>
      graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer);
    const trackOffsets = graph.createDataView(importStorage('trajectory-storage'), {
      format: 'uint32',
      length: 2
    });
    const outputStorage = importStorage('output-storage');
    const overlapping = graph.createDataView(outputStorage, {format: 'uint32', length: 1});
    const adjacent = graph.createDataView(outputStorage, {
      format: 'uint32',
      length: 1,
      byteOffset: 8
    });
    const trajectories = {
      ...props.trajectories,
      trackOffsets,
      timestampsLow: undefined,
      temporalContext: undefined
    };
    const build = (count: typeof overlapping) => {
      const output = {table: {status: {count}}};
      return variant === 'stops'
        ? addFleetDwellRecipe(graph, {...props, trajectories, output})
        : addFleetDwellZoneEventsRecipe(graph, {
            id: props.id,
            trajectories,
            zones: props.zones,
            candidateCapacity: 4,
            trackEventCapacity: 4,
            output
          });
    };
    const add = vi.spyOn(graph, 'add');
    expect(() => build(overlapping)).toThrow(
      /^fleet-inputs output[.]table[.]status[.]count .* trajectories[.]trackOffsets .*logical byte ranges must not overlap/
    );
    expect(add).not.toHaveBeenCalled();
    expect(build(adjacent).table.status.count).toBe(adjacent);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it.each([
  'stops',
  'zone events'
] as const)('%s accepts a count in the gap between strided trajectory IDs', variant => {
  const device = createNullWebGPUDevice();
  try {
    // A fresh graph per case: a successful build registers its resource IDs.
    const build = (byteOffset: number) => {
      const graph = new GPUCommandGraph(device);
      const props = {...createProps(graph), id: 'fleet-strided', stopCapacity: 1};
      const storage = createTransientView(graph, 'id-storage', 'uint32', 4).buffer;
      // Two IDs at bytes 0 and 8: the word at byte 4 is not part of the view.
      const sourceIds = graph.createDataView(storage, {format: 'uint32', length: 2, byteStride: 8});
      const count = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset});
      const trajectories = {
        ...props.trajectories,
        sourceIds,
        timestampsLow: undefined,
        temporalContext: undefined
      };
      const output = {table: {status: {count}}};
      const result =
        variant === 'stops'
          ? addFleetDwellRecipe(graph, {...props, trajectories, output})
          : addFleetDwellZoneEventsRecipe(graph, {
              id: props.id,
              trajectories,
              zones: props.zones,
              candidateCapacity: 4,
              trackEventCapacity: 4,
              output
            });
      return {count, retained: result.table.status.count};
    };
    for (const byteOffset of [0, 8]) {
      expect(() => build(byteOffset)).toThrow(
        /^fleet-strided .*trajectories[.]sourceIds.*logical byte ranges must not overlap/
      );
    }
    for (const byteOffset of [4, 12]) {
      const {count, retained} = build(byteOffset);
      expect(retained).toBe(count);
    }
  } finally {
    device.destroy();
  }
});

it('rejects disjoint byte ranges sharing a buffer in the stop-duration dispatch', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph), id: 'fleet-duration', stopCapacity: 1};
    const storage = createTransientView(graph, 'time-and-duration', 'float32', 3);
    const timestamps = graph.createDataView(storage.buffer, {format: 'float32', length: 2});
    const durations = graph.createDataView(storage.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 8
    });
    const add = vi.spyOn(graph, 'add');
    expect(() =>
      addFleetDwellRecipe(graph, {
        ...props,
        trajectories: {...props.trajectories, timestamps},
        output: {stops: {durations}}
      })
    ).toThrow(/^fleet-duration .*output[.]stops[.]durations.*trajectories[.]timestamps/);
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it.each([
  16, 256
])('splits the stop adapter for disjoint views of one buffer at byte %i', byteOffset => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph), stopCapacity: 2};
    const storage = createTransientView(graph, 'centroids-and-mask', 'uint32', byteOffset / 4 + 2);
    const centroids = graph.createDataView(storage.buffer, {format: 'float32x2', length: 2});
    const stopMask = graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: 2,
      byteOffset
    });
    const result = addFleetDwellRecipe(graph, {
      ...props,
      output: {stops: {centroids}},
      scratch: {stopMask}
    });
    expect(result.stops.centroids).toBe(centroids);
    const joinIndex = result.contributors.findIndex(
      contributor => contributor instanceof GPUPointInPolygonJoin
    );
    expect(
      result.contributors
        .slice(joinIndex - 2, joinIndex)
        .flatMap(contributor => contributor.getCommandNodes(graph).map(node => node.id))
    ).toEqual(['fleet-dwell-join-positions-kernel', 'fleet-dwell-stop-mask-kernel']);
  } finally {
    device.destroy();
  }
});

it('keeps sparse visit-table destinations separate from the dense fleet table', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {trajectories, zones} = createProps(graph);
    const dwellTimes = createTransientView(graph, 'visit-dwell-times', 'float32', 1);
    const props: GPUFleetDwellZoneEventsRecipeProps = {
      id: 'fleet-visit-table',
      trajectories: {...trajectories, timestampsLow: undefined, temporalContext: undefined},
      zones,
      candidateCapacity: 4,
      trackEventCapacity: 4,
      scratch: {
        visitTable: {
          ids: createTransientView(graph, 'visit-ids', 'uint32', 1),
          dwellTimes,
          status: {
            count: createTransientView(graph, 'visit-count', 'uint32', 1),
            overflow: createTransientView(graph, 'visit-overflow', 'uint32', 1)
          }
        }
      },
      output: {table: {maximum: dwellTimes}}
    };
    const add = vi.spyOn(graph, 'add');
    expect(() => addFleetDwellZoneEventsRecipe(graph, props)).toThrow(
      /^fleet-visit-table scratch[.]visitTable[.]dwellTimes .* output[.]table[.]maximum .*logical byte ranges must not overlap/
    );
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('forwards the complete declared double-single time column into stop metrics', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    props.trajectories.timestampsLow = createTransientView(graph, 'timestamps-low', 'float32', 2);
    props.trajectories.temporalContext = {
      encoding: 'double-single',
      unit: 'second',
      epoch: 0n,
      axis: {kind: 'irregular'}
    };
    const result = addFleetDwellRecipe(graph, props);
    const metrics = result.contributors.find(
      contributor => contributor instanceof GPUTrajectoryMetrics
    );
    expect(metrics).toBeInstanceOf(GPUTrajectoryMetrics);
    // Recipe configuration is captured before declaration; its values, rather than the
    // caller's mutable metadata object identity, must reach the contributor.
    expect((metrics as GPUTrajectoryMetrics).props.temporalContext).toEqual(
      props.trajectories.temporalContext
    );
    expect((metrics as GPUTrajectoryMetrics).props.timestampsLow).toBe(
      props.trajectories.timestampsLow
    );
  } finally {
    device.destroy();
  }
});

it.each([
  {name: 'stops', recipe: addFleetDwellRecipe},
  {name: 'zone events', recipe: addFleetDwellZoneEventsRecipe}
])('$name rejects a mismatched time declaration before adding nodes', ({recipe}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    props.trajectories.temporalContext = {
      encoding: 'int64-words',
      unit: 'millisecond',
      epoch: 'unix',
      axis: {kind: 'irregular'}
    };
    const add = vi.spyOn(graph, 'add');
    expect(() =>
      recipe(graph, {...props, candidateCapacity: 4, trackEventCapacity: 4} as never)
    ).toThrow(/does not support int64-words times/);
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('zone events rejects a low time part and forwards a supported declaration', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    props.trajectories.timestampsLow = createTransientView(graph, 'timestamps-low', 'float32', 2);
    const add = vi.spyOn(graph, 'add');
    expect(() =>
      addFleetDwellZoneEventsRecipe(graph, {
        ...props,
        candidateCapacity: 4,
        trackEventCapacity: 4
      } as never)
    ).toThrow(/timestampsLow/);
    expect(add).not.toHaveBeenCalled();
    delete props.trajectories.timestampsLow;
    props.trajectories.temporalContext = {
      encoding: 'float32-relative',
      unit: 'second',
      epoch: 0n,
      axis: {kind: 'irregular'}
    };
    const result = addFleetDwellZoneEventsRecipe(graph, {
      zones: props.zones,
      trajectories: {
        kind: 'trajectories',
        positions: props.trajectories.positions,
        timestamps: props.trajectories.timestamps,
        trackOffsets: props.trajectories.trackOffsets,
        temporalContext: {...props.trajectories.temporalContext, encoding: 'float32-relative'}
      },
      candidateCapacity: 4,
      trackEventCapacity: 4,
      scratch: {
        visitTable: {
          ids: createTransientView(graph, 'visit-ids', 'uint32', 4),
          status: {
            count: createTransientView(graph, 'visit-count', 'uint32', 1),
            overflow: createTransientView(graph, 'visit-overflow', 'uint32', 1)
          }
        }
      }
    });
    const events = result.contributors.find(contributor => contributor instanceof GPUZoneEvents);
    const statistics = result.status.stages.find(stage => stage.stage === 'zone-statistics');
    expect(statistics?.status.candidateOverflow).toBe(result.status.candidateOverflow);
    expect(statistics?.status.candidateOverflow).not.toBe(result.events.status.candidateOverflow);
    expect(
      result.status.stages.find(stage => stage.stage === 'visit-table')?.status
        .candidateOverflow === result.status.candidateOverflow
    ).toBe(true);
    expect((events as GPUZoneEvents).props.tracks.temporalContext).toEqual(
      props.trajectories.temporalContext
    );
  } finally {
    device.destroy();
  }
});

it('excludes spare stop slots before the zone join generates candidates', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const result = addFleetDwellRecipe(graph, createProps(graph));
    const join = result.contributors.find(
      contributor => contributor instanceof GPUPointInPolygonJoin
    );
    expect(join).toBeInstanceOf(GPUPointInPolygonJoin);
    expect((join as GPUPointInPolygonJoin).props.points.positions).not.toBe(result.stops.centroids);
    const joinIndex = result.contributors.indexOf(join!);
    const adapter = result.contributors[joinIndex - 1].getCommandNodes(graph);
    expect(adapter).toHaveLength(1);
    expect(adapter[0].id).toBe('fleet-dwell-stop-mask-kernel');
  } finally {
    device.destroy();
  }
});

it.each([
  {name: 'reserved identifiers', inspectSource: findReservedIdentifiers},
  {name: 'constant nonfinite bitcasts', inspectSource: findNonFiniteBitcasts}
])('the stop adapter generates WGSL without $name', ({inspectSource}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const result = addFleetDwellRecipe(graph, createProps(graph));
    const joinIndex = result.contributors.findIndex(
      contributor => contributor instanceof GPUPointInPolygonJoin
    );
    expect(joinIndex).toBeGreaterThan(0);
    const adapterNodes = result.contributors[joinIndex - 1].getCommandNodes(graph);
    const kernels = getGPUCommandNodeKernelSources(adapterNodes);
    expect(kernels).toHaveLength(1);
    for (const kernel of kernels) {
      expect(inspectSource(kernel.source), kernel.id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});
