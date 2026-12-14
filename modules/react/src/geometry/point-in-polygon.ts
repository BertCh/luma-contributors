// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUPointInPolygonJoin,
  type GPUPointInPolygonBoundaryRule,
  GPUZonalStatistics
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  createLeases,
  destroyResources,
  rollbackResources,
  type OwnedResource
} from '../core/resources';
import type {ResidentGeoArrowGeometry} from '../geospatial/geoarrow';
import {acquireColumn} from '../statistics/columns';
import {readScalars} from '../statistics/commands';
import {type PolygonDataset, validatePolygonDataset} from '../statistics/types';

type PackedPolygons = Pick<
  PolygonDataset,
  'vertices' | 'ringOffsets' | 'polygonOffsets' | 'featureOffsets' | 'count'
>;

export type PointInPolygonSetup = {
  /** Immutable polygon geometry or a resident GeoArrow polygon upload. Rings close implicitly. */
  data: PackedPolygons | ResidentGeoArrowGeometry;
  pointCount: number;
  boundaryRule?: GPUPointInPolygonBoundaryRule;
  /** Bounding-box pairs. Defaults to eight per point, capped at the complete pair count. */
  candidateCapacity?: number;
  /** Interpret both inputs as longitude and latitude with straight edges in degrees. */
  geographic?: boolean;
  /** Required for value summaries outside React. The hook infers this from values. */
  statistics?: boolean;
  /** Check a small status block on each new join before publishing. Defaults to an explicit readStatus(). */
  verify?: boolean;
};

export type PointInPolygonInput = {
  /** XY pairs in the polygon coordinate space. GPU inputs are borrowed. */
  positions: Float32Array | Buffer;
  /** Advance after editing point positions in place. */
  positionRevision?: number;
  /** One observation per point. Supply when statistics are enabled. */
  values?: Float32Array | Buffer;
  /** Advance after editing observations in place. */
  valueRevision?: number;
};

export type PolygonStatistics<Column> = {
  validCount: Column;
  sum: Column;
  mean: Column;
  minimum: Column;
  maximum: Column;
};

export type PointInPolygonStatus = Readonly<{
  complete: boolean;
  overflow: boolean;
  /** Bounding-box candidate pairs. The value 0xffffffff is a lower bound. */
  candidateCount: number;
  uncertainCount: number;
  antimeridianUncertainCount: number;
  poleUncertainCount: number;
}>;

export type PointInPolygonResult = {
  /** One row per polygon feature. All IDs, counts and status fields are uint32. */
  count: number;
  /** Polygon row per point. Unassigned points store 0xffffffff. */
  pointFeatureRows: Buffer;
  counts: Buffer;
  /** Value measures are float32. The count includes only assigned, finite values. */
  statistics?: PolygonStatistics<Buffer>;
  status: {
    overflow: Buffer;
    candidateCount: Buffer;
    uncertainCount: Buffer;
    antimeridianUncertainCount?: Buffer;
    poleUncertainCount?: Buffer;
  };
  /** Advances only when the point-to-polygon assignment changes or is recomputed. */
  joinRevision: number;
  /** Advances on every submission. */
  revision: number;
  /** Whether this result can still be inspected, independent of retained storage. */
  isCurrent(): boolean;
  retain(): () => void;
  readStatus(): Promise<PointInPolygonStatus>;
  readRow(index: number): Promise<{count: number; statistics?: PolygonStatistics<number>}>;
};

type InputBinding = {
  input: Float32Array | Buffer;
  revision?: number;
  lease: ReturnType<typeof acquireColumn>;
};

type InputSlot = {binding?: InputBinding};

const validatedPackedPolygons = new WeakSet<PackedPolygons>();

function validatePolygons(data: PackedPolygons) {
  if (validatedPackedPolygons.has(data)) return;
  const {count, featureOffsets, polygonOffsets, ringOffsets, vertices} = data;
  if (count < 1 || !vertices.length) {
    throw new Error('PointInPolygon requires nonempty packed polygon geometry');
  }
  validatePolygonDataset({
    count,
    featureOffsets,
    polygonOffsets,
    ringOffsets,
    vertices,
    columns: {}
  });
  validatedPackedPolygons.add(data);
}

/** Compile the join separately so new observations need only the feature-row reduction. */
export async function createPointInPolygonSession(
  device: Device,
  {
    data,
    pointCount,
    boundaryRule = 'half-open',
    geographic = false,
    statistics = false,
    verify = false,
    candidateCapacity = pointCount *
      Math.min('featureCount' in data ? data.featureCount : data.count, 8)
  }: PointInPolygonSetup
) {
  if (device.type !== 'webgpu') throw new Error('PointInPolygon requires WebGPU');
  if (!('importToGraph' in data)) validatePolygons(data);
  const count = 'importToGraph' in data ? data.featureCount : data.count;
  const maximumBytes = Math.min(
    device.limits.maxBufferSize,
    device.limits.maxStorageBufferBindingSize
  );
  if (!Number.isSafeInteger(pointCount) || pointCount <= 0 || pointCount * 8 > maximumBytes) {
    throw new RangeError('PointInPolygon pointCount must fit the device storage limit');
  }

  const geometry: Buffer[] = [];
  let releasePolygons: (() => void) | undefined;
  const outputs: Buffer[] = [];
  const graphs: OwnedResource[] = [];
  const positions: InputSlot = {};
  const observations: InputSlot = {};
  let destroyed = false;
  let valid = false;
  let refreshAfterFailure = false;
  let revision = 0;
  let joinRevision = 0;
  let diagnostic: Promise<PointInPolygonStatus> | undefined;

  const {retain, release} = createLeases('PointInPolygon', () =>
    destroyResources('PointInPolygon outputs', outputs)
  );
  function sessionResources(): OwnedResource[] {
    return [
      {destroy: release},
      {destroy: () => releasePolygons?.()},
      ...geometry,
      {destroy: () => positions.binding?.lease.release()},
      {destroy: () => observations.binding?.lease.release()},
      ...graphs
    ];
  }
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    destroyResources('PointInPolygon', sessionResources());
  }
  function allocate(name: string, length: number) {
    const buffer = device.createBuffer({
      id: 'polygon-join-' + name,
      byteLength: length * 4,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.VERTEX
    });
    outputs.push(buffer);
    return buffer;
  }
  function upload(name: string, column: Float32Array | Uint32Array) {
    if (column.byteLength > maximumBytes)
      throw new RangeError('Polygon geometry exceeds device storage limits');
    const buffer = device.createBuffer({
      id: 'polygon-join-' + name,
      data: column,
      usage: Buffer.STORAGE
    });
    geometry.push(buffer);
    return buffer;
  }
  function bind<Format extends 'float32' | 'float32x2' | 'uint32'>(
    graph: GPUCommandGraph,
    buffer: Buffer,
    format: Format
  ) {
    const {id, byteLength, usage} = buffer;
    const resource = graph.importBuffer({id, byteLength, usage}, buffer);
    return graph.createDataView(resource, {
      format,
      length: byteLength / (format === 'float32x2' ? 8 : 4)
    });
  }
  function bindPolygons(graph: GPUCommandGraph) {
    if ('importToGraph' in data) {
      if (geographic && data.frame.localOrigin?.some(value => value !== 0)) {
        throw new Error('Geographic joins require absolute longitude and latitude');
      }
      releasePolygons = data.retain();
      const imported = data.importToGraph(graph, 'polygon-join-geoarrow').geometry;
      if (imported.kind !== 'polygons' || !count || !data.positionCount) {
        throw new Error('PointInPolygon requires a nonempty GeoArrow polygon upload');
      }
      return imported;
    }
    return {
      kind: 'polygons' as const,
      positions: bind(graph, upload('vertices', data.vertices), 'float32x2'),
      ringOffsets: bind(graph, upload('rings', data.ringOffsets), 'uint32'),
      polygonOffsets: bind(graph, upload('polygons', data.polygonOffsets), 'uint32'),
      featureOffsets: bind(graph, upload('features', data.featureOffsets), 'uint32')
    };
  }

  function bindInput(
    slot: InputSlot,
    input: Float32Array | Buffer,
    length: number,
    version: number | undefined,
    refresh: boolean
  ) {
    const previous = slot.binding;
    if (input === previous?.input) {
      if (refresh || !(input instanceof Float32Array) || previous.revision !== version)
        previous.lease.refresh();
      previous.revision = version;
      return previous.lease.buffer;
    }
    if (
      !(input instanceof Float32Array) &&
      outputs.some(buffer => buffer.handle === input.handle)
    ) {
      throw new Error('PointInPolygon inputs cannot alias session outputs');
    }
    // A retry or explicit revision still applies when another session owns the cached upload.
    const lease = acquireColumn(device, input, length, refresh || version !== undefined);
    slot.binding = {input, revision: version, lease};
    previous?.lease.release();
    return lease.buffer;
  }

  try {
    const graph = new GPUCommandGraph(device, {id: 'polygon-join'});
    graphs.push(graph);
    const pointFeatureRows = allocate('rows', pointCount);
    const counts = allocate('counts', count);
    const status = {
      overflow: allocate('overflow', 1),
      candidateCount: allocate('candidate-count', 1),
      uncertainCount: allocate('uncertain-count', 1),
      antimeridianUncertainCount: geographic ? allocate('antimeridian', 1) : undefined,
      poleUncertainCount: geographic ? allocate('pole', 1) : undefined
    };
    const coordinates = graph.importBuffer({
      id: 'points',
      byteLength: pointCount * 8,
      usage: Buffer.STORAGE
    });
    const contributor = new GPUPointInPolygonJoin({
      candidateCapacity,
      boundaryRule,
      spatialContext: geographic
        ? {coordinateSpace: 'longitude-latitude', metric: 'none'}
        : undefined,
      points: {
        kind: 'points',
        positions: graph.createDataView(coordinates, {format: 'float32x2', length: pointCount})
      },
      polygons: bindPolygons(graph),
      output: {
        pointFeatureRows: bind(graph, pointFeatureRows, 'uint32'),
        polygonAssignmentCounts: bind(graph, counts, 'uint32'),
        status: {
          overflow: bind(graph, status.overflow, 'uint32'),
          candidateCount: bind(graph, status.candidateCount, 'uint32'),
          uncertainCount: bind(graph, status.uncertainCount, 'uint32'),
          antimeridianUncertainCount:
            status.antimeridianUncertainCount &&
            bind(graph, status.antimeridianUncertainCount, 'uint32'),
          poleUncertainCount:
            status.poleUncertainCount && bind(graph, status.poleUncertainCount, 'uint32')
        }
      }
    });
    graph.add(contributor);
    const assignment = await graph.compileAsync();
    graphs.push(assignment);

    let bands: PolygonStatistics<Buffer> | undefined;
    let reduction: CompiledGPUCommandGraph | undefined;
    if (statistics) {
      const statisticsGraph = new GPUCommandGraph(device, {id: 'polygon-join-statistics'});
      graphs.push(statisticsGraph);
      const values = statisticsGraph.importBuffer({
        id: 'observations',
        byteLength: pointCount * 4,
        usage: Buffer.STORAGE
      });
      bands = {
        validCount: allocate('valid-count', count),
        sum: allocate('sum', count),
        mean: allocate('mean', count),
        minimum: allocate('minimum', count),
        maximum: allocate('maximum', count)
      };
      statisticsGraph.add(
        new GPUZonalStatistics({
          features: {
            kind: 'feature-rows',
            pointFeatureRows: bind(statisticsGraph, pointFeatureRows, 'uint32'),
            featureCount: count
          },
          values: statisticsGraph.createDataView(values, {format: 'float32', length: pointCount}),
          sumOrder: 'atomic',
          output: {
            validCount: bind(statisticsGraph, bands.validCount, 'uint32'),
            sum: bind(statisticsGraph, bands.sum, 'float32'),
            mean: bind(statisticsGraph, bands.mean, 'float32'),
            minimum: bind(statisticsGraph, bands.minimum, 'float32'),
            maximum: bind(statisticsGraph, bands.maximum, 'float32')
          }
        })
      );
      reduction = await statisticsGraph.compileAsync();
      graphs.push(reduction);
    }

    function explainOverflow(candidateCount: number) {
      const summary = `PointInPolygon candidateCapacity ${candidateCapacity} exceeded`;
      const partition = 'Batch points, partition polygon coverage, or reduce overlap.';
      if (candidateCount === 0xffffffff) {
        return `${summary}. Found at least ${candidateCount} candidates (count saturated). ${partition}`;
      }
      let enablesEdgeSlabs: boolean;
      try {
        // Reuse the contributor's capacity and device-specific page validation without compiling.
        const retry = new GPUPointInPolygonJoin({
          ...contributor.props,
          candidateCapacity: candidateCount
        });
        enablesEdgeSlabs = retry.edgeSlabs && !contributor.edgeSlabs;
      } catch (error) {
        const detail = error instanceof Error ? ` (${error.message})` : '';
        return `${summary}. The ${candidateCount} candidates exceed retry limits${detail}. ${partition}`;
      }
      const scratch = enablesEdgeSlabs
        ? ' This retry enables edge slabs and their scratch buffers.'
        : '';
      return `${summary}. Retry with candidateCapacity ${candidateCount} if it fits device storage binding and memory limits.${scratch} ${partition}`;
    }

    async function gatherStatus() {
      const buffers = [status.overflow, status.candidateCount, status.uncertainCount];
      if (status.antimeridianUncertainCount && status.poleUncertainCount) {
        buffers.push(status.antimeridianUncertainCount, status.poleUncertainCount);
      }
      const words = await readScalars(device, buffers, 0);
      const overflow = Boolean(words.getUint32(0, true));
      const candidateCount = words.getUint32(4, true);
      const uncertainCount = words.getUint32(8, true);
      const antimeridianUncertainCount = geographic ? words.getUint32(12, true) : 0;
      const poleUncertainCount = geographic ? words.getUint32(16, true) : 0;
      return Object.freeze({
        complete:
          !overflow && !uncertainCount && !antimeridianUncertainCount && !poleUncertainCount,
        overflow,
        candidateCount,
        uncertainCount,
        antimeridianUncertainCount,
        poleUncertainCount
      });
    }

    return {
      destroy,
      async run(input: PointInPolygonInput): Promise<PointInPolygonResult> {
        if (destroyed || device.isLost) throw new Error('PointInPolygon session unavailable');
        if (Boolean(input.values) !== statistics)
          throw new Error('PointInPolygon values must match the statistics setup');
        // The pipeline only calls run with identical inputs when explicitly asked to refresh.
        // Refresh both columns in that case. A value-only revision skips the spatial join.
        const samePositions =
          positions.binding?.input === input.positions &&
          positions.binding.revision === input.positionRevision;
        const refresh =
          refreshAfterFailure ||
          (samePositions &&
            observations.binding?.input === input.values &&
            observations.binding?.revision === input.valueRevision);
        const changed = !samePositions || refresh;
        valid = false;
        let encoder: CommandEncoder | undefined;
        try {
          const values =
            input.values &&
            bindInput(observations, input.values, pointCount, input.valueRevision, refresh);
          const points = bindInput(
            positions,
            input.positions,
            2 * pointCount,
            input.positionRevision,
            refresh
          );
          encoder = device.createCommandEncoder();
          if (changed) {
            assignment.encode(encoder, {parameters: undefined, buffers: {points}});
          }
          if (reduction && values) {
            reduction.encode(encoder, {
              parameters: undefined,
              buffers: {observations: values}
            });
          }
          device.submit(encoder.finish());
        } catch (error) {
          // A partial bind or submission failure can leave either shared upload stale.
          refreshAfterFailure = true;
          const binding = positions.binding;
          positions.binding = undefined;
          rollbackResources(
            'PointInPolygon',
            [{destroy: () => binding?.lease.release()}, {destroy: () => encoder?.destroy()}],
            error,
            'execution'
          );
        }
        const current = ++revision;
        refreshAfterFailure = false;
        valid = true;
        if (changed) {
          joinRevision++;
          diagnostic = undefined;
        }
        function isCurrent() {
          return valid && !destroyed && !device.isLost && revision === current;
        }
        function checkCurrent() {
          if (!isCurrent()) throw new Error('PointInPolygon result is no longer current');
        }
        const result: PointInPolygonResult = {
          count,
          pointFeatureRows,
          counts,
          status,
          statistics: bands,
          revision,
          joinRevision,
          isCurrent,
          retain,
          async readStatus() {
            checkCurrent();
            if (!diagnostic) {
              const pending = gatherStatus().catch(error => {
                // A later join may already have started its own read.
                if (diagnostic === pending) diagnostic = undefined;
                throw error;
              });
              diagnostic = pending;
            }
            const report = await diagnostic;
            checkCurrent();
            return report;
          },
          async readRow(index) {
            checkCurrent();
            if (!Number.isInteger(index) || index < 0 || index >= count) {
              throw new RangeError('PointInPolygon row is outside the polygon dataset');
            }
            const columns = bands
              ? [counts, bands.validCount, bands.sum, bands.mean, bands.minimum, bands.maximum]
              : [counts];
            const row = await readScalars(device, columns, index);
            checkCurrent();
            return {
              count: row.getUint32(0, true),
              statistics: bands
                ? {
                    validCount: row.getUint32(4, true),
                    sum: row.getFloat32(8, true),
                    mean: row.getFloat32(12, true),
                    minimum: row.getFloat32(16, true),
                    maximum: row.getFloat32(20, true)
                  }
                : undefined
            };
          }
        };
        if (verify) {
          const report = await result.readStatus();
          checkCurrent();
          if (!report.complete) {
            throw new Error(
              report.overflow
                ? explainOverflow(report.candidateCount)
                : 'PointInPolygon detected uncertain containment or unprepared geographic rings'
            );
          }
        }
        return result;
      }
    };
  } catch (error) {
    rollbackResources('PointInPolygon', sessionResources(), error);
  }
}
