// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUGraphDataView} from '@luma.gl/graph/api';
import {
  prepareGeoArrowGeometryPort,
  uploadGeoArrowGeometryPort,
  type PrepareGeoArrowGeometryPortOptions,
  type UploadedGeoArrowGeometryPort,
  type GeoArrowResidentGeometryPort
} from '@luma-contributors/analysis/geospatial-analysis';
import type {Table} from 'apache-arrow';
import {usePipeline, type PipelineOptions} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {createLeases, rollbackResources} from '../core/resources';

export type GeoArrowGeometryOptions = PrepareGeoArrowGeometryPortOptions & PipelineOptions;
export type GeoArrowBindings = Pick<
  UploadedGeoArrowGeometryPort,
  'geometry' | 'validity' | 'sourceFeatureRows'
>;

export type ResidentGeoArrowGeometry = Pick<
  UploadedGeoArrowGeometryPort,
  'frame' | 'precision' | 'encoding' | 'producerStatus'
> & {
  featureCount: number;
  positionCount: number;
  /** Packed float32 XY in the declared local frame, one pair per position. */
  positions: Buffer;
  /** Packed uint32 feature columns, including null and empty rows. */
  validity: Buffer;
  sourceFeatureRows: Buffer;
  sourceIds?: Buffer;
  /** Rebind every packed column to another graph without copying its storage. */
  importToGraph<Parameters>(graph: GPUCommandGraph<Parameters>, prefix?: string): GeoArrowBindings;
  /** Whether this upload is still the session's current result. */
  isCurrent(): boolean;
  /** Pin the upload until the returned function runs, including across table edits. */
  retain(): () => void;
};

function destroyUpload(source: UploadedGeoArrowGeometryPort) {
  const buffers = [...source.buffers.values()];
  try {
    source.destroy();
  } catch (error) {
    // An interrupted upload destructor can leave its other exposed buffers live.
    const liveBuffers = buffers.filter(buffer => !buffer.destroyed);
    rollbackResources('GeoArrow geometry', liveBuffers, error, 'upload disposal');
  }
}

function upload(
  device: Device,
  table: Table,
  options: PrepareGeoArrowGeometryPortOptions,
  isCurrent: () => boolean
) {
  if (device.isLost || device.type !== 'webgpu')
    throw new Error('GeoArrow requires a live WebGPU device');
  const prepared = prepareGeoArrowGeometryPort(table, options);
  const imports = new GPUCommandGraph(device);
  let source: UploadedGeoArrowGeometryPort;
  try {
    source = uploadGeoArrowGeometryPort(imports, prepared);
  } catch (error) {
    rollbackResources('GeoArrow', [imports], error, 'upload');
  }
  // The upload owns the native storage. No commands are recorded on this import graph.
  try {
    imports.destroy();
  } catch (error) {
    rollbackResources('GeoArrow', [{destroy: () => destroyUpload(source)}], error, 'upload');
  }
  const {geometry, buffers, encoding, frame, precision, producerStatus} = source;
  let disposed = false;
  const {retain, release} = createLeases('GeoArrow geometry', () => {
    disposed = true;
    destroyUpload(source);
  });
  function importToGraph<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    prefix = 'geoarrow'
  ): GeoArrowBindings {
    if (disposed || device.isLost || graph.device !== device) {
      throw new Error('GeoArrow geometry requires a live upload on the same device');
    }
    function bind<Format extends 'uint32' | 'float32x2'>(
      name: string,
      view: GPUGraphDataView<Format>
    ) {
      const buffer = buffers.get(view.buffer)!;
      const handle = graph.importBuffer(
        {id: prefix + '-' + name, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      const {format, length, byteOffset, byteStride} = view;
      return graph.createDataView(handle, {format, length, byteOffset, byteStride});
    }
    const common = {
      positions: bind('positions', geometry.positions),
      sourceIds: geometry.sourceIds && bind('sourceIds', geometry.sourceIds)
    };
    let port: GeoArrowResidentGeometryPort;
    if (geometry.kind === 'polygons') {
      port = {
        ...common,
        kind: 'polygons',
        featureOffsets: bind('featureOffsets', geometry.featureOffsets),
        polygonOffsets: bind('polygonOffsets', geometry.polygonOffsets),
        ringOffsets: bind('ringOffsets', geometry.ringOffsets)
      };
    } else {
      const base =
        geometry.kind === 'lines'
          ? {
              ...common,
              kind: 'lines' as const,
              lineOffsets: bind('lineOffsets', geometry.lineOffsets)
            }
          : {...common, kind: 'points' as const};
      port = geometry.featureOffsets
        ? {...base, featureOffsets: bind('featureOffsets', geometry.featureOffsets)}
        : base;
    }
    return {
      geometry: port,
      validity: bind('validity', source.validity),
      sourceFeatureRows: bind('sourceFeatureRows', source.sourceFeatureRows)
    };
  }
  const result: ResidentGeoArrowGeometry = {
    featureCount: source.validity.length,
    positionCount: geometry.positions.length,
    frame,
    precision,
    encoding,
    producerStatus,
    positions: buffers.get(geometry.positions.buffer)!,
    validity: buffers.get(source.validity.buffer)!,
    sourceFeatureRows: buffers.get(source.sourceFeatureRows.buffer)!,
    sourceIds: geometry.sourceIds && buffers.get(geometry.sourceIds.buffer),
    importToGraph,
    isCurrent: () => !disposed && !device.isLost && isCurrent(),
    retain
  };
  return {result, release};
}

/** Native XY GeoArrow ingestion. The table stays on the host and is never modified. */
export function createGeoArrowGeometrySession(
  device: Device,
  options: PrepareGeoArrowGeometryPortOptions = {}
) {
  let active: ReturnType<typeof upload> | undefined;
  let destroyed = false;
  return {
    run(table: Table) {
      if (destroyed) throw new Error('GeoArrow geometry session is unavailable');
      const next = upload(device, table, options, () => active === next);
      const previous = active;
      active = next;
      previous?.release();
      return next.result;
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      const previous = active;
      active = undefined;
      previous?.release();
    }
  };
}

export const geoArrowGeometryPipeline = definePipeline<
  PrepareGeoArrowGeometryPortOptions,
  Table,
  ResidentGeoArrowGeometry
>({
  setupKey: ({
    geometryColumn,
    encoding,
    localOrigin,
    frame,
    sourceRowOffset,
    sourceIds,
    precision,
    maximumAbsoluteError
  }) => [
    geometryColumn,
    encoding,
    localOrigin?.[0],
    localOrigin?.[1],
    frame,
    sourceRowOffset ?? 0,
    sourceIds,
    precision ?? 'allow-loss',
    maximumAbsoluteError
  ],
  create: createGeoArrowGeometrySession
});

export function useGeoArrowGeometry(table: Table, options: GeoArrowGeometryOptions = {}) {
  return usePipeline(geoArrowGeometryPipeline, options, table, options);
}
