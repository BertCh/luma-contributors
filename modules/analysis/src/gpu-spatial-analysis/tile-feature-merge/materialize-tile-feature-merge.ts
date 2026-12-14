// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GeoArrowBuilder, type GeoArrowGeometryWriter} from '@loaders.gl/core/geoarrow';
import {Buffer} from '@luma.gl/core/api';
import type {
  GPUGraphBufferHandle as GraphBufferHandle,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {Field, RecordBatch, Schema, Struct, Table, makeData} from 'apache-arrow';
import {
  readPackedBuffer,
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getOverlayOutputViews} from '../polygon-overlay/overlay-storage-validation';
import type {GPUTileFeatureMerge} from './gpu-tile-feature-merge';
import type {
  TileFeatureIdentity,
  TileFeatureMergePlan,
  TileFeatureSource
} from '../../geospatial-analysis/tile-feature-merge/tile-feature-merge-plan';

// The loaders.gl builder emits signed int32 List offsets.
const MAXIMUM_ARROW_LIST_OFFSET = 0x7fffffff;

export type MaterializeTileFeatureMergeOptions = {
  /** One submitted producer for each planned group. Input order does not affect row order. */
  merges: readonly Pick<GPUTileFeatureMerge, 'plan' | 'groupIndex' | 'output'>[];
  /** Resolves every destination to the physical buffer used by the submitted encoding. */
  resolveBuffer: (handle: GraphBufferHandle) => Buffer | undefined;
};

export type TileFeatureMergeResult = {
  /** One native GeoArrow MultiPolygon row per nonempty group with complete overlay geometry. */
  table: Table;
  /** Describes the normalized coordinates stored in the table. */
  spatialContext: TileFeatureMergePlan['spatialContext'];
  /** Attribution aligned with table rows. The plan also retains rows of withheld groups. */
  features: readonly Readonly<{
    groupIndex: number;
    identity: TileFeatureIdentity | null;
    sources: readonly TileFeatureSource[];
  }>[];
  /** Raw polygon counts and capacity flags in plan order, including withheld groups. */
  groups: readonly Readonly<{
    count: number;
    overflow: number;
    candidateOverflow: number;
    approximation: number;
  }>[];
  status: Readonly<{
    count: number;
    overflow: number;
    candidateOverflow: number;
    /** Number of admitted fragments without a cross-tile-stable identity, including withheld rows. */
    unresolvedCount: number;
    /** One when any group has snap movement or an oblique edge whose routing is unverified. */
    approximation: number;
    /** Certifies the supplied batch within its declared cores, under the documented grid policy. */
    complete: number;
  }>;
};

/**
 * Explicit result readback after submission. Reads per-group loss flags before geometry and
 * suppresses geometry from failed groups. A caller can retry those jobs with larger destinations.
 * Keep the submitted buffers stable for the duration of the readback.
 */
export async function materializeTileFeatureMerge(
  plan: TileFeatureMergePlan,
  options: MaterializeTileFeatureMergeOptions
): Promise<TileFeatureMergeResult> {
  const {id} = plan;
  const {merges, resolveBuffer} = options;
  const ordered = new Array<
    MaterializeTileFeatureMergeOptions['merges'][number]['output'] | undefined
  >(plan.groups.length);
  validateRequirement(
    id,
    merges.length === ordered.length,
    'merges length must equal the plan group count'
  );
  for (const merge of merges) {
    validateCapacity(id, 'merges groupIndex', merge.groupIndex, 0, ordered.length - 1);
    validateRequirement(
      id,
      merge.plan === plan,
      'merges must belong to the same tile feature merge plan'
    );
    validateRequirement(
      id,
      ordered[merge.groupIndex] === undefined,
      'merges must cover each groupIndex once'
    );
    ordered[merge.groupIndex] = merge.output;
  }
  const buffers = new Map<GraphBufferHandle, Buffer>();
  const rangesByBuffer = new Map<unknown, {begin: number; end: number; groupIndex: number}[]>();
  for (const [groupIndex, output] of ordered.entries()) {
    for (const view of getOverlayOutputViews(output!)) {
      const buffer = buffers.get(view.buffer) ?? resolveBuffer(view.buffer);
      validateRequirement(
        id,
        buffer !== undefined,
        `merges group ${groupIndex} output must resolve to its submitted buffer`
      );
      buffers.set(view.buffer, buffer);
      if (view.length === 0) continue;
      const begin = view.byteOffset;
      const end = begin + (view.length - 1) * view.byteStride + view.rowByteLength;
      validateMaximumCount(
        id,
        `merges group ${groupIndex} output range end`,
        end,
        buffer.byteLength
      );
      const handle = buffer.handle;
      const allocation = handle !== null && typeof handle === 'object' ? handle : buffer;
      const ranges = rangesByBuffer.get(allocation) ?? [];
      ranges.push({begin, end, groupIndex});
      rangesByBuffer.set(allocation, ranges);
    }
  }
  for (const ranges of rangesByBuffer.values()) {
    ranges.sort((first, second) => first.begin - second.begin);
    for (let index = 1; index < ranges.length; index++) {
      const previous = ranges[index - 1];
      const current = ranges[index];
      validateRequirement(
        id,
        current.begin >= previous.end,
        `merges groups ${previous.groupIndex} and ${current.groupIndex} output ranges must be disjoint in each submitted buffer`
      );
    }
  }

  const features: TileFeatureMergeResult['features'][number][] = [];
  const groups: TileFeatureMergeResult['groups'][number][] = [];
  const writers: GeoArrowGeometryWriter[] = [];
  let overflow = 0;
  let candidateOverflow = 0;
  let unresolvedCount = 0;
  let approximation = 0;
  let outputVertexCount = 0;

  function bufferFor(view: GraphDataView, name: string): Buffer {
    const buffer = buffers.get(view.buffer);
    validateRequirement(
      id,
      buffer !== undefined && (buffer.usage & (Buffer.COPY_SRC | Buffer.MAP_READ)) !== 0,
      `output.${name} must resolve to a buffer with COPY_SRC or MAP_READ usage`
    );
    return buffer;
  }

  function readWords(
    view: GraphDataView<'uint32'>,
    name: string,
    count: number
  ): Promise<Uint32Array> {
    validateMaximumCount(id, `output.${name} live length`, count, view.length);
    return readPackedBuffer(bufferFor(view, name), view.byteOffset, 'uint32', count);
  }

  async function readOffsets(
    view: GraphDataView<'uint32'>,
    name: string,
    liveCount: number,
    childCapacity: number
  ): Promise<Uint32Array> {
    const offsets = await readWords(view, name, liveCount + 1);
    validateRequirement(id, offsets[0] === 0, `output.${name} must start at zero`);
    validateMaximumCount(id, `output.${name} terminal`, offsets[liveCount], childCapacity);
    for (let row = 1; row <= liveCount; row++) {
      validateRequirement(
        id,
        offsets[row] > offsets[row - 1],
        `output.${name} must have a strictly increasing live prefix`
      );
    }
    return offsets;
  }

  for (let groupIndex = 0; groupIndex < ordered.length; groupIndex++) {
    const output = ordered[groupIndex]!;
    const geometry = output.geometry;
    const {identity, sources, approximation: groupApproximation} = plan.groups[groupIndex];
    if (identity === null) unresolvedCount++;
    approximation |= groupApproximation;
    // Read sequentially because status views can share one backing allocation.
    const [count] = await readWords(output.status.count, 'status.count', 1);
    const [groupOverflow] = await readWords(output.status.overflow, 'status.overflow', 1);
    const [groupCandidateOverflow] = await readWords(
      output.status.candidateOverflow,
      'status.candidateOverflow',
      1
    );
    groups.push({
      count,
      overflow: groupOverflow,
      candidateOverflow: groupCandidateOverflow,
      approximation: groupApproximation
    });
    if (groupOverflow) overflow = 1;
    if (groupCandidateOverflow) candidateOverflow = 1;
    if (groupOverflow || groupCandidateOverflow || count === 0) continue;

    const featureOffsets = await readOffsets(
      geometry.featureOffsets,
      'featureOffsets',
      count,
      geometry.polygonOffsets.length - 1
    );
    const polygonCount = featureOffsets[count];
    const polygonOffsets = await readOffsets(
      geometry.polygonOffsets,
      'polygonOffsets',
      polygonCount,
      geometry.ringOffsets.length - 1
    );
    const ringCount = polygonOffsets[polygonCount];
    const ringOffsets = await readOffsets(
      geometry.ringOffsets,
      'ringOffsets',
      ringCount,
      geometry.positions.length
    );
    const vertexCount = ringOffsets[ringCount];
    const positions = await readPackedBuffer(
      bufferFor(geometry.positions, 'positions'),
      geometry.positions.byteOffset,
      'float32',
      vertexCount * 2
    );
    const closedRingLengths = new Uint32Array(ringCount);
    for (let ring = 0; ring < ringCount; ring++) {
      const first = ringOffsets[ring];
      const last = ringOffsets[ring + 1] - 1;
      const closed =
        positions[first * 2] === positions[last * 2] &&
        positions[first * 2 + 1] === positions[last * 2 + 1];
      const length = last + 1 - first + Number(!closed);
      validateRequirement(
        id,
        length >= 4,
        'output.ringOffsets must describe rings of at least four positions including closure'
      );
      closedRingLengths[ring] = length;
      outputVertexCount += length;
    }
    validateMaximumCount(
      id,
      'output closed vertex count',
      outputVertexCount,
      MAXIMUM_ARROW_LIST_OFFSET
    );
    validateRequirement(
      id,
      positions.every(Number.isFinite),
      'output.positions live prefix must be finite'
    );
    writers.push(builder => {
      builder.beginMultiPolygon(polygonCount);
      for (let polygon = 0; polygon < polygonCount; polygon++) {
        const firstRing = polygonOffsets[polygon];
        const endRing = polygonOffsets[polygon + 1];
        builder.beginPolygon(endRing - firstRing);
        for (let ring = firstRing; ring < endRing; ring++) {
          const begin = ringOffsets[ring];
          const end = ringOffsets[ring + 1];
          builder.beginLinearRing(closedRingLengths[ring]);
          for (let vertex = begin; vertex < end; vertex++) {
            builder.writeCoordinate(positions[2 * vertex], positions[2 * vertex + 1]);
          }
          if (closedRingLengths[ring] > end - begin) {
            builder.writeCoordinate(positions[2 * begin], positions[2 * begin + 1]);
          }
        }
      }
    });
    features.push({groupIndex, identity, sources});
  }

  const status = {
    count: features.length,
    overflow,
    candidateOverflow,
    unresolvedCount,
    approximation,
    complete: Number(
      overflow === 0 && candidateOverflow === 0 && unresolvedCount === 0 && approximation === 0
    )
  };
  const encoding = 'geoarrow.multipolygon';
  const data = GeoArrowBuilder.makeGeometryData(
    GeoArrowBuilder.buildGeometryArray(writers, {
      encoding,
      dimension: 'xy',
      offsetType: 'int32'
    })
  );
  const fields = [
    new Field('geometry', data.type, true, new Map([['ARROW:extension:name', encoding]]))
  ];
  const schema = new Schema(
    fields,
    new Map([['luma-contributors:geometry-status', JSON.stringify(status)]])
  );
  const batch = new RecordBatch(
    schema,
    makeData({
      type: new Struct(fields),
      length: status.count,
      children: [data]
    })
  );
  return {
    table: new Table(schema, [batch]),
    spatialContext: plan.spatialContext,
    features,
    groups,
    status
  };
}
