// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPURasterTileCache,
  GPURasterTileReader,
  type GPURasterTileLease,
  type GPURasterTileSourceMetadata
} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  createGraphChunkGroupKernelNode,
  GRAPH_CHUNK_GROUP_EXTRA_PARAMETER_OFFSET,
  validateGraphChunkGroupKernelSupport
} from '../../analysis-core/kernels/graph-chunk-groups';
import {
  getTypedArrayName,
  importGraphBuffer,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  captureGridTuple,
  DATUM_MAXIMUM_SAMPLE_COUNT,
  validateDatumGridCoordinates,
  validateDatumGridTileExtent,
  type GPUDatumGrid,
  type GPUDatumGridTransformProps
} from './gpu-datum-grid-transform';

// One coverage test per descriptor in datum WGSL and at most one packing dispatch per resident tile.
const MAXIMUM_DATUM_GRID_TILE_COUNT = 512;
const DATUM_TILE_COMPONENT_COUNT = 3;
const DATUM_TILE_WORDS_PER_SAMPLE = DATUM_TILE_COMPONENT_COUNT + 1;
const DATUM_TILE_BYTES_PER_SAMPLE = DATUM_TILE_WORDS_PER_SAMPLE * Uint32Array.BYTES_PER_ELEMENT;
// The word index covers both XYZ data and the trailing mask in a single storage binding.
const MAXIMUM_DATUM_TILE_PACKED_SAMPLE_COUNT = Math.floor(0xffffffff / DATUM_TILE_WORDS_PER_SAMPLE);

export type GPUDatumGridTile = Readonly<
  Pick<GPUDatumGrid, 'width' | 'height' | 'origin' | 'spacing'> & {
    /** Decimal year of the base shifts. Presence declares a co-registered velocity plane. */
    referenceEpoch?: number;
  }
>;

type DatumGridTilePlane = Readonly<{
  /** XYZ per lattice node in row-major order. */
  samples: Float32Array;
  /** Zero excludes the corresponding node. */
  mask: Uint32Array;
}>;

export type GPUDatumGridTilePayload = DatumGridTilePlane & {
  /** Degrees, degrees and meters per decimal year, on the base shift lattice. */
  velocity?: DatumGridTilePlane;
};

export type GPUDatumGridTileCacheProps = {
  id?: string;
  device: Device;
  /** Global priority order. Adjacent tiles must each carry the nodes of their boundary cells. */
  grids: readonly GPUDatumGridTile[];
  maximumResidentTiles: number;
  /** Separate CPU and GPU budgets, each measured in bytes of packed decoded tile data. */
  maximumResidentBytes: number;
  /** Application-owned decoder. Each index has immutable contents for this cache's lifetime. */
  readTile: (tileIndex: number, signal: AbortSignal) => Promise<GPUDatumGridTilePayload>;
};

type DatumGridTileRecord = GPUDatumGridTile & {sampleCount: number; packedSampleCount: number};

export type GPUDatumGridPageSet = {
  /** Imports a pinned working set and declares its packing passes before the transform is added. */
  importToGraph<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    id?: string
  ): Pick<GPUDatumGridTransformProps, 'grids' | 'samples' | 'mask'>;
  /** Releases imports after all encodings have completed, or when no encoding will use them. */
  release(): void;
  /** Keeps every page pinned until a caller-owned post-submission fence settles. */
  releaseAfter(fence: Promise<void>): Promise<void>;
};

/**
 * Bounded LRU for caller-decoded datum tiles. The published raster cache owns each packed upload
 * and its lifetime. A graph can use one packed page in place or combine several into transient
 * samples and mask. Keep the page set pinned for every encoding and until its submission settles.
 */
export class GPUDatumGridTileCache {
  readonly id: string;
  readonly maximumResidentTiles: number;
  readonly maximumResidentBytes: number;
  private readonly cache: GPURasterTileCache;
  private readonly tiles: readonly DatumGridTileRecord[];
  private destroyed = false;

  constructor(props: GPUDatumGridTileCacheProps) {
    const {
      id = 'datum-grid-transform',
      device,
      grids,
      maximumResidentTiles,
      maximumResidentBytes,
      readTile
    } = captureConstructionFields(props, [
      'id',
      'device',
      'grids',
      'maximumResidentTiles',
      'maximumResidentBytes',
      'readTile'
    ]);
    this.id = id;
    validateCapacity(id, 'grids.length', grids.length, 1, MAXIMUM_DATUM_GRID_TILE_COUNT);
    validateCapacity(
      id,
      'maximumResidentTiles',
      maximumResidentTiles,
      1,
      MAXIMUM_DATUM_GRID_TILE_COUNT
    );
    validateCapacity(id, 'maximumResidentBytes', maximumResidentBytes, 1, Number.MAX_SAFE_INTEGER);
    validateRequirement(
      id,
      typeof readTile === 'function',
      'readTile must be a tile decoder function'
    );
    this.maximumResidentTiles = maximumResidentTiles;
    this.maximumResidentBytes = maximumResidentBytes;
    validateCommandNodeBudget(id, maximumResidentTiles);
    this.tiles = Array.from(grids, (grid, tileIndex) => {
      const name = `grids[${tileIndex}]`;
      const fields = captureConstructionFields(grid, [
        'width',
        'height',
        'origin',
        'spacing',
        'referenceEpoch'
      ]);
      const tile = {
        ...fields,
        origin: captureGridTuple(id, `${name}.origin`, fields.origin),
        spacing: captureGridTuple(id, `${name}.spacing`, fields.spacing)
      };
      validateCapacity(id, `${name}.width`, tile.width, 2, DATUM_MAXIMUM_SAMPLE_COUNT);
      validateCapacity(id, `${name}.height`, tile.height, 2, DATUM_MAXIMUM_SAMPLE_COUNT);
      validateDatumGridCoordinates(id, name, tile);
      validateDatumGridTileExtent(id, name, tile);
      if (tile.referenceEpoch !== undefined) {
        validateFiniteNumber(id, `${name}.referenceEpoch`, tile.referenceEpoch);
      }
      const sampleCount = tile.width * tile.height;
      const packedSampleCount = sampleCount * (tile.referenceEpoch === undefined ? 1 : 2);
      validateCapacity(
        id,
        `${name} packed sample count`,
        packedSampleCount,
        4,
        MAXIMUM_DATUM_TILE_PACKED_SAMPLE_COUNT
      );
      const byteLength = packedSampleCount * DATUM_TILE_BYTES_PER_SAMPLE;
      validateCapacity(
        id,
        `${name} tile byteLength`,
        byteLength,
        1,
        Math.min(maximumResidentBytes, device.limits.maxBufferSize)
      );
      validateGPUStorageBindingByteLength(
        device,
        id,
        `${name} tile`,
        byteLength,
        'use smaller grid tiles'
      );
      return {...tile, sampleCount, packedSampleCount};
    });
    const tiles = this.tiles;
    // Each virtual strip is an opaque scalar word store, not the datum tile's geographic lattice.
    // Clipping the request to its actual word count avoids padding smaller tiles in the cache.
    const width = Math.max(
      ...tiles.map(tile => tile.packedSampleCount * DATUM_TILE_WORDS_PER_SAMPLE)
    );
    const height = tiles.length;
    const band = {id: 'datum-words', format: 'uint32'} as const;
    const metadata: GPURasterTileSourceMetadata = {
      id,
      width,
      height,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'point',
      bands: [band],
      levels: [{level: 0, width, height, tileWidth: width, tileHeight: 1, downsample: [1, 1]}]
    };
    this.cache = new GPURasterTileCache({
      device,
      maxTiles: maximumResidentTiles,
      maxCpuBytes: maximumResidentBytes,
      maxGpuBytes: maximumResidentBytes,
      maxGraphs: 1,
      reader: new GPURasterTileReader({
        metadata,
        async readTile(request, signal) {
          const tileIndex = request.row ?? 0;
          const bounds = request.pixelBounds!;
          const decoded = await readTile(tileIndex, signal);
          signal.throwIfAborted();
          const values = packDatumGridTile(id, tileIndex, tiles[tileIndex], decoded);
          return {
            level: 0,
            column: 0,
            row: tileIndex,
            pixelBounds: bounds,
            levelZeroBounds: bounds,
            metadata: {
              width: values.length,
              height: 1,
              affine: [1, 0, 0, 0, 1, tileIndex],
              pixelInterpretation: 'point',
              level: 0,
              levelZeroOrigin: [0, tileIndex]
            },
            bands: [{...band, values}]
          };
        }
      })
    });
  }

  get stats() {
    return this.cache.stats;
  }

  /** Acquires one fixed working set. Request order updates LRU; it never changes grid priority. */
  async acquireTiles(
    tileIndices: readonly number[],
    signal?: AbortSignal
  ): Promise<GPUDatumGridPageSet> {
    const indices = [...tileIndices];
    validateRequirement(this.id, !this.destroyed, 'tile cache must be active');
    validateCapacity(this.id, 'tileIndices.length', indices.length, 0, this.maximumResidentTiles);
    validateRequirement(
      this.id,
      new Set(indices).size === indices.length,
      'tileIndices must be unique'
    );
    let packedSampleCount = 0;
    for (const [index, tileIndex] of indices.entries()) {
      validateCapacity(this.id, `tileIndices[${index}]`, tileIndex, 0, this.tiles.length - 1);
      packedSampleCount += this.tiles[tileIndex].packedSampleCount;
    }
    validateCapacity(
      this.id,
      'working set packed sample count',
      packedSampleCount,
      0,
      DATUM_MAXIMUM_SAMPLE_COUNT
    );
    validateCapacity(
      this.id,
      'working set byteLength',
      packedSampleCount * DATUM_TILE_BYTES_PER_SAMPLE,
      0,
      this.maximumResidentBytes
    );
    for (const [name, components] of [
      ['samples', DATUM_TILE_COMPONENT_COUNT],
      ['mask', 1]
    ] as const) {
      const byteLength =
        Math.max(packedSampleCount, 1) * components * Uint32Array.BYTES_PER_ELEMENT;
      validateCapacity(
        this.id,
        `working set ${name} byteLength`,
        byteLength,
        1,
        this.cache.device.limits.maxBufferSize
      );
      validateGPUStorageBindingByteLength(
        this.cache.device,
        this.id,
        `working set ${name}`,
        byteLength,
        'acquire fewer grid tiles for this batch'
      );
    }
    signal?.throwIfAborted();
    const leases = new Map<number, GPURasterTileLease>();
    try {
      for (const tileIndex of indices) {
        const wordCount = this.tiles[tileIndex].packedSampleCount * DATUM_TILE_WORDS_PER_SAMPLE;
        const lease = await this.cache.acquire(
          {
            level: 0,
            column: 0,
            row: tileIndex,
            pixelBounds: [0, tileIndex, wordCount, tileIndex + 1]
          },
          signal
        );
        leases.set(tileIndex, lease);
      }
      signal?.throwIfAborted();
      validateRequirement(this.id, !this.destroyed, 'tile cache must be active');
    } catch (error) {
      for (const lease of leases.values()) lease.release();
      throw error;
    }
    let active = true;
    let releasePromise: Promise<void> | undefined;
    return {
      importToGraph: (graph, id = `${this.id}-pages`) => {
        validateRequirement(id, active, 'page set must be pinned');
        validateRequirement(
          id,
          graph.device === this.cache.device,
          'graph must use the tile cache device'
        );
        return this.importPages(graph, id, leases, packedSampleCount);
      },
      release: () => {
        if (!active) return;
        active = false;
        for (const lease of leases.values()) lease.release();
        leases.clear();
      },
      releaseAfter: fence => {
        if (releasePromise) return releasePromise;
        if (!active) return Promise.resolve();
        active = false;
        releasePromise = Promise.all([
          fence,
          ...Array.from(leases.values(), lease => lease.releaseAfter(fence))
        ])
          .then(() => undefined)
          .finally(() => leases.clear());
        return releasePromise;
      }
    };
  }

  /** Cancels pending decodes and retires the cache; active page sets still own their pins. */
  destroy(): void {
    this.destroyed = true;
    this.cache.destroy();
  }

  private importPages<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    id: string,
    leases: ReadonlyMap<number, GPURasterTileLease>,
    packedSampleCount: number
  ): Pick<GPUDatumGridTransformProps, 'grids' | 'samples' | 'mask'> {
    if (leases.size > 1) validateGraphChunkGroupKernelSupport(graph, id, 3, 256);
    let nextSampleOffset = 0;
    const grids: GPUDatumGrid[] = this.tiles.map((tile, tileIndex) => {
      const resident = leases.has(tileIndex);
      const sampleOffset = resident ? nextSampleOffset : 0;
      if (resident) nextSampleOffset += tile.packedSampleCount;
      return {
        width: tile.width,
        height: tile.height,
        origin: tile.origin,
        spacing: tile.spacing,
        sampleOffset,
        resident,
        velocity:
          tile.referenceEpoch === undefined
            ? undefined
            : {
                sampleOffset: resident ? sampleOffset + tile.sampleCount : 0,
                referenceEpoch: tile.referenceEpoch
              }
      };
    });
    if (leases.size === 0) {
      // The transform still binds the two views while all descriptors report missing or no coverage.
      const {parameters, nodes} = createSpatialStatisticsParameterNodes(
        graph,
        `${id}-empty`,
        new Uint32Array(4)
      );
      for (const node of nodes) graph.add(node);
      return {
        grids,
        samples: graph.createDataView(parameters.buffer, {format: 'float32x3', length: 1}),
        mask: graph.createDataView(parameters.buffer, {format: 'uint32', length: 1, byteOffset: 12})
      };
    }
    if (leases.size === 1) {
      const lease = leases.values().next().value!;
      const samples = importGraphBuffer(
        graph,
        `${id}-source`,
        lease.bands[0].buffer,
        'float32x3',
        packedSampleCount
      );
      return {
        grids,
        samples,
        mask: graph.createDataView(samples.buffer, {
          format: 'uint32',
          length: packedSampleCount,
          byteOffset: packedSampleCount * DATUM_TILE_COMPONENT_COUNT * Uint32Array.BYTES_PER_ELEMENT
        })
      };
    }
    const samples = createTransientView(graph, `${id}-samples`, 'float32x3', packedSampleCount);
    const mask = createTransientView(
      graph,
      `${id}-mask`,
      'uint32',
      packedSampleCount,
      Buffer.STORAGE
    );
    for (const [tileIndex, lease] of leases) {
      const nodeId = `${id}-pack-${tileIndex}`;
      const tileSampleCount = this.tiles[tileIndex].packedSampleCount;
      const words = importGraphBuffer(graph, `${nodeId}-source`, lease.bands[0].buffer, 'uint32');
      graph.add(
        createGraphChunkGroupKernelNode(graph, {
          id: nodeId,
          operation: 'GPUDatumGridTransform',
          variant: 'pack-tile',
          pipelineId: 'datum-grid-pack-tile',
          workgroupSize: 256,
          invocationCount: tileSampleCount,
          parameterValues: [grids[tileIndex].sampleOffset],
          bindings: [
            {name: 'words', view: words, type: 'u32', access: 'read'},
            {name: 'samples', view: samples, type: 'u32', access: 'read_write'},
            {name: 'validity', view: mask, type: 'u32', access: 'read_write'}
          ],
          body: `let sampleCount = getChunkParameter(1u);
let destination = getChunkParameter(${GRAPH_CHUNK_GROUP_EXTRA_PARAMETER_OFFSET}u) + index;
let sourceWord = wordsOffset + index * 3u;
let destinationWord = samplesOffset + destination * 3u;
samples[destinationWord] = words[sourceWord];
samples[destinationWord + 1u] = words[sourceWord + 1u];
samples[destinationWord + 2u] = words[sourceWord + 2u];
validity[validityOffset + destination] = words[wordsOffset + sampleCount * 3u + index];`
        })
      );
    }
    return {grids, samples, mask};
  }
}

function packDatumGridTile(
  id: string,
  tileIndex: number,
  tile: DatumGridTileRecord,
  decoded: GPUDatumGridTilePayload
): Uint32Array {
  const name = `readTile(${tileIndex})`;
  const {samples, mask, velocity} = decoded;
  validateRequirement(
    id,
    Boolean(velocity) === (tile.referenceEpoch !== undefined),
    `${name} velocity must be supplied exactly when the grid declares referenceEpoch`
  );
  const words = new Uint32Array(tile.packedSampleCount * DATUM_TILE_WORDS_PER_SAMPLE);
  for (const [planeIndex, plane] of [{samples, mask}, ...(velocity ? [velocity] : [])].entries()) {
    const planeName = planeIndex === 0 ? name : `${name}.velocity`;
    const componentCount = tile.sampleCount * DATUM_TILE_COMPONENT_COUNT;
    validateRequirement(
      id,
      getTypedArrayName(plane.samples) === 'Float32Array' &&
        plane.samples.length === componentCount,
      `${planeName}.samples must be a Float32Array of length ${componentCount}`
    );
    validateRequirement(
      id,
      getTypedArrayName(plane.mask) === 'Uint32Array' && plane.mask.length === tile.sampleCount,
      `${planeName}.mask must be a Uint32Array of length ${tile.sampleCount}`
    );
    words.set(
      new Uint32Array(plane.samples.buffer, plane.samples.byteOffset, componentCount),
      planeIndex * componentCount
    );
    words.set(
      plane.mask,
      tile.packedSampleCount * DATUM_TILE_COMPONENT_COUNT + planeIndex * tile.sampleCount
    );
  }
  return words;
}
