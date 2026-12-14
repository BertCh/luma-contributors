// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPURasterBufferBand,
  GPURasterMetadata,
  GPURasterPixelBounds
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  captureTileSeamEvidence,
  type GPUTileSeamEvidence,
  validateSeamEvidenceModes
} from './tile-seam-evidence';
import {getTileSeamNodes} from './tile-seam-kernels';
import {
  getSeamSegments,
  type SeamSegment,
  type SeamTileLayout,
  validateDisjointSeamTiles
} from './tile-seam-layout';
import {
  DEFAULT_SEAM_ITERATIONS,
  getSeamCommandNodeEstimate,
  GPU_TILE_SEAM_NO_LABEL,
  GPU_TILE_SEAM_PARAMETER_LENGTH,
  MAXIMUM_SEAM_CELL_COUNT,
  MAXIMUM_SEAM_ITERATIONS,
  MAXIMUM_SEAM_PAIR_COUNT,
  MAXIMUM_SEAM_TILE_COUNT,
  SEAM_SOLVER_WORKGROUP_SIZE
} from './tile-seam-parameters';

const OPERATION = 'GPUTileSeamReconciliation';
const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'inputIncomplete'
] as const;

/** One tile's packed, halo-free core on the supplied global grid. */
export type GPUTileSeamReconciliationTile = {
  /** Half-open bounds [minimumColumn, minimumRow, maximumColumn, maximumRow]. */
  pixelBounds: GPURasterPixelBounds;
  /** Tile-local integer IDs. Zero is valid unless excluded by nodata or validity. */
  labels: GPURasterBufferBand<'uint32'>;
  /** The same native integer class format must be used on every tile. */
  classes: GPURasterBufferBand<'uint32' | 'sint32'>;
  /** Optional packed per-frame nodata settings that override both bands' nodata metadata. */
  parameters?: GraphDataView<'uint32'>;
  /** Optional certificate that the input labels describe the tile's whole partition. */
  inputComplete?: GPUStatusScalar;
  /** Optional explicit border evidence. Supply one common mode for all tiles or omit it everywhere. */
  seamEvidence?: GPUTileSeamEvidence;
};

/** Caller-owned planes with the same bounds and row order as the corresponding input tile. */
export type GPUTileSeamReconciliationTileOutput = {
  /** Global zero-based row-major minimum cell ID, or GPU_TILE_SEAM_NO_LABEL. */
  labels: GraphDataView<'uint32'>;
  /** One for every retained cell, including in a published partial partition. */
  validity: GraphDataView<'uint32'>;
};

/** Caller-owned packed one-row uint32 status destinations. */
export type GPUTileSeamReconciliationStatus = Required<
  GPUIterationStatusPort & GPUCompletenessStatusPort
> & {
  /** One when any supplied tile certificate was zero on this submission. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUTileSeamReconciliationOutput = {
  tiles: readonly GPUTileSeamReconciliationTileOutput[];
  /** Complete certifies the exact reconciliation of the supplied tile partitions and evidence. */
  status: GPUTileSeamReconciliationStatus;
};

export type GPUTileSeamReconciliationProps = {
  id?: string;
  grid: GPURasterMetadata;
  tiles: readonly GPUTileSeamReconciliationTile[];
  connectivity?: 4 | 8;
  /** Local region identity. Border eligibility always requires equal classes. */
  localRegionKey?: 'label-and-class' | 'label';
  /** Seam union round budget, 1–1024. Defaults to 32. */
  maximumIterations?: number;
  output: GPUTileSeamReconciliationOutput;
};

type SeamInputBand = {
  values: GraphDataView<'uint32' | 'sint32'>;
  validity?: GraphDataView<'uint32'>;
  noDataValue?: number;
};

export type PlannedSeamTile = SeamTileLayout & {
  labels: SeamInputBand;
  classes: SeamInputBand;
  parameters?: GraphDataView<'uint32'>;
  inputComplete?: GPUStatusScalar;
  seamEvidence?: GPUTileSeamEvidence;
  output: GPUTileSeamReconciliationTileOutput;
};

/**
 * Joins tile-local labels at same-class raster borders and publishes minimum global cell IDs.
 *
 * Per-frame: label, class, validity, nodata parameters, evidence and certificate view contents.
 * Compile-time: ID, grid and tile bounds, band formats, fallback nodata metadata, connectivity,
 * localRegionKey, iteration budget and port shapes.
 * Tile cores must be disjoint and in bounds. Gaps remain uncovered. Pixel rows follow the given
 * grid's affine order. Both bands use identity calibration. Unsigned 0xffffffff and invalid
 * samples are excluded. Signed class -1 is valid unless explicitly excluded.
 * With seamEvidence, an equal-class border also needs an approved neighbour edge or matching
 * nonmissing watershed keys. Without evidence the existing equal-class neighbour rule applies.
 *
 * Local regions use (tile, label, class) by default. Use `localRegionKey: 'label'` when each label
 * already identifies one connected region that can contain different classes. On exhaustion each
 * published group is connected by a subset of actual seams between local regions. Exact agreement with untiled
 * connected components requires local partitions computed with the same classes, connectivity
 * and eligibility rules.
 * On exhaustion the current partition is published with converged=0 and iterationLimitReached=1.
 * A supplied zero certificate clears complete and sets inputIncomplete, independently of solver
 * convergence. Complete refers to the covered tiles under the caller's local-partition contract.
 */
export class GPUTileSeamReconciliation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly gridWidth: number;
  private readonly tiles: readonly PlannedSeamTile[];
  private readonly seams: readonly SeamSegment[];
  private readonly status: GPUTileSeamReconciliationStatus;
  private readonly maximumIterations: number;
  private readonly localRegionKey: NonNullable<GPUTileSeamReconciliationProps['localRegionKey']>;
  private readonly cellCount: number;
  private readonly pairCount: number;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(props: GPUTileSeamReconciliationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'tiles',
      'connectivity',
      'localRegionKey',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? 'tile-seam-reconciliation';
    const connectivity = captured.connectivity ?? 4;
    const localRegionKey = captured.localRegionKey ?? 'label-and-class';
    const maximumIterations = captured.maximumIterations ?? DEFAULT_SEAM_ITERATIONS;
    validateRequirement(
      id,
      connectivity === 4 || connectivity === 8,
      'connectivity must be 4 or 8'
    );
    validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_SEAM_ITERATIONS);
    validateRequirement(
      id,
      localRegionKey === 'label-and-class' || localRegionKey === 'label',
      'localRegionKey must be label-and-class or label'
    );
    validateRequirement(
      id,
      captured.grid != null,
      'grid must include dimensions and a six-value affine'
    );
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine),
      'grid affine must be six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    validateRasterGrid(id, grid);
    validateRequirement(id, Array.isArray(captured.tiles), 'tiles must be an array of tile cores');
    const tiles = [...captured.tiles];
    validateCapacity(id, 'tiles.length', tiles.length, 1, MAXIMUM_SEAM_TILE_COUNT);
    validateRequirement(id, captured.output != null, 'output must contain tiles and status');
    const output = captureConstructionFields(captured.output, ['tiles', 'status']);
    validateRequirement(
      id,
      Array.isArray(output.tiles),
      'output.tiles must be an array of tile destinations'
    );
    const destinations = [...output.tiles];
    validateCapacity(id, 'output.tiles.length', destinations.length, tiles.length, tiles.length);
    validateRequirement(
      id,
      output.status != null,
      'output.status must contain one-row uint32 views'
    );
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);

    let cellCount = 0;
    let classFormat: 'uint32' | 'sint32' | undefined;
    const inputs: Record<string, GraphDataView | undefined> = {};
    const outputs: Record<string, GraphDataView> = {};
    for (const field of STATUS_FIELDS) {
      const path = `output.status.${field}`;
      validateSeamView(id, path, status[field], ['uint32'], 1);
      outputs[path] = status[field];
    }
    const plannedTiles = tiles.map((tile, tileIndex): PlannedSeamTile => {
      const path = `tiles[${tileIndex}]`;
      validateRequirement(
        id,
        tile != null && typeof tile === 'object',
        `${path} must describe a raster tile core`
      );
      const tileFields = captureConstructionFields(tile, [
        'pixelBounds',
        'labels',
        'classes',
        'parameters',
        'inputComplete',
        'seamEvidence'
      ]);
      const pixelBounds = captureTileBounds(id, path, tileFields.pixelBounds, grid);
      const width = pixelBounds[2] - pixelBounds[0];
      const height = pixelBounds[3] - pixelBounds[1];
      const length = width * height;
      const cellOffset = cellCount;
      cellCount += length;
      validateMaximumCount(id, 'tiles cell count', cellCount, MAXIMUM_SEAM_CELL_COUNT);
      const labels = captureSeamBand(id, `${path}.labels`, tileFields.labels, ['uint32'], length);
      const classes = captureSeamBand(
        id,
        `${path}.classes`,
        tileFields.classes,
        classFormat ? [classFormat] : ['uint32', 'sint32'],
        length
      );
      classFormat = classes.values.format;
      const {inputComplete, parameters} = tileFields;
      if (parameters !== undefined) {
        validateSeamView(
          id,
          `${path}.parameters`,
          parameters,
          ['uint32'],
          GPU_TILE_SEAM_PARAMETER_LENGTH
        );
      }
      if (inputComplete !== undefined) {
        validateSeamView(id, `${path}.inputComplete`, inputComplete, ['uint32'], 1);
      }
      const seamEvidence =
        tileFields.seamEvidence === undefined
          ? undefined
          : captureTileSeamEvidence(id, `${path}.seamEvidence`, tileFields.seamEvidence, length);
      const destination = destinations[tileIndex];
      const outputPath = `output.tiles[${tileIndex}]`;
      validateRequirement(
        id,
        destination != null,
        `${outputPath} must contain labels and validity`
      );
      const tileOutput = captureConstructionFields(destination, ['labels', 'validity']);
      validateSeamView(id, `${outputPath}.labels`, tileOutput.labels, ['uint32'], length);
      validateSeamView(id, `${outputPath}.validity`, tileOutput.validity, ['uint32'], length);
      validateDisjointWritableViews(
        id,
        {
          [`${outputPath}.labels`]: tileOutput.labels,
          [`${outputPath}.validity`]: tileOutput.validity
        },
        {strictAlignedBindings: true}
      );

      inputs[`${path}.labels.storage.values`] = labels.values;
      inputs[`${path}.labels.validity`] = labels.validity;
      inputs[`${path}.classes.storage.values`] = classes.values;
      inputs[`${path}.classes.validity`] = classes.validity;
      inputs[`${path}.parameters`] = parameters;
      inputs[`${path}.inputComplete`] = inputComplete;
      inputs[`${path}.seamEvidence.values`] = seamEvidence?.values;
      outputs[`${outputPath}.labels`] = tileOutput.labels;
      outputs[`${outputPath}.validity`] = tileOutput.validity;
      return {
        tileIndex,
        width,
        height,
        pixelBounds,
        cellOffset,
        labels,
        classes,
        parameters,
        inputComplete,
        seamEvidence,
        output: tileOutput
      };
    });

    validateSeamEvidenceModes(id, plannedTiles);
    validateDisjointSeamTiles(id, plannedTiles);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {
        'output.status.converged': status.converged,
        'output.status.iterationLimitReached': status.iterationLimitReached,
        'output.status.complete': status.complete,
        'output.status.inputIncomplete': status.inputIncomplete
      },
      {strictAlignedBindings: true}
    );

    const seams = getSeamSegments(plannedTiles, connectivity);
    const pairCount = seams.reduce((count, seam) => count + seam.length, 0);
    validateMaximumCount(id, 'tiles seam pair count', pairCount, MAXIMUM_SEAM_PAIR_COUNT);
    this.estimatedCommandNodeCount = getSeamCommandNodeEstimate(
      cellCount,
      tiles.length,
      plannedTiles.filter(tile => tile.inputComplete).length,
      seams.length,
      maximumIterations
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.gridWidth = grid.width;
    this.tiles = plannedTiles;
    this.seams = seams;
    this.status = status;
    this.maximumIterations = maximumIterations;
    this.localRegionKey = localRegionKey;
    this.cellCount = cellCount;
    this.pairCount = pairCount;
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
  }

  /** Declares graph-owned scratch and caller-owned outputs without submission or readback. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, cellCount, pairCount} = this;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
    validateRasterStorageBindings(graph, id, this.views, {
      'tile cell plane': cellCount * 4,
      'seam candidate pairs': pairCount * 8,
      // One three-word indirect command for each of the pair and cell dispatches.
      'iteration dispatch gate': pairCount > 0 ? 24 : 0
    });
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      8,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    for (const [shape, invocationCount] of [
      ['cells', cellCount],
      ['pairs', pairCount]
    ] as const) {
      if (invocationCount > 0) {
        preflightWGSLKernelNode(graph, {
          id: `${id}-${shape}-shape`,
          operation: OPERATION,
          bindings: [],
          invocationCount,
          workgroupSize: SEAM_SOLVER_WORKGROUP_SIZE
        });
      }
    }
    return getTileSeamNodes(graph, {
      id,
      operation: OPERATION,
      gridWidth: this.gridWidth,
      tiles: this.tiles,
      seams: this.seams,
      status: this.status,
      maximumIterations: this.maximumIterations,
      localRegionKey: this.localRegionKey,
      cellCount,
      pairCount
    });
  }
}

function validateSeamView(
  id: string,
  path: string,
  view: GraphDataView,
  formats: readonly ('uint32' | 'sint32')[],
  length: number
): void {
  validateSinglePackedView(view, formats, {id, contributor: OPERATION}, path);
  validateViewLength(id, path, view, length);
}

/** Captures one half-open tile rectangle within the global grid. @internal */
export function captureTileBounds(
  id: string,
  path: string,
  source: GPURasterPixelBounds,
  grid: GPURasterMetadata
): GPURasterPixelBounds {
  validateRequirement(
    id,
    Array.isArray(source) && source.length === 4,
    `${path}.pixelBounds must contain four integer coordinates`
  );
  const [minimumColumn, minimumRow, maximumColumn, maximumRow] = source;
  validateCapacity(id, `${path}.pixelBounds minimumColumn`, minimumColumn, 0, grid.width - 1);
  validateCapacity(id, `${path}.pixelBounds minimumRow`, minimumRow, 0, grid.height - 1);
  validateCapacity(
    id,
    `${path}.pixelBounds maximumColumn`,
    maximumColumn,
    minimumColumn + 1,
    grid.width
  );
  validateCapacity(id, `${path}.pixelBounds maximumRow`, maximumRow, minimumRow + 1, grid.height);
  return [minimumColumn, minimumRow, maximumColumn, maximumRow];
}

function captureSeamBand(
  id: string,
  path: string,
  band: GPURasterBufferBand<'uint32' | 'sint32'>,
  formats: readonly ('uint32' | 'sint32')[],
  length: number
): SeamInputBand {
  validateRequirement(id, band != null, `${path} must be a buffer-backed raster band`);
  const {format, storage, validity, noDataValue, scale, offset} = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    formats.includes(format),
    `${path}.format must be ${formats.join(' or ')}`
  );
  validateRequirement(id, storage?.kind === 'buffer', `${path}.storage.kind must be buffer`);
  validateRequirement(
    id,
    (scale ?? 1) === 1 && (offset ?? 0) === 0,
    `${path}.scale and offset must be identity (1 and 0)`
  );
  if (noDataValue !== undefined) {
    const signed = format === 'sint32';
    validateCapacity(
      id,
      `${path}.noDataValue`,
      noDataValue,
      signed ? -0x80000000 : 0,
      signed ? 0x7fffffff : GPU_TILE_SEAM_NO_LABEL
    );
  }
  const {values} = captureConstructionFields(storage, ['values']);
  validateSeamView(id, `${path}.storage.values`, values, [format], length);
  if (validity !== undefined)
    validateSeamView(id, `${path}.validity`, validity, ['uint32'], length);
  return {values, validity, noDataValue};
}
