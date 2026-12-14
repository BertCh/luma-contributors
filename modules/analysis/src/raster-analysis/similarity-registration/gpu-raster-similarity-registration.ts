// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeGPUFFT2DStats} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUApproximationStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateOption,
  validatePowerOfTwo,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {
  validateRasterRegistrationFFT,
  validateRasterStorageBindings
} from '../remote-sensing/raster-binding-validation';
import {
  MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION,
  MAXIMUM_SIMILARITY_REGISTRATION_PYRAMID_LEVELS,
  MAXIMUM_SIMILARITY_REGISTRATION_TILE_COUNT,
  MINIMUM_SIMILARITY_REGISTRATION_DIMENSION,
  MINIMUM_SIMILARITY_REGISTRATION_TILE_DIMENSION,
  SIMILARITY_ANGULAR_BINS,
  SIMILARITY_RADIAL_BINS,
  SIMILARITY_REGISTRATION_OPERATION,
  SIMILARITY_REGISTRATION_PARAMETER_COUNT
} from './similarity-registration-parameters';
import {createSimilarityRegistrationNodes} from './similarity-registration-nodes';
import {
  REGISTRATION_PYRAMID_PAIR_NODE_COUNT,
  REGISTRATION_PYRAMID_RADIUS
} from './registration-pyramid-nodes';
import {SIMILARITY_REFINEMENT_WORD_COUNT} from './similarity-pyramid-refinement-kernels';
import {SIMILARITY_LEVEL_REFINEMENT_NODE_COUNT} from './similarity-pyramid-refinement-nodes';
import {
  PERIODIC_SHIFT_CANDIDATE_COUNT,
  getGaussianShiftCandidateShape
} from './similarity-shift-resolution';

const LEGACY_STATUS_FIELDS = ['approximation', 'unresolvedCount'] as const;
const PYRAMID_STATUS_FIELDS = ['converged', 'iterationLimitReached'] as const;
const STATUS_FIELDS = [...LEGACY_STATUS_FIELDS, ...PYRAMID_STATUS_FIELDS] as const;
const MAXIMUM_FLOAT32 = 3.4028234663852886e38;
// Each contiguous GPUReduction over at most 512² columns adds at most three 256-way levels
// and one finalize pass. Raster phase correlation adds at most 24 non-FFT nodes per call.
const REDUCTION_NODE_ALLOWANCE = 4;
const PHASE_NON_FFT_NODE_ALLOWANCE = 24;
// Each equivalent shift measures and reduces four fields, computes fallback moments, and scores.
const SHIFT_CANDIDATE_NODE_ALLOWANCE = 4 + 4 * REDUCTION_NODE_ALLOWANCE;
const SHIFT_RESOLUTION_NODE_ALLOWANCE =
  1 + PERIODIC_SHIFT_CANDIDATE_COUNT * SHIFT_CANDIDATE_NODE_ALLOWANCE;

export type GPURasterSimilarityRegistrationTile = {
  /** Unique caller-assigned name. Output rows follow the supplied tile order. */
  id: string;
  column: number;
  row: number;
  width: number;
  height: number;
};

export type GPURasterSimilarityRegistrationOutput = {
  /** One row (scale, clockwise radians in row-down pixels, column shift, row shift). */
  transform: GraphDataView<'float32x4'>;
  /** Six coefficients in GPURasterMetadata.affine order, mapping moving pixels into reference world. */
  affine: GraphDataView<'float32'>;
  /** Accepted full-resolution spatial phase peak, clamped to [0, 1]. */
  confidence: GraphDataView<'float32'>;
  /** One for a usable estimate with a nonsingular float32 affine. Zero writes NaN to the global floats. */
  validity: GraphDataView<'uint32'>;
  tiles: {
    /** Additional (column, row) displacement to apply after the global transform, in reference pixels. */
    displacement: GraphDataView<'float32x2'>;
    /** Refined phase peak in [0, 1] for an accepted tile displacement. */
    confidence: GraphDataView<'float32'>;
    /** Paired calibrated absolute error divided by paired absolute intensity, in [0, 1]. */
    residualError: GraphDataView<'float32'>;
    /** Paired-valid cell count after the local displacement, within the named tile. */
    overlap: GraphDataView<'uint32'>;
    /** Zero means displacement, confidence and residualError are NaN. */
    validity: GraphDataView<'uint32'>;
  };
  status: Required<
    Pick<
      GPUApproximationStatusPort & GPUUncertaintyStatusPort,
      (typeof LEGACY_STATUS_FIELDS)[number]
    >
  > & {
    /** Required for the Gaussian route. One for a valid fit that converged at the finest level without exhausting any level. */
    converged?: GPUIterationStatusPort['converged'];
    /** Required for the Gaussian route. One for a valid fit that exhausted refinement at any level. */
    iterationLimitReached?: GPUIterationStatusPort['iterationLimitReached'];
  };
};

export type GPURasterSimilarityRegistrationProps = {
  id?: string;
  /** Common initial lattice. The affine maps the reference image to world coordinates. */
  grid: GPURasterMetadata;
  reference: GPURasterBufferBand<'float32'>;
  moving: GPURasterBufferBand<'float32'>;
  /** Bounds in reference pixel indices. Tiles may overlap, and their IDs must be unique. */
  tiles: readonly GPURasterSimilarityRegistrationTile[];
  /** Gaussian pyramid levels including the input grid. Omit or pass 1 for the established fit. Greater depths require both iteration status views. */
  maximumPyramidLevels?: number;
  /** Three per-frame words from getGPURasterSimilarityRegistrationParameterValues. */
  parameters?: GraphDataView<'float32'>;
  output: GPURasterSimilarityRegistrationOutput;
};

/**
 * Fourier–Mellin similarity registration of two calibrated single-band rasters. The fitted
 * similarity maps moving to reference about the raster center, then adds the published translation.
 * A pair of spatial phase tests distinguishes rotations separated by a half turn. A half-resolution
 * fit seeds full-resolution translation refinement on low-pass fields when the direct fit fails.
 * Setting maximumPyramidLevels above one starts at the coarsest Gaussian level and locally refines
 * translation, rotation and scale through the input grid. Translation is carried in input pixels.
 *
 * Compile-time: grid, maximumPyramidLevels, tile bounds and order, view layouts and band calibration metadata.
 * Per-frame: observations, band validity and the optional parameter view. This fit operates in
 * pixels. The reference affine converts the final map to world coordinates in the same CRS.
 */
export class GPURasterSimilarityRegistration implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterSimilarityRegistrationProps;

  constructor(inputProps: GPURasterSimilarityRegistrationProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'reference',
      'moving',
      'tiles',
      'maximumPyramidLevels',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? SIMILARITY_REGISTRATION_OPERATION;
    validateRequirement(
      id,
      Array.isArray(captured.grid?.affine),
      'grid.affine must have six finite values'
    );
    const grid = snapshotRasterGrid(captured.grid);
    const count = validateRasterGrid(id, grid);
    for (const name of ['width', 'height'] as const) {
      validatePowerOfTwo(
        id,
        `grid.${name}`,
        grid[name],
        MINIMUM_SIMILARITY_REGISTRATION_DIMENSION,
        MAXIMUM_SIMILARITY_REGISTRATION_DIMENSION
      );
    }
    const levelCount =
      captured.maximumPyramidLevels === undefined ? 1 : captured.maximumPyramidLevels;
    const maximumPyramidLevels = Math.min(
      MAXIMUM_SIMILARITY_REGISTRATION_PYRAMID_LEVELS,
      1 + Math.log2(Math.min(grid.width, grid.height) / MINIMUM_SIMILARITY_REGISTRATION_DIMENSION)
    );
    validateCapacity(id, 'maximumPyramidLevels', levelCount, 1, maximumPyramidLevels);
    validateOption(id, 'grid.pixelInterpretation', grid.pixelInterpretation, ['area', 'point']);
    const [columnX, rowX, , columnY, rowY] = grid.affine.map(Math.fround);
    validateRequirement(
      id,
      grid.affine.every(value => Number.isFinite(Math.fround(value))) &&
        columnX * rowY - rowX * columnY !== 0,
      'grid.affine must be finite in float32 with a nonsingular linear part'
    );

    const reference = captureBand(id, 'reference', captured.reference, count);
    const moving = captureBand(id, 'moving', captured.moving, count);
    validateRequirement(
      id,
      Array.isArray(captured.tiles),
      'tiles must be an array of named bounds'
    );
    validateCapacity(
      id,
      'tiles.length',
      captured.tiles.length,
      1,
      MAXIMUM_SIMILARITY_REGISTRATION_TILE_COUNT
    );
    const names = new Set<string>();
    const tiles = Array.from(captured.tiles, (inputTile, index) => {
      const path = `tiles[${index}]`;
      validateRequirement(
        id,
        inputTile !== null && typeof inputTile === 'object',
        `${path} must be a named tile`
      );
      const tile = captureConstructionFields(inputTile, ['id', 'column', 'row', 'width', 'height']);
      validateRequirement(
        id,
        typeof tile.id === 'string' && tile.id.trim().length > 0 && !names.has(tile.id),
        `${path}.id must be nonempty and unique`
      );
      names.add(tile.id);
      validatePowerOfTwo(
        id,
        `${path}.width`,
        tile.width,
        MINIMUM_SIMILARITY_REGISTRATION_TILE_DIMENSION,
        grid.width
      );
      validatePowerOfTwo(
        id,
        `${path}.height`,
        tile.height,
        MINIMUM_SIMILARITY_REGISTRATION_TILE_DIMENSION,
        grid.height
      );
      validateCapacity(id, `${path}.column`, tile.column, 0, grid.width - tile.width);
      validateCapacity(id, `${path}.row`, tile.row, 0, grid.height - tile.height);
      return tile;
    });

    validateRequirement(
      id,
      !!captured.output,
      'output must contain the global, tile and status views'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'transform',
      'affine',
      'confidence',
      'validity',
      'tiles',
      'status'
    ]);
    validateRequirement(
      id,
      !!outputFields.tiles,
      'output.tiles must contain the tile result views'
    );
    validateRequirement(
      id,
      !!outputFields.status,
      'output.status must contain approximation and unresolvedCount'
    );
    const output: GPURasterSimilarityRegistrationOutput = {
      ...outputFields,
      tiles: captureConstructionFields(outputFields.tiles, [
        'displacement',
        'confidence',
        'residualError',
        'overlap',
        'validity'
      ]),
      status:
        levelCount > 1
          ? captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS)
          : captureWritableStatusFields(id, outputFields.status, LEGACY_STATUS_FIELDS)
    };
    for (const [path, view, format, length] of [
      ['output.transform', output.transform, 'float32x4', 1],
      ['output.affine', output.affine, 'float32', 6],
      ['output.confidence', output.confidence, 'float32', 1],
      ['output.validity', output.validity, 'uint32', 1],
      ['output.tiles.displacement', output.tiles.displacement, 'float32x2', tiles.length],
      ['output.tiles.confidence', output.tiles.confidence, 'float32', tiles.length],
      ['output.tiles.residualError', output.tiles.residualError, 'float32', tiles.length],
      ['output.tiles.overlap', output.tiles.overlap, 'uint32', tiles.length],
      ['output.tiles.validity', output.tiles.validity, 'uint32', tiles.length],
      ['output.status.approximation', output.status.approximation, 'uint32', 1],
      ['output.status.unresolvedCount', output.status.unresolvedCount, 'uint32', 1]
    ] as const) {
      validatePackedLength(id, path, view, format, length);
    }
    const refinementOutputs: GraphDataView<'uint32'>[] = [];
    if (levelCount > 1) {
      for (const field of PYRAMID_STATUS_FIELDS) {
        const path = `output.status.${field}`;
        const view = output.status[field];
        validateRequirement(
          id,
          view !== undefined,
          `${path} must be a one-row uint32 view for the Gaussian pyramid`
        );
        validatePackedLength(id, path, view, 'uint32', 1);
        refinementOutputs.push(view);
      }
    }
    if (captured.parameters !== undefined) {
      validatePackedLength(
        id,
        'parameters',
        captured.parameters,
        'float32',
        SIMILARITY_REGISTRATION_PARAMETER_COUNT
      );
    }

    this.id = id;
    this.props = {...captured, grid, reference, moving, tiles, output};
    const {inputs, outputs} = getNamedViews(this.props);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateRasterWritableDispatches(
      id,
      Object.values(inputs).filter(view => view !== undefined),
      Object.values(outputs).filter(view => view !== undefined),
      [
        {
          inputs: [],
          outputs: [output.transform, output.affine, output.confidence, output.validity]
        },
        {inputs: [output.validity], outputs: [output.status.approximation]},
        {inputs: [output.validity], outputs: refinementOutputs},
        {
          inputs: [],
          outputs: [
            output.tiles.displacement,
            output.tiles.confidence,
            output.tiles.validity,
            output.tiles.overlap
          ]
        },
        {inputs: [output.tiles.validity], outputs: [output.tiles.residualError]},
        {inputs: [output.tiles.validity], outputs: [output.status.unresolvedCount]}
      ]
    );

    const [shiftColumns, shiftRows] = getGaussianShiftCandidateShape(grid.width, grid.height);
    const pyramidSearchAllowance = Array.from({length: levelCount}, (_, level) => {
      const spacing = 2 ** level;
      return getGlobalSearchNodeAllowance(grid.width / spacing, grid.height / spacing);
    }).reduce((total, level) => total + level, 0);
    const pyramidNodeAllowance =
      2 * (REDUCTION_NODE_ALLOWANCE + 1) +
      (levelCount - 1) * REGISTRATION_PYRAMID_PAIR_NODE_COUNT +
      pyramidSearchAllowance +
      levelCount * SIMILARITY_LEVEL_REFINEMENT_NODE_COUNT +
      4 +
      getPhaseNodeAllowance(grid.width, grid.height) +
      shiftColumns * shiftRows * SHIFT_CANDIDATE_NODE_ALLOWANCE;
    const legacyNodeAllowance =
      getGlobalSearchNodeAllowance(grid.width, grid.height) +
      getGlobalSearchNodeAllowance(grid.width / 2, grid.height / 2) +
      1 +
      getPhaseNodeAllowance(grid.width, grid.height) +
      SHIFT_RESOLUTION_NODE_ALLOWANCE;
    this.estimatedCommandNodeCount =
      8 +
      5 * REDUCTION_NODE_ALLOWANCE +
      (levelCount > 1 ? pyramidNodeAllowance : legacyNodeAllowance) +
      tiles.reduce(
        (total, tile) =>
          total +
          6 +
          6 * REDUCTION_NODE_ALLOWANCE +
          getPhaseNodeAllowance(tile.width, tile.height) +
          SHIFT_RESOLUTION_NODE_ALLOWANCE,
        0
      );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id} = this;
    const {inputs, outputs} = getNamedViews(props);
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    const count = Math.max(
      props.grid.width * props.grid.height,
      SIMILARITY_RADIAL_BINS * SIMILARITY_ANGULAR_BINS
    );
    const levelCount = props.maximumPyramidLevels ?? 1;
    validateRasterStorageBindings(graph, id, [], {
      'grid and log-polar complex scratch': count * 8,
      ...(levelCount > 1
        ? {
            'grid similarity linearization scratch':
              props.grid.width *
              props.grid.height *
              SIMILARITY_REFINEMENT_WORD_COUNT *
              Float32Array.BYTES_PER_ELEMENT
          }
        : {})
    });
    validateRasterRegistrationFFT(graph, id, props.grid.width, props.grid.height);
    for (let level = 1; level < Math.max(2, levelCount); level++) {
      const spacing = 2 ** level;
      validateRasterRegistrationFFT(
        graph,
        id,
        props.grid.width / spacing,
        props.grid.height / spacing
      );
    }
    validateRasterRegistrationFFT(graph, id, SIMILARITY_RADIAL_BINS, SIMILARITY_ANGULAR_BINS);
    for (const tile of props.tiles)
      validateRasterRegistrationFFT(graph, `${id} tile ${tile.id}`, tile.width, tile.height);
    const limits = graph.device.limits;
    validateRequirement(
      id,
      limits.maxStorageBuffersPerShaderStage >= 8 &&
        limits.maxComputeWorkgroupSizeX >= 256 &&
        limits.maxComputeInvocationsPerWorkgroup >= 256 &&
        limits.maxComputeWorkgroupStorageSize >= 4096,
      'grid registration requires 8 storage bindings, 256 threads and 4096 workgroup bytes'
    );
    if (levelCount > 1) {
      const stencilDimension = 8;
      const stencilBytes =
        (stencilDimension + 2 * REGISTRATION_PYRAMID_RADIUS) * stencilDimension * 8;
      validateRequirement(
        id,
        limits.maxComputeWorkgroupSizeY >= stencilDimension &&
          limits.maxComputeWorkgroupStorageSize >= stencilBytes &&
          Math.ceil(Math.max(props.grid.width, props.grid.height) / stencilDimension) <=
            limits.maxComputeWorkgroupsPerDimension,
        'grid Gaussian pyramid requires 8 threads along Y and a supported raster stencil dispatch'
      );
    }
    return createSimilarityRegistrationNodes(graph, id, props);
  }
}

function getGlobalSearchNodeAllowance(width: number, height: number): number {
  return (
    8 +
    2 * REDUCTION_NODE_ALLOWANCE +
    2 * makeGPUFFT2DStats(width, height).dispatchCountPerEncode +
    getPhaseNodeAllowance(SIMILARITY_RADIAL_BINS, SIMILARITY_ANGULAR_BINS) +
    2 * (getPhaseNodeAllowance(width, height) + SHIFT_RESOLUTION_NODE_ALLOWANCE)
  );
}

function getPhaseNodeAllowance(width: number, height: number): number {
  return PHASE_NON_FFT_NODE_ALLOWANCE + 3 * makeGPUFFT2DStats(width, height).dispatchCountPerEncode;
}

function validatePackedLength(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'float32' | 'float32x2' | 'float32x4' | 'uint32',
  length: number
): void {
  validateSinglePackedView(
    view,
    [format],
    {id, contributor: SIMILARITY_REGISTRATION_OPERATION},
    path
  );
  validateViewLength(id, path, view, length);
}

function captureBand(
  id: string,
  path: string,
  source: GPURasterBufferBand<'float32'>,
  count: number
): GPURasterBufferBand<'float32'> {
  validateRequirement(id, !!source, `${path} must be a packed float32 raster buffer band`);
  const band = captureConstructionFields(source, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.trim().length > 0,
    `${path}.id must be a nonempty band identifier`
  );
  validateOption(id, `${path}.format`, band.format, ['float32']);
  validateRequirement(id, band.storage?.kind === 'buffer', `${path}.storage.kind must be buffer`);
  const storage = captureConstructionFields(band.storage, ['kind', 'values']);
  validatePackedLength(id, `${path}.storage.values`, storage.values, 'float32', count);
  if (band.validity !== undefined)
    validatePackedLength(id, `${path}.validity`, band.validity, 'uint32', count);
  for (const [name, value] of [
    ['scale', band.scale ?? 1],
    ['offset', band.offset ?? 0],
    ['noDataValue', Number.isNaN(band.noDataValue) ? 0 : (band.noDataValue ?? 0)]
  ] as const) {
    validateFiniteNumber(id, `${path}.${name}`, value, -MAXIMUM_FLOAT32, MAXIMUM_FLOAT32);
  }
  return {...band, storage};
}

function getNamedViews({
  reference,
  moving,
  parameters,
  output
}: GPURasterSimilarityRegistrationProps) {
  return {
    inputs: {
      'reference.storage.values': reference.storage.values,
      'reference.validity': reference.validity,
      'moving.storage.values': moving.storage.values,
      'moving.validity': moving.validity,
      parameters
    },
    outputs: {
      'output.transform': output.transform,
      'output.affine': output.affine,
      'output.confidence': output.confidence,
      'output.validity': output.validity,
      'output.tiles.displacement': output.tiles.displacement,
      'output.tiles.confidence': output.tiles.confidence,
      'output.tiles.residualError': output.tiles.residualError,
      'output.tiles.overlap': output.tiles.overlap,
      'output.tiles.validity': output.tiles.validity,
      'output.status.approximation': output.status.approximation,
      'output.status.unresolvedCount': output.status.unresolvedCount,
      'output.status.converged': output.status.converged,
      'output.status.iterationLimitReached': output.status.iterationLimitReached
    }
  };
}
