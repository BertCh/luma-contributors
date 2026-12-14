// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPointCloudReadbackLaneReader} from './pointcloud-readback';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createTransientView} from '@luma.gl/graph/api';
import {
  validateGraphPorts,
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createPointCloudGridIndex,
  validatePointCloudSearchGrid,
  validatePointCloudGridIndexBindings,
  type PointCloudGrid
} from './pointcloud-grid-index';
import {
  getPointCloudKernelNodes,
  validatePointCloudPackedViews,
  validatePointCloudScratchBindings
} from './pointcloud-kernel-nodes';
import {
  GPU_POINT_CLOUD_MAXIMUM_CHANGE_CELLS_PER_CORE,
  GPU_POINT_CLOUD_MAXIMUM_SAMPLING_COVARIANCE_POINTS,
  GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK
} from './pointcloud-limits';

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';

// At 2^12 points, the double sum of unit correlations reaches the f32 exact integer limit.
const POINT_CLOUD_CHANGE_SERIAL_CORRELATION_SUPPORT = 2 ** 12;
// Even with the triangular scan's doubled terms, 256 rows at the cloud limit sum to at most 2^24.
const POINT_CLOUD_CHANGE_CORRELATION_BLOCK_ROWS = 256;

const POINT_CLOUD_CHANGE_SAMPLING_VARIANCE_WGSL = `
fn getEpochSamplingVariance(variance: f32, correlationSum: f32, count: u32) -> f32 {
  let supportSquared = f32(count) * f32(count);
  let varianceExponent = (bitcast<u32>(variance) >> 23u) & 255u;
  let correlationExponent = (bitcast<u32>(correlationSum) >> 23u) & 255u;
  // With bias 127 on both exponents, a sum of 381 can yield an exponent of 128
  // after mantissa multiplication. Divide first on that path, preserving the ordinary order.
  if (correlationExponent < 255u && varianceExponent + correlationExponent >= 381u) {
    // The exact correlation fraction is at most one. Block rounding can push it slightly higher.
    return variance * min(correlationSum / supportSquared, 1.0);
  }
  return variance * correlationSum / supportSquared;
}
`;

function getChangeUncertaintyWGSL(quadrature: boolean): string {
  return `
fn quarterChangeVariance(variance: f32) -> f32 {
  let bits = bitcast<u32>(variance) & 0x7fffffffu;
  // On this path another variance is at least 2^126. These tiny terms cannot affect its sum.
  if (bits < 0x01800000u) { return 0.0; }
  return bitcast<f32>(bits - (2u << 23u));
}
fn getChangeUncertainty(reference: f32, comparison: f32, registration: f32) -> f32 {
  let maximum = max(${quadrature ? 'max(reference, comparison), registration' : 'reference, comparison'});
  // Three terms below 2^126 cannot overflow. Quarter by editing exponent bits so the
  // shader compiler cannot factor out the scale and reintroduce an overflowing addition.
  if ((bitcast<u32>(maximum) & 0x7fffffffu) >= 0x7e800000u) {
    let scaledSampling = quarterChangeVariance(reference) + quarterChangeVariance(comparison);
    let deviation = ldexp(sqrt(scaledSampling${quadrature ? ' + quarterChangeVariance(registration)' : ''}), 1);
    return ${quadrature ? 'deviation' : 'deviation + sqrt(registration)'};
  }
  let sampling = reference + comparison;
  return ${quadrature ? 'sqrt(sampling + registration)' : 'sqrt(sampling) + sqrt(registration)'};
}
`;
}

export type GPUPointCloudChangeOutput = {
  /** Signed comparison-minus-reference displacement, lower 95% bound, upper 95% bound. */
  changes: GraphDataView<'float32x3'>;
  /** Reference roughness, comparison roughness (sample standard deviations), 95% detection limit. */
  roughness: GraphDataView<'float32x3'>;
  /** Interleaved reference/comparison counts for each core. */
  counts: GraphDataView<'uint32'>;
  /**
   * Per-core status code (a value, not a bit set): `GPU_POINT_CLOUD_CHANGE_STATUS_VALID` (0) the
   * change and its bounds are published, `..._INVALID_CORE` (1) the core or its normal is not
   * finite or the normal is not near unit length, `..._INSUFFICIENT_SUPPORT` (2) fewer than
   * `minimumSupport` points of either epoch lie in the cylinder (counts are still published),
   * `..._NONFINITE_UNCERTAINTY` (3) a moment or the confidence interval overflowed float32.
   * Outputs other than `counts` are zero for any nonzero code. In grid mode the flag
   * `GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE` (0x100) is OR-ed onto the code when a cell
   * the cylinder needs lies outside the grid (not onto `..._INVALID_CORE`); mask it off to read
   * the code. A flagged `..._VALID` row is published but its counts may be incomplete.
   */
  status: GraphDataView<'uint32'>;
};

export type GPUPointCloudChangeProps = {
  /** Per-frame support and uncertainty, packed by getGPUPointCloudChangeParameterValues. */
  parameters?: GraphDataView<'uint32'>;
  id?: string;
  reference: GraphDataView<'float32x3'>;
  comparison: GraphDataView<'float32x3'>;
  cores: GraphDataView<'float32x3'>;
  normals: GraphDataView<'float32x3'>;
  /** Explicit aligned-frame certification, or a column-major comparison-to-reference rigid transform (for example ICP output). */
  alignment: 'already-aligned' | {transform: GraphDataView<'float32'>};
  /** Cylinder radius in input coordinate units; its float32 square must be finite and positive. */
  radius: number;
  /** Cylinder half depth in input coordinate units; must remain finite and strictly positive in float32. */
  halfDepth: number;
  /** Minimum points required in each epoch's cylinder, an integer of at least 2 that defaults to 3. */
  minimumSupport?: number;
  /** Nonnegative registration uncertainty in coordinate units, added to the sampling standard error. */
  registrationError?: number;
  /** Optional aligned-frame translation covariance [xx,xy,xz,yy,yz,zz]; projected along each normal. */
  registrationCovariance?: readonly [number, number, number, number, number, number];
  /** Linear matches the M3C2 convention; quadrature combines independent Gaussian registration and sampling errors. */
  uncertaintyCombination?: 'linear' | 'quadrature';
  /** Dimensionless two-sided normal quantile, default 1.96 (95%); must remain finite and strictly positive in float32. */
  confidenceMultiplier?: number;
  /** Optional known covariance of normal-direction measurement error: sigma² exp(-distance²/(2 length²)).
   * Uses all within-cylinder pairs exactly; variances are supplied separately from empirical roughness. */
  samplingCovariance?: {
    referenceVariance: number;
    comparisonVariance: number;
    correlationLength: number;
  };
  /**
   * Exact 3D index of `reference` and the aligned `comparison`, rebuilt each encoding. Each core
   * visits only the cells its cylinder can touch, so the cost follows the points near the cores
   * instead of every point. Required above `GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK`
   * core-point pairs. Points outside the half-open grid do not participate, so the grid must cover
   * both clouds (after alignment) for the result to equal the unindexed scan. Counts and
   * statistics equal the unindexed result up to float32 summation order.
   */
  grid?: PointCloudGrid;
  /** Caller-owned result views; their contents are written by the graph. */
  output: GPUPointCloudChangeOutput;
};

/**
 * `GPUPointCloudChange` status flag, OR-ed onto any code except `..._INVALID_CORE` in grid mode:
 * at least one grid cell the core's cylinder needs lies outside the grid, so points there were
 * dropped and the counts and statistics may be incomplete.
 */
export const GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE = 0x100;
/** `GPUPointCloudChange` status code: valid change and bounds. */
export const GPU_POINT_CLOUD_CHANGE_STATUS_VALID = 0;
/** `GPUPointCloudChange` status code: nonfinite core or unusable normal. */
export const GPU_POINT_CLOUD_CHANGE_STATUS_INVALID_CORE = 1;
/** `GPUPointCloudChange` status code: too few points of an epoch in the cylinder. */
export const GPU_POINT_CLOUD_CHANGE_STATUS_INSUFFICIENT_SUPPORT = 2;
/** `GPUPointCloudChange` status code: the uncertainty is not finite in float32. */
export const GPU_POINT_CLOUD_CHANGE_STATUS_NONFINITE_UNCERTAINTY = 3;

/** Decode the outcome independently of the grid-support qualification. */
export function decodeGPUPointCloudChangeStatus(
  value: number | Uint32Array | Uint8Array | ArrayBuffer
) {
  const word =
    typeof value === 'number'
      ? value
      : getPointCloudReadbackLaneReader(
          'decodeGPUPointCloudChangeStatus',
          'status',
          value,
          'uint32',
          1
        )(0);
  validateCapacity('decodeGPUPointCloudChangeStatus', 'word', word, 0);
  const code = (word & ~GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE) >>> 0;
  const outcomes = [
    'valid',
    'invalid-core',
    'insufficient-support',
    'nonfinite-uncertainty'
  ] as const;
  return {
    word,
    code,
    outcome: outcomes[code] ?? 'unknown',
    gridIncomplete: Boolean(word & GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE)
  };
}

/** Readbacks of the four point-cloud change ports, in their original element types or raw bytes. */
export type GPUPointCloudChangeReadback = {
  changes: Float32Array | Uint8Array | ArrayBuffer;
  roughness: Float32Array | Uint8Array | ArrayBuffer;
  counts: Uint32Array | Uint8Array | ArrayBuffer;
  status: Uint32Array | Uint8Array | ArrayBuffer;
};

/** Decode one core row. Displacement, bounds, roughness and detection limit use the input coordinate units. */
export function decodeGPUPointCloudChangeRow(output: GPUPointCloudChangeReadback, row: number) {
  const id = 'decodeGPUPointCloudChangeRow';
  validateCapacity(id, 'row', row, 0, Math.floor(Number.MAX_SAFE_INTEGER / 3) - 1);
  const changes = getPointCloudReadbackLaneReader(
    id,
    'changes',
    output.changes,
    'float32',
    (row + 1) * 3
  );
  const roughness = getPointCloudReadbackLaneReader(
    id,
    'roughness',
    output.roughness,
    'float32',
    (row + 1) * 3
  );
  const counts = getPointCloudReadbackLaneReader(
    id,
    'counts',
    output.counts,
    'uint32',
    (row + 1) * 2
  );
  const status = getPointCloudReadbackLaneReader(id, 'status', output.status, 'uint32', row + 1);
  return {
    displacement: changes(row * 3),
    lowerBound: changes(row * 3 + 1),
    upperBound: changes(row * 3 + 2),
    referenceRoughness: roughness(row * 3),
    comparisonRoughness: roughness(row * 3 + 1),
    detectionLimit: roughness(row * 3 + 2),
    referenceCount: counts(row * 2),
    comparisonCount: counts(row * 2 + 1),
    status: decodeGPUPointCloudChangeStatus(status(row))
  };
}

/** Twelve uint32 words: support followed by float32 bit patterns for uncertainty settings. */
export const GPU_POINT_CLOUD_CHANGE_PARAMETER_LENGTH = 12;

export type GPUPointCloudChangeSettings = Pick<
  GPUPointCloudChangeProps,
  | 'minimumSupport'
  | 'registrationError'
  | 'registrationCovariance'
  | 'confidenceMultiplier'
  | 'samplingCovariance'
>;

/**
 * Pack per-frame support and uncertainty for a caller-owned uint32 GPUParameterBuffer. The first
 * word is an exact uint32 minimumSupport; the remaining words hold float32 bit patterns. Covariance
 * model presence and the uncertainty combination are compile-time contributor settings.
 */
export function getGPUPointCloudChangeParameterValues(
  settings: GPUPointCloudChangeSettings = {}
): Uint32Array {
  validatePointCloudChangeSettings('gpu-pointcloud-change', settings);
  const words = new Uint32Array(GPU_POINT_CLOUD_CHANGE_PARAMETER_LENGTH);
  const values = new Float32Array(words.buffer);
  words[0] = settings.minimumSupport ?? 3;
  values[1] = (settings.registrationError ?? 0) ** 2;
  values[2] = settings.confidenceMultiplier ?? 1.96;
  values.set(settings.registrationCovariance ?? [0, 0, 0, 0, 0, 0], 3);
  values[9] = settings.samplingCovariance?.referenceVariance ?? 0;
  values[10] = settings.samplingCovariance?.comparisonVariance ?? 0;
  values[11] = 2 * (settings.samplingCovariance?.correlationLength ?? 1) ** 2;
  return words;
}

function validatePointCloudChangeSettings(
  identifier: string,
  props: GPUPointCloudChangeSettings
): void {
  validateCapacity(identifier, 'minimumSupport', props.minimumSupport ?? 3, 2);
  validateRequirement(
    identifier,
    (props.registrationError ?? 0) >= 0 &&
      Number.isFinite(Math.fround((props.registrationError ?? 0) ** 2)),
    'registrationError must be nonnegative with a finite float32 square'
  );
  validateRequirement(
    identifier,
    Math.fround(props.confidenceMultiplier ?? 1.96) > 0 &&
      Number.isFinite(Math.fround(props.confidenceMultiplier ?? 1.96)),
    `confidenceMultiplier must be positive and finite in float32; received ${props.confidenceMultiplier ?? 1.96}, rounded ${Math.fround(props.confidenceMultiplier ?? 1.96)}`
  );
  if (props.samplingCovariance) {
    const covariance = props.samplingCovariance;
    validateRequirement(
      identifier,
      [covariance.referenceVariance, covariance.comparisonVariance].every(
        value => value >= 0 && Number.isFinite(Math.fround(value))
      ),
      'samplingCovariance variances must be nonnegative and finite in float32'
    );
    validateRequirement(
      identifier,
      covariance.correlationLength > 0 &&
        Number.isFinite(Math.fround(2 * covariance.correlationLength ** 2)) &&
        Math.fround(covariance.correlationLength ** 2) > 0,
      'samplingCovariance.correlationLength must be positive with a finite nonzero float32 square'
    );
  }
  if (props.registrationCovariance) {
    validateRequirement(
      identifier,
      props.registrationCovariance.every(value => Number.isFinite(Math.fround(value))),
      'registrationCovariance must hold finite numbers'
    );
    // Normalize before testing principal minors so validity is independent of coordinate units.
    const scale = Math.max(...props.registrationCovariance.map(Math.abs));
    const [xx, xy, xz, yy, yz, zz] = props.registrationCovariance.map(value =>
      scale > 0 ? value / scale : 0
    );
    const tolerance = 32 * Number.EPSILON;
    validateRequirement(
      identifier,
      xx >= 0 &&
        yy >= 0 &&
        zz >= 0 &&
        xx * yy - xy * xy >= -tolerance &&
        xx * zz - xz * xz >= -tolerance &&
        yy * zz - yz * yz >= -tolerance,
      'registrationCovariance must be positive semidefinite'
    );
    validateRequirement(
      identifier,
      xx * yy * zz + 2 * xy * xz * yz - xx * yz * yz - yy * xz * xz - zz * xy * xy >= -tolerance,
      'registrationCovariance must be positive semidefinite'
    );
  }
}

const CONSTRUCTION_FIELDS = [
  'parameters',
  'id',
  'reference',
  'comparison',
  'cores',
  'normals',
  'alignment',
  'radius',
  'halfDepth',
  'minimumSupport',
  'registrationError',
  'registrationCovariance',
  'uncertaintyCombination',
  'confidenceMultiplier',
  'samplingCovariance',
  'grid',
  'output'
] as const satisfies readonly (keyof GPUPointCloudChangeProps)[];
const OUTPUT_FIELDS = [
  'changes',
  'roughness',
  'counts',
  'status'
] as const satisfies readonly (keyof GPUPointCloudChangeProps['output'])[];

type GPUPointCloudChangeSnapshot = Readonly<
  Pick<GPUPointCloudChangeProps, Exclude<(typeof CONSTRUCTION_FIELDS)[number], 'output'>> & {
    output: Readonly<Pick<GPUPointCloudChangeProps['output'], (typeof OUTPUT_FIELDS)[number]>>;
  }
>;

/**
 * M3C2-style cylindrical mean differences with explicit orientation, alignment and support.
 *
 * Precision: all positions are float32. At projected magnitudes (~1e6 m) absolute coordinates are
 * quantized to ~0.06 m, so make every cloud, core and alignment transform relative to one shared
 * float64 origin on the CPU (`getPointCloudLocalOrigin`, `makePointCloudLocalPositions`) and read
 * ICP transforms in that same local frame.
 *
 * Work: without `grid` every core scans every reference and comparison point, so `cores *
 * (reference + comparison)` is limited to `GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK` and the
 * constructor asks for a `grid` above it. With `grid` each core visits only the cells its cylinder
 * can touch. `samplingCovariance` additionally visits in-cylinder pairs and limits each cloud to
 * `GPU_POINT_CLOUD_MAXIMUM_SAMPLING_COVARIANCE_POINTS` points.
 * Per-frame: input contents, alignment transform view, and parameters (support and uncertainty).
 * Compile-time: radius, halfDepth (bounded candidate loops), grid, covariance-model presence,
 * uncertaintyCombination, optional alignment view and view shapes. Without parameters, support
 * and uncertainty props retain their constructor-time behavior.
 */
export class GPUPointCloudChange implements GPUCommandNodeProducer {
  readonly props: GPUPointCloudChangeSnapshot;
  readonly id: string;
  constructor(inputProps: GPUPointCloudChangeProps) {
    const captured = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    this.id = captured.id ?? 'gpu-pointcloud-change';
    const grid =
      captured.grid &&
      captureConstructionFields(captured.grid, ['origin', 'cellSize', 'dimensions']);
    const props = Object.freeze({
      ...captured,
      ...(grid && {
        grid: Object.freeze({
          ...grid,
          origin: Array.isArray(grid.origin)
            ? (Object.freeze(grid.origin.slice()) as PointCloudGrid['origin'])
            : grid.origin,
          dimensions: Array.isArray(grid.dimensions)
            ? (Object.freeze(grid.dimensions.slice()) as PointCloudGrid['dimensions'])
            : grid.dimensions
        })
      }),
      ...(typeof captured.alignment === 'object' &&
        captured.alignment !== null && {
          alignment: captureConstructionFields(captured.alignment, ['transform'])
        }),
      ...(captured.samplingCovariance && {
        samplingCovariance: captureConstructionFields(captured.samplingCovariance, [
          'referenceVariance',
          'comparisonVariance',
          'correlationLength'
        ])
      }),
      ...(captured.registrationCovariance && {
        registrationCovariance: Object.freeze([...captured.registrationCovariance] as const)
      }),
      output: captured.output && captureConstructionFields(captured.output, OUTPUT_FIELDS)
    });
    validateGraphPorts(this.id, props, {
      reference: {required: true, viewType: 'data', formats: ['float32x3']},
      comparison: {required: true, viewType: 'data', formats: ['float32x3']},
      cores: {required: true, viewType: 'data', formats: ['float32x3']},
      normals: {required: true, viewType: 'data', formats: ['float32x3']},
      parameters: {required: false, viewType: 'data', formats: ['uint32']},
      'alignment.transform': {required: false, viewType: 'data', formats: ['float32']},
      'output.changes': {required: true, viewType: 'data', formats: ['float32x3']},
      'output.roughness': {required: true, viewType: 'data', formats: ['float32x3']},
      'output.counts': {required: true, viewType: 'data', formats: ['uint32']},
      'output.status': {required: true, viewType: 'data', formats: ['uint32']}
    });
    this.props = props;
    validateRequirement(
      this.id,
      props.alignment === 'already-aligned' ||
        (typeof props.alignment === 'object' &&
          props.alignment !== null &&
          Boolean(props.alignment.transform)),
      "alignment must be 'already-aligned' or hold a float32 transform; received " +
        String(props.alignment)
    );
    validateRequirement(
      this.id,
      props.uncertaintyCombination === undefined ||
        props.uncertaintyCombination === 'linear' ||
        props.uncertaintyCombination === 'quadrature',
      "uncertaintyCombination must be 'linear' or 'quadrature'; received " +
        String(props.uncertaintyCombination)
    );
    validatePointCloudPackedViews(
      this.id,
      {
        reference: props.reference,
        comparison: props.comparison,
        cores: props.cores,
        normals: props.normals,
        parameters: props.parameters,
        transform: props.alignment === 'already-aligned' ? undefined : props.alignment.transform
      },
      {
        changes: props.output.changes,
        roughness: props.output.roughness,
        counts: props.output.counts,
        status: props.output.status
      },
      [
        {
          inputs: {
            reference: props.reference,
            comparison: props.comparison,
            cores: props.cores,
            normals: props.normals,
            parameters: props.parameters
          },
          outputs: {counts: props.output.counts}
        },
        {
          inputs: {
            counts: props.output.counts,
            ...(props.parameters
              ? {parameters: props.parameters}
              : {cores: props.cores, normals: props.normals})
          },
          outputs: {
            changes: props.output.changes,
            roughness: props.output.roughness,
            status: props.output.status
          }
        }
      ]
    );
    validateRequirement(
      this.id,
      props.alignment === 'already-aligned' || props.alignment.transform.length === 16,
      "alignment must be 'already-aligned' or hold a transform of 16 rows"
    );
    validateRequirement(
      this.id,
      props.radius > 0 &&
        Number.isFinite(Math.fround(props.radius ** 2)) &&
        Math.fround(props.radius ** 2) > 0,
      'radius must be positive with a finite nonzero float32 square'
    );
    validateRequirement(
      this.id,
      Math.fround(props.halfDepth) > 0 && Number.isFinite(Math.fround(props.halfDepth)),
      `halfDepth must be positive and finite in float32; received ${props.halfDepth}, rounded ${Math.fround(props.halfDepth)}`
    );
    validatePointCloudChangeSettings(this.id, props);
    if (props.parameters) {
      validateViewLength(
        this.id,
        'parameters',
        props.parameters,
        GPU_POINT_CLOUD_CHANGE_PARAMETER_LENGTH
      );
    }
    if (props.samplingCovariance) {
      // All-pairs sampling covariance is quadratic per core; bound each cloud so one thread stays short.
      validateMaximumCount(
        this.id,
        'samplingCovariance points per cloud',
        Math.max(props.reference.length, props.comparison.length),
        GPU_POINT_CLOUD_MAXIMUM_SAMPLING_COVARIANCE_POINTS
      );
    }
    if (props.grid) {
      validatePointCloudSearchGrid(this.id, 'grid', props.grid);
      // Cells one core visits: the cylinder box is at most sqrt(halfDepth^2 + radius^2) from the core.
      const cellsPerAxis =
        Math.ceil((2 * Math.hypot(props.halfDepth, props.radius)) / props.grid.cellSize) + 3;
      validateRequirement(
        this.id,
        cellsPerAxis ** 3 <= GPU_POINT_CLOUD_MAXIMUM_CHANGE_CELLS_PER_CORE,
        `each core would visit ${cellsPerAxis ** 3} grid cells, above the ${GPU_POINT_CLOUD_MAXIMUM_CHANGE_CELLS_PER_CORE} limit; enlarge the grid cellSize`
      );
    } else {
      // Exhaustive cylinder scan: pass a grid for larger inputs (contributor contract rule 3).
      const work = props.cores.length * (props.reference.length + props.comparison.length);
      validateRequirement(
        this.id,
        work <= GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK,
        `cores x (reference + comparison) is ${work}, above the ${GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK} limit of a scan without an index; pass grid`
      );
    }
    validateViewLength(this.id, 'normals', props.normals, props.cores.length);
    validateViewLength(this.id, 'changes', props.output.changes, props.cores.length);
    validateViewLength(this.id, 'roughness', props.output.roughness, props.cores.length);
    validateViewLength(this.id, 'status', props.output.status, props.cores.length);
    validateViewLength(this.id, 'counts', props.output.counts, props.cores.length * 2);
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      reference,
      comparison,
      cores,
      normals,
      grid,
      parameters,
      output: {changes, roughness, counts, status}
    } = this.props;
    validateGraphChunkBindingRanges(graph, this.id, {
      reference,
      comparison,
      cores,
      normals,
      changes,
      roughness,
      counts,
      status,
      parameters,
      transform:
        this.props.alignment === 'already-aligned' ? undefined : this.props.alignment.transform
    });
    validatePointCloudScratchBindings(graph, this.id, {
      'M3C2 moments and settings': cores.length * 12,
      'aligned comparison': this.props.alignment === 'already-aligned' ? 0 : comparison.length * 12
    });
    if (grid) {
      validatePointCloudGridIndexBindings(graph, this.id, reference, grid.dimensions);
      validatePointCloudGridIndexBindings(graph, this.id, comparison, grid.dimensions);
    }
    const nodes: GPUCommandNode<Parameters>[] = [];
    let alignedComparison = comparison;
    if (this.props.alignment !== 'already-aligned') {
      alignedComparison = createTransientView(
        graph,
        `${this.id}-aligned-comparison`,
        'float32x3',
        comparison.length
      );
      nodes.push(
        ...getPointCloudKernelNodes(graph, {
          id: `${this.id}-align`,
          length: comparison.length,
          inputs: {comparison, transform: this.props.alignment.transform},
          outputs: {aligned: alignedComparison},
          body: `let rotation = mat3x3f(vec3f(readTransform(0u),readTransform(1u),readTransform(2u)),vec3f(readTransform(4u),readTransform(5u),readTransform(6u)),vec3f(readTransform(8u),readTransform(9u),readTransform(10u)));
let translation = vec3f(readTransform(12u),readTransform(13u),readTransform(14u));
writeAligned(index,rotation*readComparison(index)+translation);`
        })
      );
    }
    const halfDepth = getWGSLFloatLiteral(this.props.halfDepth);
    const radiusSquared = getWGSLFloatLiteral(this.props.radius ** 2);
    const minimumSupport = parameters ? 'readParameters(0u)' : `${this.props.minimumSupport ?? 3}u`;
    const samplingCovariance = this.props.samplingCovariance;
    const registrationCovarianceSource = parameters
      ? [3, 4, 5, 4, 6, 7, 5, 7, 8].map(row => `bitcast<f32>(readParameters(${row}u))`).join(',')
      : (() => {
          const [
            firstVariance,
            firstSecondCovariance,
            firstThirdCovariance,
            secondVariance,
            secondThirdCovariance,
            thirdVariance
          ] = this.props.registrationCovariance ?? [0, 0, 0, 0, 0, 0];
          return [
            firstVariance,
            firstSecondCovariance,
            firstThirdCovariance,
            firstSecondCovariance,
            secondVariance,
            secondThirdCovariance,
            firstThirdCovariance,
            secondThirdCovariance,
            thirdVariance
          ]
            .map(getWGSLFloatLiteral)
            .join(',');
        })();
    const registrationVarianceSource = `let registrationCovariance = mat3x3f(${registrationCovarianceSource});
let registrationVariance = max(dot(normal,registrationCovariance*normal),0.0)+${parameters ? 'bitcast<f32>(readParameters(1u))' : getWGSLFloatLiteral((this.props.registrationError ?? 0) ** 2)};`;

    // One kernel per cloud keeps each under the storage-binding limit of a shader stage (a grid adds
    // two bindings per cloud); the final kernel combines the two clouds' moments.
    const moments = {
      reference: createTransientView(
        graph,
        `${this.id}-reference-moments`,
        'float32',
        cores.length * 3
      ),
      comparison: createTransientView(
        graph,
        `${this.id}-comparison-moments`,
        'float32',
        cores.length * 3
      )
    };
    for (const [slot, name, positions] of [
      [0, 'reference', reference],
      [1, 'comparison', alignedComparison]
    ] as const) {
      // With a grid, the cloud is sorted by cell once and a core visits only the cells its
      // cylinder's bounding box touches; the per-point tests are the same as the full scan.
      const built = grid
        ? createPointCloudGridIndex(graph, `${this.id}-${name}-grid`, positions, grid)
        : undefined;
      if (built) nodes.push(...built.nodes);
      /** Runs `body` once per candidate point of this cloud, with the point row bound to `variable`. */
      const forEachCandidate = (variable: string, suffix: string, body: string): string => {
        if (!grid) {
          return `for (var ${variable} = 0u; ${variable} < ${positions.length}u; ${variable}++) {
${body}
}`;
        }
        return `for (var depth${suffix} = lower.z; depth${suffix} <= upper.z; depth${suffix}++) {
 for (var row${suffix} = lower.y; row${suffix} <= upper.y; row${suffix}++) {
  for (var column${suffix} = lower.x; column${suffix} <= upper.x; column${suffix}++) {
   let cell${suffix} = (u32(depth${suffix}) * ${grid.dimensions[1]}u + u32(row${suffix})) * ${grid.dimensions[0]}u + u32(column${suffix});
   for (var slot${suffix} = readOffsets(cell${suffix}); slot${suffix} < readOffsets(cell${suffix} + 1u); slot${suffix}++) {
    let ${variable} = readSortedIndices(slot${suffix});
${body}
   }
  }
 }
}`;
      };
      const gridBounds = grid
        ? `// Bounding box of the cylinder: half-depth along the normal plus radius across it, one cell of margin.
let halfExtent = vec3f(${halfDepth}) * abs(normal) + ${getWGSLFloatLiteral(this.props.radius)} * sqrt(max(vec3f(1.0) - normal * normal, vec3f(0.0)));
let displacement = core - vec3f(${grid.origin.map(getWGSLFloatLiteral).join(',')});
// Clamp in floating point before integer conversion so far-away cores cannot overflow cell coordinates.
let lower = vec3i(clamp(floor(getPointCloudQuotient3(displacement - halfExtent, ${getWGSLFloatLiteral(grid.cellSize)})) - vec3f(1.0), vec3f(0.0), vec3f(${grid.dimensions.map(value => `${value}.0`).join(',')})));
let upper = vec3i(clamp(floor(getPointCloudQuotient3(displacement + halfExtent, ${getWGSLFloatLiteral(grid.cellSize)})) + vec3f(1.0), vec3f(-1.0), vec3f(${grid.dimensions.map(value => `${value - 1}.0`).join(',')})));`
        : '';
      const inCylinder = (prefix: string) =>
        `let ${prefix}Point=readPoints(${prefix});let ${prefix}Delta=${prefix}Point-core;let ${prefix}Normal=dot(${prefix}Delta,normal);let ${prefix}Radial=${prefix}Delta-normal*${prefix}Normal;
 if(!(abs(${prefix}Normal)<=${halfDepth})||!(dot(${prefix}Radial,${prefix}Radial)<=${radiusSquared})){continue;}`;
      let correlation = '';
      if (samplingCovariance) {
        const kernel = `exp(-getScaledQuotient(dot(separation,separation),${parameters ? 'bitcast<f32>(readParameters(11u))' : getWGSLFloatLiteral(2 * samplingCovariance.correlationLength ** 2)},1.0,0))`;
        // Unindexed: pairs (first, second > first) counted twice. Indexed: every ordered pair
        // (first, second != first) counted once, which is the same sum.
        const inner = grid
          ? forEachCandidate(
              'second',
              'Second',
              ` if(second==first){continue;}
 ${inCylinder('second')}
 let separation=firstPoint-secondPoint;partialSum+=${kernel};`
            )
          : `for(var second=first+1u;second<${positions.length}u;second++){
  ${inCylinder('second')}
  let separation=firstPoint-secondPoint;partialSum+=2.0*${kernel};
 }`;
        correlation = `var correlationSum=0.0;
var blockSum=0.0;
var blockRows=0u;
let reduceInBlocks=count>${POINT_CLOUD_CHANGE_SERIAL_CORRELATION_SUPPORT}u;
${forEachCandidate(
  'first',
  'First',
  ` ${inCylinder('first')}
 // Smaller supports preserve the existing sequence of float32 additions.
 var partialSum=select(correlationSum,0.0,reduceInBlocks);
 partialSum+=1.0;
 ${inner}
 if (reduceInBlocks) {
   blockSum+=partialSum;
   blockRows++;
   if (blockRows==${POINT_CLOUD_CHANGE_CORRELATION_BLOCK_ROWS}u) {
     correlationSum+=blockSum;
     blockSum=0.0;
     blockRows=0u;
   }
 } else {
   correlationSum=partialSum;
 }`
)}
writeMoments(index*3u+2u,correlationSum+blockSum);`;
      }
      nodes.push(
        ...getPointCloudKernelNodes(graph, {
          id: `${this.id}-${name}`,
          length: cores.length,
          inputs: {
            points: positions,
            ...(parameters ? {parameters} : {}),
            cores,
            normals,
            ...(built ? {sortedIndices: built.sortedIndices, offsets: built.offsets} : {})
          },
          outputs: {counts, moments: moments[name]},
          body: `let core = readCores(index); let normal = safeNormal(readNormals(index));
writeCounts(index*2u+${slot}u,0u); writeMoments(index*3u,0.0); writeMoments(index*3u+1u,0.0); writeMoments(index*3u+2u,0.0);
if (!all(abs(core) <= vec3f(3.402823e38)) || dot(normal,normal) < 0.5) { return; }
${gridBounds}
var count = 0u; var mean = 0.0; var variance = 0.0;
${forEachCandidate(
  'point',
  '',
  `  let difference = readPoints(point) - core;
  let distance = dot(difference,normal);
  let radial = difference - normal * distance;
  if (!(abs(distance) <= ${halfDepth}) || !(dot(radial,radial) <= ${radiusSquared})) { continue; }
  count++; let delta = distance - mean; mean += delta / f32(count); variance += delta * (distance - mean);`
)}
writeCounts(index*2u+${slot}u,count); writeMoments(index*3u,mean); writeMoments(index*3u+1u,variance);
// The pair sum is wasted work below the support minimum; the final kernel then reports insufficient support.
if (count < ${minimumSupport}) { return; }
${correlation}`
        })
      );
    }
    const outsideBit = grid
      ? `// Cells the cylinder needs (without the search margin) that lie outside the grid.
let outsideHalfExtent = vec3f(${halfDepth}) * abs(normal) + ${getWGSLFloatLiteral(this.props.radius)} * sqrt(max(vec3f(1.0) - normal * normal, vec3f(0.0)));
let outsideDisplacement = core - vec3f(${grid.origin.map(getWGSLFloatLiteral).join(',')});
let outsideLower = floor(getPointCloudQuotient3(outsideDisplacement - outsideHalfExtent, ${getWGSLFloatLiteral(grid.cellSize)}));
let outsideUpper = floor(getPointCloudQuotient3(outsideDisplacement + outsideHalfExtent, ${getWGSLFloatLiteral(grid.cellSize)}));
let outsideBit = select(0u, ${GPU_POINT_CLOUD_CHANGE_STATUS_GRID_INCOMPLETE}u, any(outsideLower < vec3f(0.0)) || any(outsideUpper > vec3f(${grid.dimensions.map(value => `${value - 1}.0`).join(',')})));`
      : 'let outsideBit = 0u;';
    const coreSettings = parameters
      ? createTransientView(graph, `${this.id}-core-settings`, 'float32x3', cores.length)
      : undefined;
    if (coreSettings) {
      // Precompute projection and support context to keep the final stage at eight storage
      // bindings even with resident parameters (two moment inputs, counts, settings, parameters,
      // and three outputs). The settings view has the same shape as cores.
      nodes.push(
        ...getPointCloudKernelNodes(graph, {
          id: `${this.id}-core-settings`,
          length: cores.length,
          inputs: {cores, normals, parameters: parameters!},
          outputs: {coreSettings},
          body: `let core = readCores(index); let normal = safeNormal(readNormals(index));
let valid = all(abs(core) <= vec3f(3.402823e38)) && dot(normal,normal) >= 0.5;
${outsideBit}
${registrationVarianceSource}
writeCoreSettings(index, vec3f(registrationVariance, f32(outsideBit), select(0.0, 1.0, valid)));`
        })
      );
    }
    nodes.push(
      ...getPointCloudKernelNodes(graph, {
        id: this.id,
        length: cores.length,
        inputs: {
          referenceMoments: moments.reference,
          comparisonMoments: moments.comparison,
          counts,
          ...(coreSettings ? {coreSettings} : {cores, normals}),
          ...(parameters ? {parameters} : {})
        },
        outputs: {changes, roughness, status},
        declarations:
          (samplingCovariance ? POINT_CLOUD_CHANGE_SAMPLING_VARIANCE_WGSL : '') +
          getChangeUncertaintyWGSL(this.props.uncertaintyCombination === 'quadrature'),
        body: `${coreSettings ? 'let settings = readCoreSettings(index);' : 'let core = readCores(index); let normal = safeNormal(readNormals(index));'}
writeChanges(index,vec3f(0.0)); writeRoughness(index,vec3f(0.0));
if (${coreSettings ? 'settings.z == 0.0' : '!all(abs(core) <= vec3f(3.402823e38)) || dot(normal,normal) < 0.5'}) { writeStatus(index,${GPU_POINT_CLOUD_CHANGE_STATUS_INVALID_CORE}u); return; }
${coreSettings ? 'let outsideBit = u32(settings.y);' : outsideBit}
let referenceCount = readCounts(index*2u); let comparisonCount = readCounts(index*2u+1u);
if (referenceCount < ${minimumSupport} || comparisonCount < ${minimumSupport}) { writeStatus(index,${GPU_POINT_CLOUD_CHANGE_STATUS_INSUFFICIENT_SUPPORT}u | outsideBit); return; }
let referenceMean = readReferenceMoments(index*3u); let comparisonMean = readComparisonMoments(index*3u);
let referenceVarianceValue = max(readReferenceMoments(index*3u+1u) / f32(referenceCount - 1u),0.0);
let comparisonVarianceValue = max(readComparisonMoments(index*3u+1u) / f32(comparisonCount - 1u),0.0);
let referenceSamplingVariance = ${samplingCovariance ? `getEpochSamplingVariance(${parameters ? 'bitcast<f32>(readParameters(9u))' : getWGSLFloatLiteral(samplingCovariance.referenceVariance)},readReferenceMoments(index*3u+2u),referenceCount)` : 'referenceVarianceValue/f32(referenceCount)'};
let comparisonSamplingVariance = ${samplingCovariance ? `getEpochSamplingVariance(${parameters ? 'bitcast<f32>(readParameters(10u))' : getWGSLFloatLiteral(samplingCovariance.comparisonVariance)},readComparisonMoments(index*3u+2u),comparisonCount)` : 'comparisonVarianceValue/f32(comparisonCount)'};
${coreSettings ? 'let registrationVariance = settings.x;' : registrationVarianceSource}
// Reject nonfinite components before rebiasing their exponents.
if (any((bitcast<vec4u>(vec4f(referenceVarianceValue,comparisonVarianceValue,referenceSamplingVariance,comparisonSamplingVariance)) & vec4u(0x7f800000u)) == vec4u(0x7f800000u)) ||
    (bitcast<u32>(registrationVariance) & 0x7f800000u) == 0x7f800000u) {
  writeStatus(index,${GPU_POINT_CLOUD_CHANGE_STATUS_NONFINITE_UNCERTAINTY}u | outsideBit); return;
}
let detection=${parameters ? 'bitcast<f32>(readParameters(2u))' : getWGSLFloatLiteral(this.props.confidenceMultiplier ?? 1.96)}*getChangeUncertainty(referenceSamplingVariance,comparisonSamplingVariance,registrationVariance);
let difference = comparisonMean - referenceMean;
// A finite input can still overflow a published confidence interval.
if (any((bitcast<vec4u>(vec4f(detection,difference,difference-detection,difference+detection)) & vec4u(0x7f800000u)) == vec4u(0x7f800000u))) {
  writeStatus(index,${GPU_POINT_CLOUD_CHANGE_STATUS_NONFINITE_UNCERTAINTY}u | outsideBit); return;
}
writeChanges(index,vec3f(difference,difference-detection,difference+detection));
writeRoughness(index,vec3f(sqrt(referenceVarianceValue),sqrt(comparisonVarianceValue),detection)); writeStatus(index,${GPU_POINT_CLOUD_CHANGE_STATUS_VALID}u | outsideBit);`
      })
    );
    return nodes;
  }
}
