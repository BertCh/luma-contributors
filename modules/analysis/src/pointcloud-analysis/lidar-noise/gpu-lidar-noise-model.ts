// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUOverflowStatusPort,
  GPUStatusScalar,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createLidarNoiseCardinalityNode,
  createLidarNoiseClassifyNode,
  createLidarNoiseCompletenessNode,
  createLidarNoiseScatterNodes,
  type LidarNoisePlan,
  type LidarNoiseScratch
} from './lidar-noise-kernels';
import {
  GPU_LIDAR_NOISE_MAXIMUM_OUTPUT_CAPACITY,
  GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT,
  GPU_LIDAR_NOISE_MAXIMUM_RETURNS,
  GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT,
  GPU_LIDAR_NOISE_MAXIMUM_SUB_RAYS,
  GPU_LIDAR_NOISE_PARAMETER_LENGTH,
  LIDAR_NOISE_ID
} from './lidar-noise-parameters';

const OUTPUT_FORMATS = {
  ids: 'uint32',
  positions: 'float32x3',
  ranges: 'float32',
  intensities: 'float32',
  sourcePulseRows: 'uint32',
  returnNumbers: 'uint32'
} as const;
const INPUT_STATUS_FIELDS = [
  'candidateOverflow',
  'overflow',
  'unresolvedCount',
  'complete'
] as const;
const REQUIRED_OUTPUT_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete',
  'approximation'
] as const;
const OUTPUT_STATUS_FIELDS = [...REQUIRED_OUTPUT_STATUS_FIELDS, 'inputIncomplete'] as const;
// At 2^20 pulses, the published unsegmented GPUScan has at most three 256-wide levels,
// including the root, and at most two offset passes. Allow eight nodes for implementation overhead.
const SCAN_NODE_ALLOWANCE = 8;

/** Supported loss evidence from the clean ray pass. Pass only these fields. */
export type GPULidarNoiseModelInputStatus = GPUCandidateStatusPort &
  GPUCompletenessStatusPort &
  Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> &
  Partial<GPUOverflowStatusPort>;

/** Caller-owned scalars, rewritten on every submission. */
export type GPULidarNoiseModelStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof REQUIRED_OUTPUT_STATUS_FIELDS)[number]>
> & {
  /** One for unresolved upstream work or a failed upstream completeness certificate. */
  inputIncomplete?: GPUStatusScalar;
};

/** Compact points in pulse-row order, then one-based return order. Only [0, status.count) is live. */
export type GPULidarNoiseModelOutput = Omit<GPUCompactOutput, 'status'> & {
  /** Pulse IDs repeat when a pulse produces multiple returns. */
  ids: GraphDataView<'uint32'>;
  /** Scene position on the pulse axis at the noisy range. */
  positions: GraphDataView<'float32x3'>;
  /** Noisy range in local length units. */
  ranges: GraphDataView<'float32'>;
  /** Relative received intensity at the clean ranges, in the units of intensityScale. */
  intensities: GraphDataView<'float32'>;
  /** Zero-based row in the source pulse array, independent of the application ID. */
  sourcePulseRows: GraphDataView<'uint32'>;
  /** One-based group order among retained returns of this pulse, ranked by clean range. */
  returnNumbers: GraphDataView<'uint32'>;
  /**
   * requiredCount counts accepted returns after the per-pulse cap, before final capacity.
   * Final truncation sets overflow. Upstream capacity loss sets candidateOverflow.
   * Unresolved upstream work or a zero upstream certificate sets optional inputIncomplete
   * and clears complete independently of capacity loss. complete certifies the modeled result given the supplied loss evidence.
   * requiredCount describes the returns computed from the observed samples.
   * approximation is always one for the sampled footprint and simplified sensor response.
   */
  status: GPULidarNoiseModelStatus;
};

export type GPULidarNoiseModelProps = {
  /** Contributor and graph node ID prefix. Defaults to 'lidar-noise-model'. */
  id?: string;
  /** Local planar Cartesian coordinates with a common linear unit on all three axes. */
  spatialContext?: GPUSpatialContext;
  /** One stable, unique uint32 ID per pulse. The missing ID 0xffffffff emits no points. */
  pulseIds: GraphDataView<'uint32'>;
  /** Scene-frame nominal directions, one per pulse. Usable directions are normalized. */
  directions: GraphDataView<'float32x3'>;
  /** One clean distance per sub-ray in pulse-major order. A nonfinite range marks a miss. */
  ranges: GraphDataView<'float32'>;
  /** Packed (incidence cosine, normalized reflectance, off-axis angle in radians) for every sub-ray. */
  sampleAttributes: GraphDataView<'float32x3'>;
  /** Optional nonzero clean-hit mask, one row per sub-ray. In-aperture misses still count as samples. */
  mask?: GraphDataView<'uint32'>;
  /** Optional statuses from the clean ray pass. */
  inputStatus?: GPULidarNoiseModelInputStatus;
  /** uint32 view packed by getGPULidarNoiseParameterValues. */
  parameters: GraphDataView<'uint32'>;
  /** Number of equally weighted clean sub-rays supplied per pulse. */
  subRayCount: number;
  /** Maximum number of surviving range groups retained per pulse. */
  maximumReturns: number;
  /** Packed destinations of equal capacity, on distinct buffers disjoint from all inputs. */
  output: GPULidarNoiseModelOutput;
};

/**
 * Models a LiDAR sensor downstream of a clean ray pass. Trace equally weighted sub-rays covering
 * the aperture, and supply each ray's angle from its pulse axis (also for misses). Only rays at
 * or inside beamHalfAngleRadians participate. Rays with valid positive range and attributes are
 * sorted by clean range. A group includes the hits within rangeResolution of its nearest hit.
 *
 * Group retention is the mean of the per-hit products
 * (1 - incidenceDropout * (1 - incidence cosine)) * (1 - reflectanceDropout * (1 - reflectance)).
 * Hits with zero reflectance or zero incidence cosine have zero retention. Zero intensity scale
 * suppresses every return. The retained groups receive independent Gaussian range errors with
 * sigma = rangeSigmaIntercept + rangeSigmaSlope * mean clean range.
 * The noisy range is floored at GPU_LIDAR_NOISE_MINIMUM_RANGE. Group intensity is the sum of
 * intensityScale * reflectance * incidenceCosine / cleanRange^2 over its hits, divided by the
 * total in-aperture sub-ray count including misses. Positions lie along the nominal pulse axis.
 * Group order uses clean ranges even if noise crosses adjacent returns. Nearer retained groups
 * take precedence at maximumReturns. Philox is addressed by seed, pulse ID and clean group
 * ordinal, so reordering pulses preserves each pulse's draws.
 *
 * Per-frame: contents of all bound views, including the packed calibration and scanner origin.
 * Compile-time: id, spatialContext, subRayCount, maximumReturns, view identities and shapes,
 * pulse count, output capacity, and which optional views are present.
 *
 * Each nonfinite or out-of-range sample is a miss. Bad angles are outside the footprint. A
 * direction with nonfinite components or largest absolute component below the minimum normal
 * float32 suppresses its pulse. Valid ranges are in [1e-4, 1e7] local units (float32 bounds) and
 * valid cosines and reflectances are in [0, 1]. Supply the parameter packer's words on every run.
 * Use coordinates close to the scanner to retain float32 range resolution.
 */
export class GPULidarNoiseModel implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly plan: LidarNoisePlan;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPULidarNoiseModelProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'pulseIds',
      'directions',
      'ranges',
      'sampleAttributes',
      'mask',
      'inputStatus',
      'parameters',
      'subRayCount',
      'maximumReturns',
      'output'
    ]);
    const id = captured.id ?? LIDAR_NOISE_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      captured.spatialContext,
      {coordinateSpaces: ['planar'], metrics: ['native']}
    );

    const {
      pulseIds,
      directions,
      ranges,
      sampleAttributes,
      mask,
      parameters,
      subRayCount,
      maximumReturns
    } = captured;
    validateCapacity(id, 'subRayCount', subRayCount, 1, GPU_LIDAR_NOISE_MAXIMUM_SUB_RAYS);
    validateCapacity(
      id,
      'maximumReturns',
      maximumReturns,
      1,
      Math.min(GPU_LIDAR_NOISE_MAXIMUM_RETURNS, subRayCount)
    );
    validateSinglePackedView(pulseIds, ['uint32'], `${id} pulseIds`, id);
    validateCapacity(
      id,
      'pulseIds.length',
      pulseIds.length,
      0,
      GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT
    );
    const sampleCount = pulseIds.length * subRayCount;
    validateMaximumCount(
      id,
      'pulseIds.length * subRayCount',
      sampleCount,
      GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT
    );
    validateSinglePackedView(directions, ['float32x3'], `${id} directions`, id);
    validateViewLength(id, 'directions', directions, pulseIds.length);
    validateSinglePackedView(ranges, ['float32'], `${id} ranges`, id);
    validateViewLength(id, 'ranges', ranges, sampleCount);
    validateSinglePackedView(sampleAttributes, ['float32x3'], `${id} sampleAttributes`, id);
    validateViewLength(id, 'sampleAttributes', sampleAttributes, sampleCount);
    if (mask !== undefined) {
      validateSinglePackedView(mask, ['uint32'], `${id} mask`, id);
      validateViewLength(id, 'mask', mask, sampleCount);
    }
    validateSinglePackedView(parameters, ['uint32'], `${id} parameters`, id);
    validateViewLength(id, 'parameters', parameters, GPU_LIDAR_NOISE_PARAMETER_LENGTH);

    validateRequirement(
      id,
      captured.inputStatus === undefined ||
        (captured.inputStatus !== null && typeof captured.inputStatus === 'object'),
      'inputStatus must contain named one-row uint32 views when supplied'
    );
    if (captured.inputStatus !== undefined) {
      validateStatusFields(
        id,
        captured.inputStatus,
        INPUT_STATUS_FIELDS,
        name =>
          `inputStatus.${String(name)} is not a supported status view (allowed: ${INPUT_STATUS_FIELDS.join(', ')})`
      );
    }
    const inputStatus =
      captured.inputStatus === undefined
        ? undefined
        : captureConstructionFields(captured.inputStatus, INPUT_STATUS_FIELDS);
    const inputViews: Record<string, GraphDataView | undefined> = {
      pulseIds,
      directions,
      ranges,
      sampleAttributes,
      mask,
      parameters
    };
    for (const name of INPUT_STATUS_FIELDS) {
      const view = inputStatus?.[name];
      if (view === undefined) continue;
      const path = `inputStatus.${name}`;
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`, id);
      validateViewLength(id, path, view, 1);
      inputViews[path] = view;
    }

    validateRequirement(id, Boolean(captured.output), 'output must contain packed destinations');
    const outputFields = captureConstructionFields(captured.output, [
      'ids',
      'positions',
      'ranges',
      'intensities',
      'sourcePulseRows',
      'returnNumbers',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(outputFields.status),
      'output.status must contain named one-row uint32 views'
    );
    validateStatusFields(
      id,
      outputFields.status,
      OUTPUT_STATUS_FIELDS,
      name =>
        `output.status.${String(name)} is not a supported status view (allowed: ${OUTPUT_STATUS_FIELDS.join(', ')})`
    );
    const status = captureConstructionFields(outputFields.status, OUTPUT_STATUS_FIELDS);
    const output = {...outputFields, status};
    validateCompactOutput(id, output);
    const capacity = output.ids.length;
    validateCapacity(id, 'output.ids.length', capacity, 0, GPU_LIDAR_NOISE_MAXIMUM_OUTPUT_CAPACITY);
    const outputViews: Record<string, GraphDataView> = {};
    for (const name of Object.keys(OUTPUT_FORMATS) as (keyof typeof OUTPUT_FORMATS)[]) {
      const path = `output.${name}`;
      const view = output[name];
      validateSinglePackedView(view, [OUTPUT_FORMATS[name]], `${id} ${path}`, id);
      validateViewLength(id, path, view, capacity);
      outputViews[path] = view;
    }
    for (const name of OUTPUT_STATUS_FIELDS) {
      const path = `output.status.${name}`;
      const view = status[name];
      if (view === undefined) {
        validateRequirement(id, name === 'inputIncomplete', `${path} must be one packed view`);
        continue;
      }
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`, id);
      validateViewLength(id, path, view, 1);
      outputViews[path] = view;
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const precedingOutputs: Record<string, GraphDataView> = {};
    for (const [name, view] of Object.entries(outputViews)) {
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, precedingOutputs);
      precedingOutputs[name] = view;
    }

    this.plan = {
      id,
      pulseIds,
      directions,
      ranges,
      sampleAttributes,
      mask,
      inputStatus,
      parameters,
      subRayCount,
      maximumReturns,
      output
    };
    this.views = {...inputViews, ...outputViews};
    this.estimatedCommandNodeCount =
      pulseIds.length === 0 ? 2 : 3 + SCAN_NODE_ALLOWANCE + (capacity === 0 ? 0 : 2);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares footprint classification, an exclusive GPU scan and stable compact publication. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const plan = this.plan;
    const pulseCount = plan.pulseIds.length;
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    if (pulseCount === 0) {
      return [
        createLidarNoiseCardinalityNode(graph, plan, undefined),
        createLidarNoiseCompletenessNode(graph, plan)
      ];
    }

    const echoCount = pulseCount * plan.maximumReturns;
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'maximumReturns echo scratch',
      echoCount * 2 * Float32Array.BYTES_PER_ELEMENT,
      'reduce pulseIds.length or maximumReturns'
    );
    // The counts and offsets are the same size as the preflighted pulseIds input and smaller
    // than the echo scratch. The scan's intermediate count views are smaller still.
    const scratch: LidarNoiseScratch = {
      counts: createTransientView(graph, `${this.id}-counts`, 'uint32', pulseCount),
      offsets: createTransientView(graph, `${this.id}-offsets`, 'uint32', pulseCount),
      echoes: createTransientView(graph, `${this.id}-echoes`, 'float32x2', echoCount)
    };
    const scan = new GPUScan({
      id: `${this.id}-scan`,
      input: scratch.counts,
      output: scratch.offsets
    });
    return [
      createLidarNoiseClassifyNode(graph, plan, scratch),
      ...scan.getCommandNodes(graph),
      createLidarNoiseCardinalityNode(graph, plan, scratch),
      createLidarNoiseCompletenessNode(graph, plan),
      ...(plan.output.ids.length > 0 ? createLidarNoiseScatterNodes(graph, plan, scratch) : [])
    ];
  }
}
