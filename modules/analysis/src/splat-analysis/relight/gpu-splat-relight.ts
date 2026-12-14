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
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSplatTransformReductionNodeCount} from '../operations/gpu-splat-transform-validity';
import {
  createRelightApproximationNode,
  createRelightPreparationNode,
  createRelightShadingNode,
  createRelightStatusNode
} from './splat-relight-kernels';
import {GPU_SPLAT_RELIGHT_PARAMETER_LENGTH, SPLAT_RELIGHT_ID} from './splat-relight-parameters';

const STATUS_FIELDS = [
  'candidateOverflow',
  'inputIncomplete',
  'invalidCount',
  'approximation'
] as const;
const INPUT_STATUS_FIELDS = [
  'candidateOverflow',
  'complete',
  'approximation',
  'invalidCount'
] as const;
const PREPARED_ROW_BYTES = 4 * Float32Array.BYTES_PER_ELEMENT;

/** The largest RGBA binding and the prepared rows must each fit the portable 128 MiB limit. */
export const GPU_SPLAT_RELIGHT_MAXIMUM_ROWS =
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE / PREPARED_ROW_BYTES;

type RelightInputStatus = Required<Pick<GPUBoundedResultStatusPort, 'candidateOverflow'>> &
  Pick<GPUBoundedResultStatusPort, 'complete' | 'approximation' | 'invalidCount'>;

type PackedVisibility = {
  /** One on a usable query row, zero on a missing or truncated query. */
  validity: GraphDataView<'uint32'>;
  /** Upstream candidate loss, plus optional completeness, approximation and diagnostic invalid count. */
  status: RelightInputStatus;
};

/** Visibility ports from a single direction, unit weight, and incidence 'none'. */
export type GPUSplatRelightSolarInput = PackedVisibility & {
  /** In [0, 1]. Connect exposures from GPUSplatSolarExposure for the same sun direction and row order. */
  exposures: GraphDataView<'float32'>;
};

/** Visibility ports from GPUSplatSkyViewFactor with cosine weighting and the same normals. */
export type GPUSplatRelightSkyInput = PackedVisibility & {
  /** Normalized, cosine-weighted integral of the visible sky in [0, 1]. */
  skyViewFactors: GraphDataView<'float32'>;
};

/** Caller-owned packed colors and diagnostics in Gaussian row order. */
export type GPUSplatRelightOutput = {
  /** Linear float32 RGBA, with source alpha preserved. Missing rows contain [NaN, NaN, NaN, 0]. */
  colors: GraphDataView<'float32x4'>;
  /** One for a shaded row, zero for masked, invalid or unusable visibility rows. */
  validity: GraphDataView<'uint32'>;
  /** One-row uint32 words, rewritten even for an empty batch. */
  status: Required<
    Pick<GPUBoundedResultStatusPort, 'candidateOverflow' | 'invalidCount' | 'approximation'>
  > & {
    /** One when a supplied upstream completeness certificate is other than one. */
    inputIncomplete: GraphDataView<'uint32'>;
  };
};

type MaterialInputs = {
  /** Linear base color and alpha in [0, 1]. */
  albedo: GraphDataView<'float32x4'>;
  /** Local Gaussian centres for perspective view directions. */
  positions: GraphDataView<'float32x3'>;
  /** Perceptual roughness in [0, 1], default 0.5, clamped below at 1/16. */
  roughness?: GraphDataView<'float32'>;
  /** Metallic fraction in [0, 1], default 0. */
  metallic?: GraphDataView<'float32'>;
  colors?: never;
};

type RatioInputs = {
  /** Captured linear RGB in [0, 65536] and alpha in [0, 1]. */
  colors: GraphDataView<'float32x4'>;
  albedo?: never;
  positions?: never;
  roughness?: never;
  metallic?: never;
};

/** Row-aligned inputs and caller-owned destinations of {@link GPUSplatRelight}. */
export type GPUSplatRelightProps = (MaterialInputs | RatioInputs) & {
  /** Contributor and graph node ID prefix. */
  id?: string;
  /** Local Cartesian scene with +z up, using planar/native coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Oriented scene-space normals, one per Gaussian. The kernel normalizes each. */
  normals: GraphDataView<'float32x3'>;
  /** Preserve the normal producer's batch status when mapping normals to the Gaussian rows. */
  normalStatus?: RelightInputStatus;
  /** Nonzero keeps a row. May carry the validity of row-aligned normals or captured colors. */
  mask?: GraphDataView<'uint32'>;
  /** Direct visibility; omission assumes an unoccluded sun. */
  solarExposure?: GPUSplatRelightSolarInput;
  /** Diffuse sky visibility; omission uses the analytic clear upper hemisphere. */
  skyView?: GPUSplatRelightSkyInput;
  /** Live light and camera parameters, packed by getGPUSplatRelightParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Outputs disjoint from all inputs and each other. */
  output: GPUSplatRelightOutput;
};

/** @internal Validated, snapshotted binding plan for the relight kernels. */
export type SplatRelightPlan = Pick<
  GPUSplatRelightProps,
  | 'normals'
  | 'normalStatus'
  | 'mask'
  | 'positions'
  | 'roughness'
  | 'metallic'
  | 'solarExposure'
  | 'skyView'
  | 'parameters'
  | 'output'
> & {
  id: string;
  rowCount: number;
  sourceColors: GraphDataView<'float32x4'>;
  material: boolean;
};

type NamedViews = Readonly<Record<string, GraphDataView | undefined>>;

function validatePackedView(
  id: string,
  path: string,
  view: GraphDataView | undefined,
  format: 'float32' | 'float32x3' | 'float32x4' | 'uint32',
  length: number
): asserts view is GraphDataView {
  validateRequirement(id, view != null, `${path} must be one packed ${format} view`);
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}

function captureVisibility<Column extends 'exposures' | 'skyViewFactors'>(
  id: string,
  path: string,
  input: (PackedVisibility & Record<Column, GraphDataView<'float32'>>) | undefined,
  column: Column,
  rowCount: number
) {
  if (input === undefined) return undefined;
  validateRequirement(
    id,
    input !== null && typeof input === 'object',
    `${path} must be given as an object`
  );
  const fields = captureConstructionFields(input, ['validity', 'status']);
  const values = input[column];
  validatePackedView(id, `${path}.${column}`, values, 'float32', rowCount);
  validatePackedView(id, `${path}.validity`, fields.validity, 'uint32', rowCount);
  const status = captureRelightInputStatus(id, `${path}.status`, fields.status);
  return {values, validity: fields.validity, status};
}

function captureRelightInputStatus(id: string, path: string, input: RelightInputStatus) {
  validateRequirement(
    id,
    input !== null && typeof input === 'object',
    `${path} must be given as an object`
  );
  const status = captureWritableStatusFields(id, input, INPUT_STATUS_FIELDS, path);
  validatePackedView(id, `${path}.candidateOverflow`, status.candidateOverflow, 'uint32', 1);
  for (const field of ['complete', 'approximation', 'invalidCount'] as const) {
    if (status[field] !== undefined) {
      validatePackedView(id, `${path}.${field}`, status[field], 'uint32', 1);
    }
  }
  return status;
}

function getBoundStatusViews(path: string, status: RelightInputStatus | undefined): NamedViews {
  return {
    [`${path}.candidateOverflow`]: status?.candidateOverflow,
    [`${path}.complete`]: status?.complete,
    [`${path}.approximation`]: status?.approximation
  };
}

/**
 * Shades one Gaussian per row in a +z-up Cartesian frame. Material mode uses diffuse Lambert
 * with dielectric Fresnel attenuation, plus isotropic GGX direct specular (correlated Smith
 * masking and Schlick Fresnel with dielectric F0 = 0.04). A normal facing away from the eye
 * emits black. Sky illumination is diffuse only. The cosine-weighted sky integral already
 * contains the normal tilt; an unobstructed upper hemisphere has factor (1 + normal.z) / 2.
 * The sun contributes only above the horizon and on the lit side. The horizon uses the uploaded
 * float32 z word. Direction components below float32 normalization precision may round to zero
 * in the cosine evaluation.
 *
 * Ratio mode uses captured linear RGB as diffuse reflectance times the assumed original
 * irradiance divided by pi. It multiplies captured RGB by the new-to-original diffuse factor
 * ratio. Original lighting is unoccluded; original factors below 1/1024 invalidate the row.
 * This estimate retains baked appearance errors and has no directional specular term.
 * Outputs keep linear HDR RGB and copy the input alpha. Convert encoded RGB before relighting.
 *
 * Per-frame: all view contents, including the parameters. Compile-time: id, spatialContext,
 * material versus ratio mode, view shapes/identities and optional view presence.
 * Use packed views and a local scene origin. The portable row cap is 8388608; actual aligned
 * bindings must also fit the device. The two row passes each use at most eight storage buffers.
 *
 * Masked rows are excluded from invalidCount. Invalid unmasked data, degenerate directions,
 * malformed parameters and unusable visibility increment invalidCount. Row validity certifies
 * local shading. candidateOverflow reports upstream capacity loss from normals or visibility,
 * and inputIncomplete flags any supplied upstream completeness certificate other than one.
 * Both are rewritten on every submission, including empty batches. The relighter's invalidCount
 * tallies its own rows. Upstream invalidCount remains a diagnostic of the producer that writes it.
 * Approximation is one in ratio mode, with sampled sky input, or with an upstream approximation.
 */
export class GPUSplatRelight implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound including the published reduction's passes. */
  readonly estimatedCommandNodeCount: number;

  private readonly plan: SplatRelightPlan;
  private readonly views: NamedViews;
  private readonly statusViews: NamedViews;

  constructor(props: GPUSplatRelightProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'normals',
      'normalStatus',
      'mask',
      'albedo',
      'colors',
      'positions',
      'roughness',
      'metallic',
      'solarExposure',
      'skyView',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? SPLAT_RELIGHT_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    const {normals, mask, albedo, colors, positions, roughness, metallic, parameters} = fields;
    const rowCount = normals?.length ?? 0;
    validatePackedView(id, 'normals', normals, 'float32x3', rowCount);
    validateCapacity(
      id,
      'normals.length',
      rowCount,
      0,
      GPU_SPLAT_RELIGHT_MAXIMUM_ROWS,
      'GPU_SPLAT_RELIGHT_MAXIMUM_ROWS'
    );
    validateRequirement(
      id,
      (albedo !== undefined) !== (colors !== undefined),
      'exactly one of albedo and colors must be given'
    );
    const material = albedo !== undefined;
    const sourceColors = albedo ?? colors;
    const sourceName = material ? 'albedo' : 'colors';
    validatePackedView(id, sourceName, sourceColors, 'float32x4', rowCount);
    if (material) {
      validatePackedView(id, 'positions', positions, 'float32x3', rowCount);
    } else {
      validateRequirement(
        id,
        positions === undefined && roughness === undefined && metallic === undefined,
        'positions, roughness and metallic require albedo'
      );
    }
    if (roughness !== undefined)
      validatePackedView(id, 'roughness', roughness, 'float32', rowCount);
    if (metallic !== undefined) validatePackedView(id, 'metallic', metallic, 'float32', rowCount);
    if (mask !== undefined) validatePackedView(id, 'mask', mask, 'uint32', rowCount);
    validatePackedView(id, 'parameters', parameters, 'float32', GPU_SPLAT_RELIGHT_PARAMETER_LENGTH);
    const normalStatus =
      fields.normalStatus === undefined
        ? undefined
        : captureRelightInputStatus(id, 'normalStatus', fields.normalStatus);
    const solar = captureVisibility(
      id,
      'solarExposure',
      fields.solarExposure,
      'exposures',
      rowCount
    );
    const sky = captureVisibility(id, 'skyView', fields.skyView, 'skyViewFactors', rowCount);
    const solarExposure = solar && {
      exposures: solar.values,
      validity: solar.validity,
      status: solar.status
    };
    const skyView = sky && {skyViewFactors: sky.values, validity: sky.validity, status: sky.status};

    validateRequirement(id, fields.output != null, 'output must be given');
    const outputFields = captureConstructionFields(fields.output, ['colors', 'validity', 'status']);
    validateRequirement(
      id,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must be given as an object'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};
    validatePackedView(id, 'output.colors', output.colors, 'float32x4', rowCount);
    validatePackedView(id, 'output.validity', output.validity, 'uint32', rowCount);
    for (const field of STATUS_FIELDS) {
      validatePackedView(id, `output.status.${field}`, status[field], 'uint32', 1);
    }
    const statusInputs = {
      ...getBoundStatusViews('normalStatus', normalStatus),
      ...getBoundStatusViews('solarExposure.status', solarExposure?.status),
      ...getBoundStatusViews('skyView.status', skyView?.status)
    };
    const inputs = {
      normals,
      mask,
      [sourceName]: sourceColors,
      positions,
      roughness,
      metallic,
      parameters,
      'solarExposure.exposures': solarExposure?.exposures,
      'solarExposure.validity': solarExposure?.validity,
      'skyView.skyViewFactors': skyView?.skyViewFactors,
      'skyView.validity': skyView?.validity,
      'normalStatus.invalidCount': normalStatus?.invalidCount,
      'solarExposure.status.invalidCount': solarExposure?.status.invalidCount,
      'skyView.status.invalidCount': skyView?.status.invalidCount,
      ...statusInputs
    };
    const shadingOutputs = {'output.colors': output.colors, 'output.validity': output.validity};
    const lossOutputs = {
      'output.status.candidateOverflow': status.candidateOverflow,
      'output.status.inputIncomplete': status.inputIncomplete
    };
    const statusOutputs = {
      ...lossOutputs,
      'output.status.invalidCount': status.invalidCount,
      'output.status.approximation': status.approximation
    };
    const outputs = {...shadingOutputs, ...statusOutputs};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    if (rowCount > 0) {
      validateDisjointWritableViews(id, shadingOutputs, {strictAlignedBindings: true});
    }
    validateDisjointWritableViews(id, lossOutputs, {strictAlignedBindings: true});
    this.views = {...inputs, ...outputs};
    this.statusViews = {...statusInputs, ...statusOutputs};
    this.plan = {
      id,
      rowCount,
      normals,
      normalStatus,
      mask,
      sourceColors,
      material,
      positions,
      roughness,
      metallic,
      solarExposure,
      skyView,
      parameters,
      output
    };
    this.estimatedCommandNodeCount =
      rowCount === 0 ? 3 : 4 + getSplatTransformReductionNodeCount(rowCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, rowCount, output} = this.plan;
    if (rowCount === 0) {
      validateGraphViewsBelongToGraph(id, graph, Object.values(this.views));
      validateGraphChunkBindingRanges(graph, id, this.statusViews);
      return [
        createRelightStatusNode(graph, this.plan),
        createRelightApproximationNode(graph, this.plan),
        createFillNode(graph, {
          id: `${id}-clear-invalid`,
          operation: 'GPUSplatRelight',
          view: output.status.invalidCount,
          type: 'u32',
          value: '0u'
        })
      ];
    }

    validateGraphChunkBindingRanges(graph, id, this.views);
    // The four-word preparation buffer is the largest transient binding.
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'preparedRows',
      rowCount * PREPARED_ROW_BYTES,
      'reduce the Gaussian row count'
    );
    const preparedRows = createTransientView(graph, `${id}-prepared-rows`, 'float32x4', rowCount);
    const invalidRows = createTransientView(graph, `${id}-invalid-rows`, 'uint32', rowCount);
    return [
      createRelightPreparationNode(graph, this.plan, preparedRows),
      createRelightShadingNode(graph, this.plan, preparedRows, invalidRows),
      ...new GPUReduction({
        id: `${id}-invalid-count`,
        input: invalidRows,
        output: output.status.invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      createRelightStatusNode(graph, this.plan),
      createRelightApproximationNode(graph, this.plan)
    ];
  }
}
