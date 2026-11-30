// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPUCandidateStatusPort} from '../../analysis-core/contracts/status';
import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {WGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getSplatCompositeNodes,
  prepareSplatComposite,
  validateSplatCompositeThreshold,
  type SplatCompositePlan
} from './splat-composite-nodes';
import {snapshotSplatFrameStatus, type GPUSplatFramePort} from './splat-frame-port';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA} from './splat-limits';
import {validateSplatWritableStatus, type GPUSplatScene} from './splat-scene';

const IDENTIFIER = 'gpu-splat-attribute-raster';
const ATTRIBUTE_FORMATS = ['float32', 'float32x2', 'float32x3', 'float32x4'] as const;
const STATUS_FIELDS = ['candidateOverflow'] as const;
/** A packed float32 vector and its WGSL type support up to four components. */
const MAXIMUM_ATTRIBUTE_COMPONENTS = 4;
type AttributeView = GraphDataView<(typeof ATTRIBUTE_FORMATS)[number]>;

// Compensate both ranges with the shared integer-recovered addition error. At most 2^16
// terms of magnitude <= 2^111 fit in the regular sum. Larger attributes are scaled by
// 2^-16, so even one full tile of float32 maxima fits in the scaled sum. Keeping the
// regular sum in its own units preserves small terms when large terms cancel.
const ATTRIBUTE_SUM_WGSL = /* wgsl */ `
struct SplatAttributeAccumulator {
  regular: vec2f,
  scaled: vec2f,
  minimum: f32,
  maximum: f32,
}

fn addSplatAttributeValue(
  accumulator: ptr<function, SplatAttributeAccumulator>, value: f32, weight: f32
) {
  if (abs(value) > 0x1p111f) {
    addSplatCompensated(&(*accumulator).scaled, (value * 0x1p-16f) * weight);
  } else {
    addSplatCompensated(&(*accumulator).regular, value * weight);
  }
  (*accumulator).minimum = min((*accumulator).minimum, value);
  (*accumulator).maximum = max((*accumulator).maximum, value);
}

fn getSplatAttributeResult(
  accumulator: SplatAttributeAccumulator, divisor: f32, normalize: bool
) -> f32 {
  if (getSplatCompensated(accumulator.scaled) == 0.0) {
    let value = getSplatCompensated(accumulator.regular) / divisor;
    if (normalize) { return clamp(value, accumulator.minimum, accumulator.maximum); }
    return value;
  }

  var combined = accumulator.scaled;
  addSplatCompensated(&combined, accumulator.regular.x * 0x1p-16f);
  addSplatCompensated(&combined, accumulator.regular.y * 0x1p-16f);
  let scaled = getSplatCompensated(combined) / divisor;
  if (normalize) {
    // Rounding must preserve the convex range of a weighted mean. Clamp before restoring
    // the scale so division rounding at the float32 maximum cannot overflow the result.
    return clamp(scaled, accumulator.minimum * 0x1p-16f, accumulator.maximum * 0x1p-16f)
      * 0x1p16f;
  }
  if (abs(scaled) > 0x1.fffffep111f) {
    var nonfiniteWord = 0x7fc00000u;
    return bitcast<f32>(nonfiniteWord);
  }
  return scaled * 0x1p16f;
}
`;

/** Float32 words in the packed settings, in minimum alpha and minimum opacity order. */
export const GPU_SPLAT_ATTRIBUTE_RASTER_PARAMETER_LENGTH = 2;

/** Validity bit 0. A positive weight contributed and the pixel meets the minimum opacity. */
export const GPU_SPLAT_ATTRIBUTE_RASTER_VALID = 1;
/** Validity bit 1. A positive-weight splat had at least one nonfinite attribute component. */
export const GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE = 2;
/** Validity bit 2. Blending arithmetic produced a nonfinite value, so the tuple was filled with zero. */
export const GPU_SPLAT_ATTRIBUTE_RASTER_NONFINITE_RESULT = 4;
/** Validity bit 3. An attribute was requested and the pixel has no usable finite attribute weight. */
export const GPU_SPLAT_ATTRIBUTE_RASTER_NO_USABLE_ATTRIBUTE = 8;

/** Runtime alpha and opacity thresholds for {@link GPUSplatAttributeRaster}. */
export type GPUSplatAttributeRasterSettings = {
  /** Smallest qualifying alpha, in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest valid accumulated opacity, in [0, 1]. Defaults to 1 / 255. */
  minimumOpacity?: number;
};

/** Packs the two thresholds for a float32 GPUParameterBuffer. */
export function getGPUSplatAttributeRasterParameterValues(
  settings: GPUSplatAttributeRasterSettings = {}
): Float32Array {
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const minimumOpacity = settings.minimumOpacity ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  validateSplatCompositeThreshold(IDENTIFIER, 'minimumAlpha', minimumAlpha);
  validateSplatCompositeThreshold(IDENTIFIER, 'minimumOpacity', minimumOpacity);
  return new Float32Array([minimumAlpha, minimumOpacity]);
}

/** Caller-owned packed rasters with width * height rows, row-major with row 0 at the top. */
export type GPUSplatAttributeRasterOutput = {
  /** Blended values, in the attribute's format. Required when supplying an attribute. */
  values?: AttributeView;
  /** Binary mask for values. One for a usable blend, including measured zero. Requires values. */
  valueValidity?: GraphDataView<'uint32'>;
  /** Largest positive blending weight, using capped alpha for slices. Missing row is 0xffffffff. */
  dominantRows?: GraphDataView<'uint32'>;
  /** Semantic class of the dominant row. Missing row or class is 0xffffffff. */
  dominantSemanticIds?: GraphDataView<'uint32'>;
  /** Fraction of all positive weight in the dominant class. Zero when there is no class. */
  semanticWeight?: GraphDataView<'float32'>;
  /**
   * Zero without positive weight or below minimumOpacity. Otherwise bit 0 marks opacity
   * validity and bits 1 through 3 carry the attribute diagnostics above. Use valueValidity
   * as the mask for values in raster consumers.
   */
  validity: GraphDataView<'uint32'>;
  /** candidateOverflow is 1 for frame loss or any tile longer than the traversal cap. */
  status: Required<Pick<GPUCandidateStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

/** Frame, optional row attributes and settings for {@link GPUSplatAttributeRaster}. */
export type GPUSplatAttributeRasterProps = GPUSplatAttributeRasterSettings & {
  /** Optional graph node ID prefix. */
  id?: string;
  /** Frame of a local Cartesian splat scene. */
  frame: GPUSplatFramePort;
  /** Only semanticIds is read, and only when dominantSemanticIds is requested. */
  scene?: Pick<GPUSplatScene, 'semanticIds'>;
  /** Packed value for each frame row, in scene row order. Supply together with output.values. */
  attribute?: AttributeView;
  /** Components of each attribute and value row, from 1 to 4. Defaults to 1. */
  components?: 1 | 2 | 3 | 4;
  /** Divide by finite-attribute weight ('opacity', default), or write the premultiplied sum ('none'). */
  normalization?: 'opacity' | 'none';
  /** Packed float32 thresholds. When supplied, they override both literal threshold props. */
  parameters?: GraphDataView<'float32'>;
  /** Maximum listed rows inspected per pixel in each walk. Defaults to 4096. */
  maximumTileSplats?: number;
  /** Requested outputs. Supply at least values, dominantRows or dominantSemanticIds. */
  output: GPUSplatAttributeRasterOutput;
};

/**
 * Rasterizes an attribute, dominant splat identity or semantic class at each pixel centre of a
 * perspective, orthographic or slice frame. With alpha from the frame conic, ordered cameras use
 * weight w = T * alpha, opacity = 1 - T, and stop when T < 1e-4. Slices use w = alpha with
 * T = prod(1 - alpha) for opacity and no early termination. Alpha is capped at 0.99. On slices,
 * Coverage's alphaSum sums these capped alphas. CrossSection's fieldDensity and dominantFieldRows
 * use the uncapped Gaussian field. The float32 value is sum(w * a)
 * over finite attribute rows, divided by their sum(w) for 'opacity' normalization. Nonfinite
 * attributes still occlude and compete for dominance, but set bit 1 of the validity word.
 * The largest positive weight wins, comparing the two-word weights before rounding. Weight ties
 * go to nearer depth (absolute plane distance for slices), then lower row index. Semantic
 * confidence is sum(w for the winning class) / sum(w).
 * It uses the same bounded walk a second time and needs no per-pixel class table.
 *
 * Per-frame: frame and requested column contents, parameters contents (minimumAlpha and
 * minimumOpacity), and the output contents the graph rewrites. Compile-time: frame kind and
 * dimensions, tile size and row count, packed view shapes and identities, components,
 * normalization, maximumTileSplats, requested outputs and id. Literal fallback thresholds
 * initialize graph-owned parameter storage with the same walk shader as caller-owned parameters.
 *
 * Limits: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds float32 pixel coordinates and
 * addressing. GPU_SPLAT_MAXIMUM_TILE_SIZE (64) bounds the tile edge.
 * GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536) bounds serial work per walk. MAXIMUM_ATTRIBUTE_COMPONENTS
 * (4) bounds packed vector width. The full configuration uses at most eight storage bindings in
 * a dispatch. Each binding must fit the target device's storage binding size.
 *
 * Pixels without positive weight or below minimumOpacity have validity zero, float outputs zero
 * and identities 0xffffffff. The inclusive threshold uses the shared two-word transparency.
 * A packed float32 cutoff of 0.99 means decimal 0.99. A finite walk cannot reach a cutoff of one.
 * Other pixels set validity bit 0. A requested attribute with no usable weight in the normal
 * float32 range is filled with zero and sets bit 3. A nonfinite result is filled with zero
 * and sets bit 2. Bounded compensated sums preserve small signed residuals. Normalized sums
 * divide before restoring the magnitude of large values and are bounded by the sample range.
 * Optional valueValidity is one only when a usable numeric tuple was written. A separate pass
 * publishes it from the validity word so the main walk stays within eight storage bindings.
 * A missing dominant class has confidence zero. Missing classes still contribute to total weight.
 * Masked, invalid and culled scene rows were excluded by the frame. candidateOverflow is rewritten
 * every run and marks frame pair or projection loss or traversal truncation. Truncated results are written.
 *
 * Single packed views only. The frame supplies the local Cartesian coordinate model. The
 * contributor performs no reprojection, semantic voting, colour rendering or readback.
 */
export class GPUSplatAttributeRaster implements GPUCommandNodeProducer {
  /** Contributor and graph node ID prefix. */
  readonly id: string;
  /** Number of command nodes declared for the configured views and cap. */
  readonly estimatedCommandNodeCount: number;

  private readonly primaryPlan: SplatCompositePlan;
  private readonly semanticPlan?: SplatCompositePlan;
  private readonly semanticGather?: {bindings: WGSLKernelBinding[]; body: string};
  private readonly valueValidityBindings?: WGSLKernelBinding[];
  private readonly attributeInputs: readonly (GraphDataView | undefined)[];

  /** Validates and snapshots settings and view identities. */
  constructor(props: GPUSplatAttributeRasterProps) {
    const {
      id = IDENTIFIER,
      frame: frameInput,
      scene,
      attribute,
      components = 1,
      normalization = 'opacity',
      minimumAlpha,
      minimumOpacity = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
      maximumTileSplats,
      parameters,
      output
    } = snapshotConstructionFields(props, [
      'id',
      'frame',
      'scene',
      'attribute',
      'components',
      'normalization',
      'minimumAlpha',
      'minimumOpacity',
      'maximumTileSplats',
      'parameters',
      'output'
    ]);
    this.id = id;
    validateRequirement(id, frameInput != null, 'frame must be given');
    const frameFields = snapshotConstructionFields(frameInput, [
      'cameraKind',
      'width',
      'height',
      'tileSize',
      'rowCount',
      'cameraParameters',
      'records',
      'tileOffsets',
      'pairRows',
      'status'
    ]);
    const frame = {
      ...frameFields,
      status: snapshotSplatFrameStatus(id, frameFields.status)
    };
    validateRequirement(id, output != null, 'output must be given');
    const {
      values,
      valueValidity,
      dominantRows,
      dominantSemanticIds,
      semanticWeight,
      validity,
      status
    } = snapshotConstructionFields(output, [
      'values',
      'valueValidity',
      'dominantRows',
      'dominantSemanticIds',
      'semanticWeight',
      'validity',
      'status'
    ]);
    validateSplatWritableStatus(id, status, STATUS_FIELDS);
    const {candidateOverflow} = snapshotConstructionFields(status, STATUS_FIELDS);

    validateCapacity(
      id,
      'components',
      components,
      1,
      MAXIMUM_ATTRIBUTE_COMPONENTS,
      'MAXIMUM_ATTRIBUTE_COMPONENTS'
    );
    validateRequirement(
      id,
      normalization === 'opacity' || normalization === 'none',
      "normalization must be 'opacity' or 'none'"
    );
    validateRequirement(
      id,
      Boolean(attribute) === Boolean(values),
      'attribute and output.values must be supplied together'
    );
    validateRequirement(
      id,
      !valueValidity || Boolean(values),
      'output.valueValidity requires output.values'
    );
    validateRequirement(
      id,
      Boolean(values || dominantRows || dominantSemanticIds),
      'output must include values, dominantRows or dominantSemanticIds'
    );
    validateRequirement(
      id,
      !semanticWeight || Boolean(dominantSemanticIds),
      'output.semanticWeight requires output.dominantSemanticIds'
    );
    const semanticIds = scene?.semanticIds;
    this.attributeInputs = [attribute, semanticIds];
    validateRequirement(
      id,
      !dominantSemanticIds || Boolean(semanticIds),
      'scene.semanticIds must be given for output.dominantSemanticIds'
    );
    let initialParameterValues: Float32Array | undefined;
    if (parameters) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_ATTRIBUTE_RASTER_PARAMETER_LENGTH);
    } else {
      const alpha = minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
      validateSplatCompositeThreshold(id, 'minimumAlpha', alpha);
      validateSplatCompositeThreshold(id, 'minimumOpacity', minimumOpacity);
      initialParameterValues = new Float32Array([alpha, minimumOpacity]);
    }

    const attributeFormat = ATTRIBUTE_FORMATS[components - 1];
    if (attribute) validateSinglePackedView(attribute, [attributeFormat], `${id} attribute`);
    if (semanticIds) validateSinglePackedView(semanticIds, ['uint32'], `${id} scene.semanticIds`);
    if (values) validateSinglePackedView(values, [attributeFormat], `${id} output.values`);
    if (valueValidity) {
      validateSinglePackedView(valueValidity, ['uint32'], `${id} output.valueValidity`);
    }
    validateSinglePackedView(validity, ['uint32'], `${id} output.validity`);
    if (dominantRows)
      validateSinglePackedView(dominantRows, ['uint32'], `${id} output.dominantRows`);
    if (dominantSemanticIds) {
      validateSinglePackedView(dominantSemanticIds, ['uint32'], `${id} output.dominantSemanticIds`);
    }
    if (semanticWeight) {
      validateSinglePackedView(semanticWeight, ['float32'], `${id} output.semanticWeight`);
    }

    const primaryOutputs = {
      validity,
      ...(values ? {values} : {}),
      ...(dominantRows ? {dominantRows} : dominantSemanticIds ? {dominantSemanticIds} : {})
    };
    const otherOutputs = {
      ...(valueValidity ? {valueValidity} : {}),
      ...(dominantRows && dominantSemanticIds ? {dominantSemanticIds} : {}),
      ...(semanticWeight ? {semanticWeight} : {})
    };
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.values': values,
        'output.valueValidity': valueValidity,
        'output.validity': validity,
        'output.dominantRows': dominantRows,
        'output.dominantSemanticIds': dominantSemanticIds,
        'output.semanticWeight': semanticWeight,
        'output.status.candidateOverflow': candidateOverflow
      },
      {attribute, 'scene.semanticIds': semanticIds}
    );

    const hasCandidates = frame.rowCount > 0 && frame.pairRows?.length > 0;
    const blend = attribute && Boolean(values);
    const nameOfRowRaster = dominantRows ? 'DominantRows' : 'DominantSemanticIds';
    const pick = Boolean(dominantRows || dominantSemanticIds);
    const depthKey = frame.cameraKind === 'slice' ? 'abs(depth)' : 'depth';
    const valueType = components === 1 ? 'f32' : `vec${components}f`;
    const componentIndices = Array.from({length: components}, (_, component) => component);
    const normalize = normalization === 'opacity';
    const divisor = normalize ? 'attributeWeight' : '1.0';
    const componentResults = componentIndices.map(
      component => `getSplatAttributeResult(attributeSum${component}, ${divisor}, ${normalize})`
    );
    const finiteValue = (name: string) =>
      components === 1
        ? `isSplatFinite(${name})`
        : Array.from(
            {length: components},
            (_, component) => `isSplatFinite(${name}[${component}u])`
          ).join(' && ');
    const compositeOptions = {
      operation: 'GPUSplatAttributeRaster',
      frame,
      parameters,
      initialParameterValues,
      maximumTileSplats,
      includePreciseCompositing: true,
      candidateOverflow
    };
    this.primaryPlan = prepareSplatComposite({
      ...compositeOptions,
      id,
      inputs: attribute && hasCandidates ? {attributeValues: attribute} : undefined,
      outputs: primaryOutputs,
      additionalOutputs: otherOutputs,
      declarations: blend ? ATTRIBUTE_SUM_WGSL : undefined,
      initialize: [
        blend
          ? `${componentIndices
              .map(
                component => `var attributeSum${component}: SplatAttributeAccumulator =
  SplatAttributeAccumulator(vec2f(0.0), vec2f(0.0), 0x1.fffffep127f, -0x1.fffffep127f);`
              )
              .join('\n')}
var attributeWeights = vec2f(0.0);
var skippedAttribute = false;`
          : '',
        pick
          ? `var bestWeight = vec2f(0.0);
var bestDepth = 0.0;
var bestRow = 0xffffffffu;`
          : ''
      ].join('\n'),
      visit: [
        'let positiveWeight = isSplatWeightGreater(visitWeight, vec2f(0.0));',
        blend
          ? `if (positiveWeight) {
  let value = readAttributeValues(row);
  if (${finiteValue('value')}) {
    ${componentIndices.map(component => `addSplatAttributeValue(&attributeSum${component}, ${components === 1 ? 'value' : `value[${component}u]`}, weight);`).join('\n    ')}
    addSplatCompensated(&attributeWeights, weight);
  } else {
    skippedAttribute = true;
  }
}`
          : '',
        pick
          ? `let depthKey = ${depthKey};
if (positiveWeight && (isSplatWeightGreater(visitWeight, bestWeight) ||
    (all(visitWeight == bestWeight) && (depthKey < bestDepth || (depthKey == bestDepth && row < bestRow))))) {
  bestWeight = visitWeight;
  bestDepth = depthKey;
  bestRow = row;
}`
          : ''
      ].join('\n'),
      finish: `
let minimumOpacity = readParameters(1u);
let valid = hasPositiveWeight &&
  splatReachesOpacity(remainingTransparency, minimumOpacity, roundingMask);
var validityWord = select(0u, ${GPU_SPLAT_ATTRIBUTE_RASTER_VALID}u, valid);
${
  blend
    ? `
var result = ${valueType}(0.0);
if (valid) {
  validityWord |= select(0u, ${GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE}u, skippedAttribute);
  let attributeWeight = getSplatCompensated(attributeWeights);
  if (attributeWeight >= 0x1p-126f) {
    let value = ${components === 1 ? componentResults[0] : `${valueType}(${componentResults.join(', ')})`};
    if (${finiteValue('value')}) {
      result = value;
    } else {
      validityWord |= ${GPU_SPLAT_ATTRIBUTE_RASTER_NONFINITE_RESULT}u;
    }
  } else {
    validityWord |= ${GPU_SPLAT_ATTRIBUTE_RASTER_NO_USABLE_ATTRIBUTE}u;
  }
}
writeValues(index, result);`
    : ''
}
${pick ? `write${nameOfRowRaster}(index, select(0xffffffffu, bestRow, valid));` : ''}
writeValidity(index, validityWord);`
    });

    const pixelCount = this.primaryPlan.invocationCount;
    if (attribute) validateViewLength(id, 'attribute', attribute, frame.rowCount);
    if (semanticIds) validateViewLength(id, 'scene.semanticIds', semanticIds, frame.rowCount);
    for (const [name, view] of Object.entries({...primaryOutputs, ...otherOutputs})) {
      validateViewLength(id, `output.${name}`, view, pixelCount);
    }
    if (valueValidity) {
      this.valueValidityBindings = [
        getWGSLKernelBinding('validity', validity),
        getWGSLKernelBinding('valueValidity', valueValidity, 'read_write')
      ];
    }

    if (dominantSemanticIds && semanticIds) {
      // If there is no separate row output, the primary walk stores the row in the semantic
      // raster. This pass reads and replaces that word through a single read-write binding.
      if (semanticWeight && hasCandidates) {
        this.semanticPlan = prepareSplatComposite({
          ...compositeOptions,
          id: `${id}-semantic-weight`,
          inputs: {semanticIds, ...(dominantRows ? {dominantRows} : {})},
          outputs: {dominantSemanticIds, semanticWeight},
          initialize: `
let winner = read${nameOfRowRaster}(index);
var semanticId = 0xffffffffu;
if (winner != 0xffffffffu) { semanticId = readSemanticIds(winner); }
var totalWeights = vec2f(0.0);
var classWeights = vec2f(0.0);`,
          visit: `
addSplatCompensated(&totalWeights, weight);
if (semanticId != 0xffffffffu && readSemanticIds(row) == semanticId) {
  addSplatCompensated(&classWeights, weight);
}`,
          finish: `
var confidence = 0.0;
let totalWeight = getSplatCompensated(totalWeights);
if (totalWeight >= 0x1p-126f) { confidence = getSplatCompensated(classWeights) / totalWeight; }
writeDominantSemanticIds(index, semanticId);
writeSemanticWeight(index, confidence);`
        });
      } else {
        const bindings: WGSLKernelBinding[] = [
          {name: 'classRaster', view: dominantSemanticIds, type: 'u32', access: 'read_write'}
        ];
        if (hasCandidates) {
          bindings.push({name: 'classes', view: semanticIds, type: 'u32', access: 'read'});
          if (dominantRows) {
            bindings.push({name: 'rowRaster', view: dominantRows, type: 'u32', access: 'read'});
          }
        }
        if (semanticWeight) {
          bindings.push({
            name: 'confidence',
            view: semanticWeight,
            type: 'f32',
            access: 'read_write'
          });
        }
        this.semanticGather = {
          bindings,
          body: `
var semanticId = 0xffffffffu;
${
  hasCandidates
    ? `
let winner = ${dominantRows ? 'rowRaster[rowRasterOffset + index]' : 'classRaster[classRasterOffset + index]'};
if (winner != 0xffffffffu) { semanticId = classes[classesOffset + winner]; }`
    : ''
}
classRaster[classRasterOffset + index] = semanticId;
${semanticWeight ? 'confidence[confidenceOffset + index] = 0.0;' : ''}`
        };
      }
    }
    this.estimatedCommandNodeCount =
      this.primaryPlan.estimatedCommandNodeCount +
      (this.semanticPlan?.estimatedCommandNodeCount ?? Number(Boolean(this.semanticGather))) +
      Number(Boolean(this.valueValidityBindings));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares compositing, semantic lookup or confidence, and publication of candidate loss. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, primaryPlan, semanticPlan, semanticGather, valueValidityBindings} = this;
    validateGraphViewsBelongToGraph(id, graph, this.attributeInputs);
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(
        [...(semanticGather?.bindings ?? []), ...(valueValidityBindings ?? [])].map(
          ({name, view}) => [name, view]
        )
      )
    );
    const nodes = getSplatCompositeNodes(graph, primaryPlan);
    if (semanticPlan) nodes.push(...getSplatCompositeNodes(graph, semanticPlan));
    if (semanticGather) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-semantic-lookup`,
          operation: 'GPUSplatAttributeRaster',
          invocationCount: primaryPlan.invocationCount,
          ...semanticGather
        })
      );
    }
    if (valueValidityBindings) {
      const valueValidityMask =
        GPU_SPLAT_ATTRIBUTE_RASTER_VALID |
        GPU_SPLAT_ATTRIBUTE_RASTER_NONFINITE_RESULT |
        GPU_SPLAT_ATTRIBUTE_RASTER_NO_USABLE_ATTRIBUTE;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-value-validity`,
          operation: 'GPUSplatAttributeRaster',
          invocationCount: primaryPlan.invocationCount,
          bindings: valueValidityBindings,
          body: /* wgsl */ `
let validityWord = validity[validityOffset + index];
valueValidity[valueValidityOffset + index] = select(0u, 1u,
  (validityWord & ${valueValidityMask}u) == ${GPU_SPLAT_ATTRIBUTE_RASTER_VALID}u);`
        })
      );
    }
    return nodes;
  }
}
