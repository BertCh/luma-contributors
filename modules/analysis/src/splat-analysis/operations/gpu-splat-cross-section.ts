// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPUCandidateStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {invertCPUScaledMatrix} from '../../analysis-core/kernels/cpu-scaled-inverse';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUSplatCameraParameterValues, type GPUSplatSliceCamera} from './splat-camera';
import {
  getSplatCompositeNodes,
  prepareSplatComposite,
  validateSplatCompositeThreshold
} from './splat-composite-nodes';
import {
  snapshotSplatFrameStatus,
  type GPUSplatFramePort,
  type SplatFramePortSnapshot
} from './splat-frame-port';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA, GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS} from './splat-limits';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-cross-section';
const OPERATION = 'GPUSplatCrossSection';
const MISSING_ROW = '0xffffffffu';
const STATUS_FIELDS = ['candidateOverflow'] as const;
const RASTER_FIELDS = [
  'fieldDensity',
  'occupancy',
  'validity',
  'colors',
  'dominantFieldRows',
  'dominantFieldSemanticIds',
  'contributingCount'
] as const;
const RASTER_FORMATS = {
  fieldDensity: 'float32',
  occupancy: 'float32',
  validity: 'uint32',
  colors: 'float32x4',
  dominantFieldRows: 'uint32',
  dominantFieldSemanticIds: 'uint32',
  contributingCount: 'uint32'
} as const satisfies Record<(typeof RASTER_FIELDS)[number], string>;

const SECTION_COLOR_SUM_WGSL = /* wgsl */ `
struct SplatSectionColorAccumulator {
  sum: vec2f,
  scaled: bool,
  minimum: f32,
  maximum: f32,
}

fn wouldSplatSectionSumOverflow(first: f32, second: f32) -> bool {
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  let firstMagnitude = firstWord & 0x7fffffffu;
  let secondMagnitude = secondWord & 0x7fffffffu;
  let larger = max(firstMagnitude, secondMagnitude);
  if (larger < 0x7f000000u || ((firstWord ^ secondWord) & 0x80000000u) != 0u) {
    return false;
  }
  // The top float32 binade starts at 2^127 and its words are 2^104 apart.
  // A same-sign addition rounds to overflow half a step above the final finite word.
  let headroom: f32 = (f32(0x7f7fffffu - larger) + 0.5) * 0x1p104f;
  return bitcast<f32>(min(firstMagnitude, secondMagnitude)) >= headroom;
}

fn scaleSplatSectionColor(value: f32) -> f32 {
  // Reserve a bit of headroom beyond the 2^16 tile limit for accumulated rounding.
  // Rebase normal results in integer space to keep the scale on the weighted product.
  let word = bitcast<u32>(value);
  if ((word & 0x7f800000u) >= (18u << 23u)) {
    return bitcast<f32>(word - (17u << 23u));
  }
  return value * 0x1p-17f;
}

fn addSplatSectionColor(
  accumulator: SplatSectionColorAccumulator, value: f32, weighted: f32
) -> SplatSectionColorAccumulator {
  var sum = accumulator.sum;
  var scaled = accumulator.scaled;
  var term = weighted;
  if (!scaled && wouldSplatSectionSumOverflow(sum.x, weighted)) {
    sum = vec2f(scaleSplatSectionColor(sum.x), scaleSplatSectionColor(sum.y));
    scaled = true;
  }
  if (scaled) {
    term = scaleSplatSectionColor(weighted);
  }
  return SplatSectionColorAccumulator(
    addSplatCompensatedValue(sum, term), scaled,
    min(accumulator.minimum, value), max(accumulator.maximum, value));
}

fn finishSplatSectionColorSum(accumulator: SplatSectionColorAccumulator, density: f32) -> vec2f {
  let sum = accumulator.sum;
  if (accumulator.scaled) {
    return vec2f(getSplatCompensated(sum), 0x1p17f);
  }
  if (wouldSplatSectionSumOverflow(sum.x, sum.y)) {
    let scaled = vec2f(scaleSplatSectionColor(sum.x), scaleSplatSectionColor(sum.y));
    return vec2f(getSplatCompensated(scaled), 0x1p17f);
  }
  let numerator = getSplatCompensated(sum);
  // For density below one, rounding the numerator and density independently can overflow
  // the division even when the exact mean is finite.
  if (density < 1.0 && abs(numerator) >= density * 0x1p127f) {
    return vec2f(scaleSplatSectionColor(numerator), 0x1p17f);
  }
  return vec2f(numerator, 1.0);
}

fn restoreSplatSectionColor(accumulator: SplatSectionColorAccumulator, mean: f32, scale: f32) -> f32 {
  if (scale == 1.0) { return mean; }
  // Keep the weighted mean in its convex range before restoring the scale.
  return clamp(mean, accumulator.minimum * 0x1p-17f, accumulator.maximum * 0x1p-17f) * scale;
}
`;

/** Number of float32 words in the cross-section parameters view. */
export const GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH = 2;

/** Per-frame inclusion and validity thresholds for a cross section. */
export type GPUSplatCrossSectionSettings = {
  /** Smallest contributing capped alpha in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest valid occupancy in [0, 1]. Defaults to 1 / 255. */
  minimumOpacity?: number;
};

/** Packs `[minimumAlpha, minimumOpacity]` for a float32 `GPUParameterBuffer`. */
export function getGPUSplatCrossSectionParameterValues(
  settings: GPUSplatCrossSectionSettings = {}
): Float32Array {
  return packSettings(IDENTIFIER, settings);
}

function packSettings(
  id: string,
  {
    minimumAlpha = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    minimumOpacity = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA
  }: GPUSplatCrossSectionSettings
): Float32Array {
  validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
  validateSplatCompositeThreshold(id, 'minimumOpacity', minimumOpacity);
  return new Float32Array([minimumAlpha, minimumOpacity]);
}

/**
 * Returns the local Cartesian scene position of a sampled slice pixel centre. Packs the camera
 * as the frame does, then inverts the packed rotation, translation and pixel scales in float64.
 * Column and row are zero-based integer pixel indices, with row zero at the top. The caller
 * supplies indices within the section dimensions, which the camera itself does not store.
 */
export function getGPUSplatCrossSectionPosition(
  camera: GPUSplatSliceCamera,
  column: number,
  row: number
): [number, number, number] {
  validateRequirement(IDENTIFIER, camera?.kind === 'slice', 'camera.kind must be slice');
  const packedCamera = getGPUSplatCameraParameterValues(camera, IDENTIFIER);
  for (const [name, index] of [
    ['column', column],
    ['row', row]
  ] as const) {
    validateCapacity(IDENTIFIER, name, index, 0, GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS - 1);
  }
  // Invert the packed rotation as stored, including its residual float32 rounding.
  const inverse = invertCPUScaledMatrix([
    [packedCamera[0], packedCamera[4], packedCamera[8]],
    [packedCamera[1], packedCamera[5], packedCamera[9]],
    [packedCamera[2], packedCamera[6], packedCamera[10]]
  ]);
  validateRequirement(IDENTIFIER, inverse !== undefined, 'camera.viewMatrix must be invertible');
  const horizontal = (column + 0.5 - packedCamera[18]) / packedCamera[16] - packedCamera[12];
  const vertical = (row + 0.5 - packedCamera[19]) / packedCamera[17] - packedCamera[13];
  const normal = -packedCamera[14];
  return [
    inverse[0][0] * horizontal + inverse[0][1] * vertical + inverse[0][2] * normal,
    inverse[1][0] * horizontal + inverse[1][1] * vertical + inverse[1][2] * normal,
    inverse[2][0] * horizontal + inverse[2][1] * vertical + inverse[2][2] * normal
  ];
}

/** Caller-owned packed rasters, in row-major order with one row per pixel. */
export type GPUSplatCrossSectionOutput = {
  /**
   * Sum of uncapped Gaussian values. May exceed one. Zero at invalid pixels.
   * GPUSplatCoverage.output.alphaSum sums capped alpha instead.
   */
  fieldDensity: GraphDataView<'float32'>;
  /** One minus the product of the complements of capped alpha. Zero at invalid pixels. */
  occupancy: GraphDataView<'float32'>;
  /** One when a positive weight contributed and occupancy reaches minimumOpacity before rounding. */
  validity: GraphDataView<'uint32'>;
  /** Gaussian-weighted RGB with occupancy as alpha. Zero at invalid pixels. */
  colors?: GraphDataView<'float32x4'>;
  /**
   * Row with the largest uncapped Gaussian value, ties by smaller row index.
   * GPUSplatAttributeRaster ranks slices by capped alpha. Missing or invalid is 0xffffffff.
   */
  dominantFieldRows?: GraphDataView<'uint32'>;
  /** Class of the row selected by uncapped field value. Missing or invalid is 0xffffffff. */
  dominantFieldSemanticIds?: GraphDataView<'uint32'>;
  /** Number of contributing rows. Zero at invalid pixels. */
  contributingCount?: GraphDataView<'uint32'>;
  /** One on input frame or tile-walk loss, zero otherwise. Rewritten on every run. */
  status: Required<Pick<GPUCandidateStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

/** Slice frame, optional scene attributes, thresholds and output views for a cross section. */
export type GPUSplatCrossSectionProps = GPUSplatCrossSectionSettings & {
  /** Optional contributor and graph node ID prefix. */
  id?: string;
  /** A frame built with cameraKind 'slice'. */
  frame: GPUSplatFramePort;
  /** Scene used to build the frame, required when requesting colors or dominantFieldSemanticIds. */
  scene?: GPUSplatScene;
  /** Packed settings used in place of the literal thresholds whenever supplied. */
  parameters?: GraphDataView<'float32'>;
  /** Maximum number of listed rows inspected per pixel. Defaults to 4096. */
  maximumTileSplats?: number;
  /** Caller-owned output views on separate buffers from each other and all inputs. */
  output: GPUSplatCrossSectionOutput;
};

/**
 * Evaluates the Gaussian field at the centre of each pixel on an arbitrary plane. The slice
 * frame supplies the restricted conic Q and the amplitude corrected for distance to the plane.
 * For each listed row with capped alpha at least minimumAlpha, let a = amplitude × exp(-Q / 2).
 * Field density is sum(a), occupancy is 1 - prod(1 - min(0.99, a)), and RGB is sum(a × RGB) / sum(a).
 * The colour alpha channel stores occupancy. Nonfinite source RGB components are treated as
 * zero. Dominance compares a, breaking ties by smaller scene row index. contributingCount is the number of
 * included rows. The unordered walk visits the whole bounded prefix without a transparency
 * cutoff. Density and RGB use float32 sums with an integer-recovered rounding correction.
 * Deterministic frame order makes these sums reproducible for a fixed frame.
 *
 * **Per-frame** inputs are the frame and optional scene colour and semantic contents, and minimumAlpha and
 * minimumOpacity in parameters. Convenience values initialize a graph-owned parameter view.
 * **Compile-time** inputs are id, frame kind and dimensions, scene row count, tile size, maximumTileSplats,
 * packed view identities and shapes (including parameters), and output selection.
 *
 * GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds each axis for float32 pixel addressing.
 * GPU_SPLAT_MAXIMUM_TILE_SIZE (64) bounds the frame tile edge. GPU_SPLAT_MAXIMUM_TILE_SPLATS
 * (65536) bounds the work a pixel does serially. The frame port's uint32 row-count range
 * bounds indexed rows. GPU_MAXIMUM_COMMAND_NODE_COUNT (32768) bounds graph size. All packed
 * bindings must fit device limits, including a scratch view of one to three words per pixel.
 *
 * The frame excludes masked, invalid and culled rows. Validity requires a positive contributed
 * weight and occupancy at least minimumOpacity before rounding, as in GPUSplatCoverage.
 * Invalid pixels have zero scalar and colour outputs and 0xffffffff dominance.
 * candidateOverflow is one for frame pair or projection loss, or any tile
 * exceeding maximumTileSplats. The rasters describe the available prefix in that case.
 * Every supplied output is rewritten each run.
 *
 * Use a slice camera from getSplatSliceCamera or getSplatVerticalSectionCamera. The scene
 * uses local Cartesian coordinates and packed columns. Use GPUSplatTransform to recenter
 * distant scenes for float32 precision. This product samples a plane. To estimate a slab
 * integral, sum parallel sections weighted by their spacing.
 */
export class GPUSplatCrossSection implements GPUCommandNodeProducer {
  /** Contributor ID and graph node prefix. */
  readonly id: string;
  /** Exact number of nodes declared for the selected outputs and frame capacity. */
  readonly estimatedCommandNodeCount: number;

  private readonly settings: Readonly<{
    frame: SplatFramePortSnapshot;
    output: GPUSplatCrossSectionOutput;
    parameters?: GraphDataView<'float32'>;
    maximumTileSplats?: number;
    scene?: GPUSplatScene;
    colorValues?: GPUSplatScene['colors'];
    semanticValues?: GPUSplatScene['semanticIds'];
    initialParameterValues?: Float32Array;
    pixelCount: number;
  }>;

  /** Validates and snapshots the frame, input column and output bindings. */
  constructor(sourceProps: GPUSplatCrossSectionProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'scene',
      'output',
      'parameters',
      'maximumTileSplats',
      'minimumAlpha',
      'minimumOpacity'
    ]);
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, props.frame != null, 'frame must be given');
    const frameFields = captureConstructionFields(props.frame, [
      'cameraKind',
      'width',
      'height',
      'tileSize',
      'rowCount',
      'cameraParameters',
      'records',
      'tileOffsets',
      'sceneRows',
      'status'
    ]);
    validateRequirement(
      id,
      frameFields.cameraKind === 'slice',
      'frame.cameraKind must be slice (use getSplatSliceCamera or getSplatVerticalSectionCamera)'
    );
    const frame = {
      ...frameFields,
      status: snapshotSplatFrameStatus(id, frameFields.status)
    };

    validateRequirement(id, props.output != null, 'output must be given');
    const outputFields = captureConstructionFields(props.output, [...RASTER_FIELDS, 'status']);
    validateSplatWritableStatus(id, outputFields.status, STATUS_FIELDS);
    const output = {
      ...outputFields,
      status: captureConstructionFields(outputFields.status, STATUS_FIELDS)
    };
    for (const name of ['fieldDensity', 'occupancy', 'validity'] as const) {
      validateRequirement(id, output[name] != null, `output.${name} must be given`);
    }
    validateRequirement(
      id,
      output.status.candidateOverflow != null,
      'output.status.candidateOverflow must be given'
    );
    const outputs = Object.fromEntries(
      RASTER_FIELDS.flatMap(name => {
        const view = output[name];
        if (view === undefined) return [];
        validateSinglePackedView(view, [RASTER_FORMATS[name]], `${id} output.${name}`);
        return [[name, view] as const];
      })
    );

    const scene = props.scene && snapshotSplatScene(props.scene);
    validateRequirement(
      id,
      scene != null || (!output.colors && !output.dominantFieldSemanticIds),
      'scene must be given for colors or dominantFieldSemanticIds'
    );
    if (scene) {
      const rowCount = validateSplatScene(id, scene, {
        colors: Boolean(output.colors),
        semanticIds: Boolean(output.dominantFieldSemanticIds)
      });
      validateViewLength(id, 'scene.positions', {length: rowCount}, frame.rowCount);
      validateGraphOutputsDisjointFromInputs(
        id,
        {
          ...Object.fromEntries(
            Object.entries(outputs).map(([name, view]) => [`output.${name}`, view])
          ),
          'output.status.candidateOverflow': output.status.candidateOverflow
        },
        Object.fromEntries(Object.entries(scene).map(([name, view]) => [`scene.${name}`, view]))
      );
    }

    const {parameters, maximumTileSplats} = props;
    if (parameters) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH);
    }
    const initialParameterValues = parameters ? undefined : packSettings(id, props);

    // Validate the caller-owned outputs against the frame and each other before creating scratch.
    const validationPlan = prepareSplatComposite({
      id,
      frame,
      parameters,
      initialParameterValues,
      maximumTileSplats,
      additionalOutputs: outputs,
      candidateOverflow: output.status.candidateOverflow,
      finish: ''
    });
    const pixelCount = validationPlan.invocationCount;
    for (const [name, view] of Object.entries(outputs)) {
      validateViewLength(id, `output.${name}`, view, pixelCount);
    }

    this.settings = {
      frame,
      output,
      parameters,
      maximumTileSplats,
      scene,
      colorValues: output.colors ? scene?.colors : undefined,
      semanticValues: output.dominantFieldSemanticIds ? scene?.semanticIds : undefined,
      initialParameterValues,
      pixelCount
    };
    this.estimatedCommandNodeCount = validationPlan.estimatedCommandNodeCount + 1;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares overflow status, one unordered tile walk and one scalar raster publication pass. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id} = this;
    const {
      frame,
      output,
      parameters,
      maximumTileSplats,
      scene,
      colorValues,
      semanticValues,
      initialParameterValues,
      pixelCount
    } = this.settings;
    const {
      fieldDensity,
      occupancy,
      validity,
      colors,
      dominantFieldRows,
      dominantFieldSemanticIds,
      contributingCount
    } = output;
    const needsDominance = Boolean(dominantFieldRows || dominantFieldSemanticIds);
    const contributingCountWord = 1;
    const dominantWord = contributingCount ? 2 : 1;
    const wordsPerPixel = 1 + Number(Boolean(contributingCount)) + Number(needsDominance);
    const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
    const semanticInput = hasCandidates ? semanticValues : undefined;

    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(scene ?? {}),
      frame.cameraParameters,
      frame.status.count,
      frame.status.requiredCount,
      frame.status.invalidCount,
      ...(hasCandidates ? [] : [frame.records, frame.tileOffsets, frame.sceneRows])
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      'frame.records': hasCandidates ? frame.records : undefined,
      'frame.tileOffsets': hasCandidates ? frame.tileOffsets : undefined,
      'frame.sceneRows': hasCandidates ? frame.sceneRows : undefined,
      'frame.status.overflow': frame.status.overflow,
      'frame.status.precisionCullCount': frame.status.precisionCullCount,
      'output.status.candidateOverflow': output.status.candidateOverflow,
      'output.fieldDensity': fieldDensity,
      'output.occupancy': occupancy,
      'output.validity': validity,
      'output.colors': colors,
      'output.dominantFieldRows': dominantFieldRows,
      'output.dominantFieldSemanticIds': dominantFieldSemanticIds,
      'output.contributingCount': contributingCount,
      'scene.colors': hasCandidates ? colorValues : undefined,
      'scene.semanticIds': semanticInput,
      parameters
    });
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'section scratch',
      pixelCount * wordsPerPixel * Uint32Array.BYTES_PER_ELEMENT,
      'reduce frame.width or frame.height'
    );

    // Keep the walk within eight storage bindings, even with all products enabled.
    const pixelState = createTransientView(
      graph,
      `${id}-pixel-state`,
      'uint32',
      pixelCount * wordsPerPixel
    );
    const plan = prepareSplatComposite({
      id,
      operation: OPERATION,
      frame,
      parameters,
      initialParameterValues,
      maximumTileSplats,
      walk: 'unordered',
      includePreciseCompositing: true,
      inputs: hasCandidates && colorValues ? {colorValues} : undefined,
      outputs: {fieldDensity, pixelState, ...(colors ? {colors} : {})},
      candidateOverflow: output.status.candidateOverflow,
      declarations: colors ? SECTION_COLOR_SUM_WGSL : undefined,
      initialize: /* wgsl */ `
var densitySum = vec2f(0.0);
${
  colors
    ? `
let emptyColorSum: SplatSectionColorAccumulator = SplatSectionColorAccumulator(
  vec2f(0.0), false, 0x1.fffffep127f, -0x1.fffffep127f);
var redSum: SplatSectionColorAccumulator = emptyColorSum;
var greenSum: SplatSectionColorAccumulator = emptyColorSum;
var blueSum: SplatSectionColorAccumulator = emptyColorSum;`
    : ''
}
${needsDominance ? `var dominantRow = ${MISSING_ROW}; var dominantValue = 0.0;` : ''}
`,
      visit: /* wgsl */ `
addSplatCompensated(&densitySum, rawAlpha);
${
  colors
    ? `
if (rawAlpha > 0.0) {
  let sourceColor = readColorValues(row).rgb;
  let finite = vec3<bool>(
    isSplatFinite(sourceColor.r), isSplatFinite(sourceColor.g), isSplatFinite(sourceColor.b)
  );
  let color = select(vec3f(0.0), sourceColor, finite);
  let weightedColor = rawAlpha * color;
  redSum = addSplatSectionColor(redSum, color.r, weightedColor.r);
  greenSum = addSplatSectionColor(greenSum, color.g, weightedColor.g);
  blueSum = addSplatSectionColor(blueSum, color.b, weightedColor.b);
}`
    : ''
}
${
  needsDominance
    ? `
if (rawAlpha > 0.0 && (rawAlpha > dominantValue || (rawAlpha == dominantValue && row < dominantRow))) {
  dominantValue = rawAlpha;
  dominantRow = row;
}`
    : ''
}
`,
      finish: /* wgsl */ `
let valid = hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask);
let stateWord = index * ${wordsPerPixel}u;
let totalDensity = getSplatCompensated(densitySum);
writeFieldDensity(index, select(0.0, totalDensity, valid));
// Occupancy is nonnegative. Use its spare sign bit to carry validity without growing scratch.
let packedOccupancy = select(0u, (bitcast<u32>(opacity) & 0x7fffffffu) | 0x80000000u, valid);
writePixelState(stateWord, packedOccupancy);
${contributingCount ? `writePixelState(stateWord + ${contributingCountWord}u, select(0u, contributionCount, valid));` : ''}
${
  needsDominance
    ? `
writePixelState(stateWord + ${dominantWord}u, select(${MISSING_ROW}, dominantRow, valid));`
    : ''
}
${
  colors
    ? `
var rgb = vec3f(0.0);
if (valid && totalDensity >= 0x1p-126f) {
  let red = finishSplatSectionColorSum(redSum, totalDensity);
  let green = finishSplatSectionColorSum(greenSum, totalDensity);
  let blue = finishSplatSectionColorSum(blueSum, totalDensity);
  let colorSum = vec3f(red.x, green.x, blue.x);
  let mean = colorSum / totalDensity;
  rgb = vec3f(
    restoreSplatSectionColor(redSum, mean.r, red.y),
    restoreSplatSectionColor(greenSum, mean.g, green.y),
    restoreSplatSectionColor(blueSum, mean.b, blue.y)
  );
}
writeColors(index, vec4f(rgb, select(0.0, opacity, valid)));`
    : ''
}
`
    });

    const nodes = getSplatCompositeNodes(graph, plan);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        invocationCount: pixelCount,
        bindings: [
          getWGSLKernelBinding('pixelState', pixelState),
          getWGSLKernelBinding('occupancy', occupancy, 'read_write'),
          getWGSLKernelBinding('validity', validity, 'read_write'),
          ...(contributingCount
            ? [getWGSLKernelBinding('contributingCount', contributingCount, 'read_write')]
            : []),
          ...(dominantFieldRows
            ? [getWGSLKernelBinding('dominantFieldRows', dominantFieldRows, 'read_write')]
            : []),
          ...(semanticInput ? [getWGSLKernelBinding('semanticValues', semanticInput)] : []),
          ...(dominantFieldSemanticIds
            ? [
                getWGSLKernelBinding(
                  'dominantFieldSemanticIds',
                  dominantFieldSemanticIds,
                  'read_write'
                )
              ]
            : [])
        ],
        body: /* wgsl */ `
let stateWord = pixelStateOffset + index * ${wordsPerPixel}u;
let packedOccupancy = pixelState[stateWord];
occupancy[occupancyOffset + index] = bitcast<f32>(packedOccupancy & 0x7fffffffu);
validity[validityOffset + index] = packedOccupancy >> 31u;
${contributingCount ? `contributingCount[contributingCountOffset + index] = pixelState[stateWord + ${contributingCountWord}u];` : ''}
${needsDominance ? `let dominantRow = pixelState[stateWord + ${dominantWord}u];` : ''}
${dominantFieldRows ? 'dominantFieldRows[dominantFieldRowsOffset + index] = dominantRow;' : ''}
${
  dominantFieldSemanticIds && semanticInput
    ? `
var dominantSemantic = ${MISSING_ROW};
if (dominantRow != ${MISSING_ROW}) {
  dominantSemantic = semanticValues[semanticValuesOffset + dominantRow];
}
dominantFieldSemanticIds[dominantFieldSemanticIdsOffset + index] = dominantSemantic;`
    : dominantFieldSemanticIds
      ? `dominantFieldSemanticIds[dominantFieldSemanticIdsOffset + index] = ${MISSING_ROW};`
      : ''
}
`
      })
    );
    return nodes;
  }
}
