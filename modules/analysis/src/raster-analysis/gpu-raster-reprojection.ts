// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {validateRasterStorageBindings} from './raster-grid/raster-storage-preflight';
import {
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphBufferHandle,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {CompiledProjection, ProjectionShader} from '@luma.gl/graph/gpu-project';
import type {
  GPURasterBand,
  GPURasterBufferBand,
  GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  getRasterBufferBandNodes,
  getRasterLabelBandNodes,
  validateRasterLabelBand,
  validateRasterOption,
  validateRasterReprojectionCRS,
  getRasterReprojectionShader,
  getRasterBandViews,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterTextureBand,
  validateRasterBandBelongsToGraph,
  validateParameterTarget,
  validateRasterParameters
} from './raster-band-utils';
import {createWGSLKernelNode} from '../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUParameterBuffer,
  destroyPendingGPUParameterBuffers,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../analysis-core/kernels/gpu-contributor-utils';
import {resolveGPURasterContext} from '../analysis-core/contracts/raster-grid';
import {IS_FINITE_VALUE_WGSL} from '../analysis-core/kernels/wgsl-common';
import {captureConstructionFields} from '../analysis-core/kernels/construction-snapshot';
import {
  requireRasterLength,
  validateRasterExpansionViews,
  validateRasterExpansionPorts,
  validateRasterExpansionBand,
  validateRasterExpansionGraph
} from './raster-expansion-utils';

/** Caller-owned dense outputs of {@link GPURasterReprojection}. */
export type GPURasterReprojectionOutput = {
  values: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  /** Exact native labels. Requires explicit nearest sampling, integer input and identity calibration.
   * Must match input.format. Invalid rows have unspecified labels; read validity first.
   * The existing values output remains continuous float32 and may round integer labels.
   */
  labels?: GraphDataView<'uint32' | 'sint32'>;
};

export type GPURasterReprojectionProps = {
  id?: string;
  sourceGrid: GPURasterMetadata;
  destinationGrid: GPURasterMetadata;
  input: GPURasterBand;
  /** Explicit destination-world to source-world program. Omit only for grids in the same CRS. */
  inverseProjection?: CompiledProjection;
  /** Defaults to bilinear. Nearest values still use calibrated float32; request
   * output.labels for exact native integer nearest sampling.
   */
  method?: 'nearest' | 'bilinear';
  /** Defaults to propagate, which requires every positive-weight interpolation tap to be valid.
   * Renormalize redistributes the weights of valid interpolation taps.
   */
  noDataPolicy?: 'propagate' | 'renormalize';
  /** Per-frame affines packed by getGPURasterReprojectionParameterValues; shapes stay fixed. */
  parameters?: GraphDataView<'float32'>;
  output: GPURasterReprojectionOutput;
};

/** Number of float32 words in the reprojection georeference. */
export const GPU_RASTER_REPROJECTION_PARAMETER_LENGTH = 20;

/** Layout version stored in word 17; older manually packed layouts must be repacked. */
export const GPU_RASTER_REPROJECTION_PARAMETER_VERSION = 3;

/** Per-frame grids; dimensions, CRS and pixel interpretation must match the contributor. */
export type GPURasterReprojectionSettings = {
  /** Input grid whose affine maps source pixel coordinates into its CRS. */
  sourceGrid: GPURasterMetadata;
  /** Output grid whose affine maps destination pixel coordinates into its CRS. */
  destinationGrid: GPURasterMetadata;
  /** Same compiled inverse projection used by the contributor. */
  inverseProjection?: CompiledProjection;
};

/**
 * Packs layout version 3, composing same-CRS affines in float64 before rounding once.
 * Layout: `[a, b, d, e, originX, originY, inverseA, inverseB, inverseD, inverseE, 0,
 * sampleShiftX, sampleShiftY, sourceOriginXHigh, sourceOriginXLow, sourceOriginYHigh,
 * sourceOriginYLow, version, anchorColumn, anchorRow]`.
 * Without a projection, subtract the destination pixel anchor in words 18..19 before applying
 * words 0..5 to obtain source sample coordinates. The anchor is near source support, preserving
 * cancellation between large scales and translations. Area/point shifts are already included.
 * With a projection, words 0..5 are the destination world affine, words 6..9 are the source
 * inverse linear affine computed in float64, and words 11..12 shift local-f32 projection output
 * relative to the source origin. Double-single results subtract the split source origin first.
 * Projected packed inverse matrices must remain invertible. Versions 1 and 2 must be repacked.
 *
 * @param settings Grids and the contributor's optional inverse projection.
 * @param target Optional destination of at least 20 words.
 */
export function getGPURasterReprojectionParameterValues(
  settings: GPURasterReprojectionSettings,
  target: Float32Array = new Float32Array(GPU_RASTER_REPROJECTION_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterReprojectionParameterValues';
  validateParameterTarget(id, target, GPU_RASTER_REPROJECTION_PARAMETER_LENGTH);
  const {sourceGrid: source, destinationGrid: destination, inverseProjection} = settings;
  validateRasterReprojectionCRS(id, source, destination, inverseProjection !== undefined);
  resolveGPURasterContext(id, {
    grid: source,
    localOrigin: [source.affine[2], source.affine[5]]
  });
  const destinationContext = resolveGPURasterContext(id, {
    grid: destination,
    localOrigin: [destination.affine[2], destination.affine[5]]
  });
  const projectionOrigin = inverseProjection?.destinationOrigin;
  const projected = inverseProjection !== undefined;
  const sourceOrigin =
    inverseProjection?.precision === 'double-single'
      ? [source.affine[2], source.affine[5]]
      : [0, 0];
  const sourceOriginHigh = sourceOrigin.map(Math.fround);
  const [sourceA, sourceB, sourceOriginX, sourceD, sourceE, sourceOriginY] = source.affine;
  const [
    destinationA,
    destinationB,
    destinationOriginX,
    destinationD,
    destinationE,
    destinationOriginY
  ] = destination.affine;
  const determinant = sourceA * sourceE - sourceB * sourceD;
  // Divide after forming each numerator: identical axes then produce exactly 1 and 0,
  // even when the source affine is ill-conditioned.
  const composedA = (sourceE * destinationA - sourceB * destinationD) / determinant;
  const composedB = (sourceE * destinationB - sourceB * destinationE) / determinant;
  const composedD = (sourceA * destinationD - sourceD * destinationA) / determinant;
  const composedE = (sourceA * destinationE - sourceD * destinationB) / determinant;
  const differenceX = destinationOriginX - sourceOriginX;
  const differenceY = destinationOriginY - sourceOriginY;
  const destinationShift = destination.pixelInterpretation === 'area' ? 0.5 : 0;
  const sourceShift = source.pixelInterpretation === 'area' ? 0.5 : 0;
  const translationColumn =
    (sourceE * differenceX - sourceB * differenceY) / determinant +
    (composedA + composedB) * destinationShift -
    sourceShift;
  const translationRow =
    (sourceA * differenceY - sourceD * differenceX) / determinant +
    (composedD + composedE) * destinationShift -
    sourceShift;
  // Locate source sample (0, 0) in the destination, then use a nearby destination pixel as
  // the evaluation origin. This keeps a large translation from cancelling a rounded product
  // inside source support (e.g. 3355446.4 * 3 - 10066335.2 must stay at column 4).
  const destinationDeterminant = destinationA * destinationE - destinationB * destinationD;
  const anchorWorldX = sourceShift * (sourceA + sourceB) - differenceX;
  const anchorWorldY = sourceShift * (sourceD + sourceE) - differenceY;
  const anchorColumn = projected
    ? 0
    : Math.min(
        destination.width - 1,
        Math.max(
          0,
          Math.round(
            (destinationE * anchorWorldX - destinationB * anchorWorldY) / destinationDeterminant -
              destinationShift
          )
        )
      );
  const anchorRow = projected
    ? 0
    : Math.min(
        destination.height - 1,
        Math.max(
          0,
          Math.round(
            (destinationA * anchorWorldY - destinationD * anchorWorldX) / destinationDeterminant -
              destinationShift
          )
        )
      );
  const candidate = Float32Array.from([
    ...(projected
      ? [
          ...destinationContext.parameterValues.subarray(2, 6),
          destinationOriginX,
          destinationOriginY
        ]
      : [
          composedA,
          composedB,
          composedD,
          composedE,
          composedA * anchorColumn + composedB * anchorRow + translationColumn,
          composedD * anchorColumn + composedE * anchorRow + translationRow
        ]),
    ...(projected
      ? [
          sourceE / determinant,
          -sourceB / determinant,
          -sourceD / determinant,
          sourceA / determinant
        ]
      : [0, 0, 0, 0]),
    0,
    projected && inverseProjection.precision !== 'double-single'
      ? (projectionOrigin?.[0] ?? 0) - source.affine[2]
      : 0,
    projected && inverseProjection.precision !== 'double-single'
      ? (projectionOrigin?.[1] ?? 0) - source.affine[5]
      : 0,
    sourceOriginHigh[0],
    sourceOrigin[0] - sourceOriginHigh[0],
    sourceOriginHigh[1],
    sourceOrigin[1] - sourceOriginHigh[1],
    GPU_RASTER_REPROJECTION_PARAMETER_VERSION,
    anchorColumn,
    anchorRow
  ]);
  validateRequirement(
    id,
    candidate.every(Number.isFinite),
    'grid affine origins and differences must be finite in float32'
  );
  if (projected) {
    validateRequirement(
      id,
      candidate[6] * candidate[9] - candidate[7] * candidate[8] !== 0,
      'sourceGrid.affine inverse must remain invertible in float32'
    );
  }
  target.set(candidate);
  return target;
}

function snapshotRasterReprojectionProps(inputProps: GPURasterReprojectionProps) {
  const captured = captureConstructionFields(inputProps, [
    'id',
    'sourceGrid',
    'destinationGrid',
    'input',
    'inverseProjection',
    'method',
    'noDataPolicy',
    'parameters',
    'output'
  ]);
  return Object.freeze({
    ...captured,
    input: snapshotRasterBand(captured.input),
    sourceGrid: snapshotRasterGrid(captured.sourceGrid),
    destinationGrid: snapshotRasterGrid(captured.destinationGrid),
    output: captureConstructionFields(captured.output, ['values', 'validity', 'labels'])
  });
}

function importRasterParameterBuffer<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, buffer}: GPUParameterBuffer
): GraphBufferHandle {
  return graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer);
}

/**
 * Destination-driven grid alignment/reprojection. Generates destination centers and projects them
 * inside the sampling kernel, without full-destination scratch buffers. It inverts the source affine
 * and samples one explicitly supplied complete source tile. Invalid projection domains and absent
 * source support remain nodata. Rotated/sheared affines are supported.
 *
 * Precision. Without `inverseProjection` the destination-to-source sample transform, including
 * origin differences and area/point shifts, is composed in float64 on the CPU. Evaluation is
 * anchored near source support before rounding, preserving large scale/translation cancellation.
 * Identical grids therefore sample identically on wide sheared grids within float32 index precision.
 * With `inverseProjection` the source inverse linear affine is computed in float64 before packing;
 * destination centres are the float32 input of the projection, so give `destinationGrid` a local frame (a small origin, with the
 * offset to the absolute frame inside the projection program). For local-f32 output, set its
 * `destinationOrigin` near the source grid origin: the projected result is relative to that
 * origin and the kernel adds `destinationOrigin - sourceGrid origin`, differenced in float64.
 * The source tile must contain the entire requested interpolation support. This adapter
 * does not select/fetch source tiles. Call destroy after the compiled graph to release projection
 * parameters when an inverseProjection is provided. Double-single projection outputs are absolute:
 * the source origin is subtracted in double-single before converting to a tile-relative float32.
 *
 * Compile-time: grid shapes, CRS, pixel interpretation, input/output views, inverseProjection,
 * method and noDataPolicy. Per-frame: affines through parameters, source values and validity.
 * Optional output.labels uses native uint32/sint32 nearest sampling with identity calibration;
 * native nodata is compared before conversion. Both integer formats preserve every label bit.
 * Without parameters an owned buffer holds the initial affines; call destroy after the graph. Invalid samples publish NaN and validity=0;
 * there is no bounded search, compact output or iteration requiring a scalar status port.
 */
export class GPURasterReprojection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: ReturnType<typeof snapshotRasterReprojectionProps>;
  private readonly projectionShader?: ProjectionShader;
  private projectionParameters?: GPUParameterBuffer<'uint32'>;
  private projectionParameterBuffer?: GraphBufferHandle;
  private projectionParameterView?: GraphDataView<'uint32'>;
  private readonly registeredPasses = new Set<string>();
  private readonly transientBuffers = new Map<string, GraphBufferHandle>();
  private parameterCleanupPending = false;
  private affineParameters?: GPUParameterBuffer<'float32'>;
  private affineParameterBuffer?: GraphBufferHandle;
  private affineParameterView?: GraphDataView<'float32'>;
  /** Device of the parameter allocations, for retrying a failed allocation's cleanup. */
  private parameterDevice?: Device;
  constructor(inputProps: GPURasterReprojectionProps) {
    const props = snapshotRasterReprojectionProps(inputProps);
    this.id = props.id ?? 'raster-reprojection';
    validateRasterOption(this.id, 'method', props.method ?? 'bilinear', ['nearest', 'bilinear']);
    validateRasterOption(this.id, 'noDataPolicy', props.noDataPolicy ?? 'propagate', [
      'propagate',
      'renormalize'
    ]);
    this.props = props;
    validateRasterTextureBand(this.id, props.input, props.sourceGrid);
    validateRasterExpansionBand(this.id, 'input', props.input);
    validateRasterExpansionPorts(
      this.id,
      props,
      {
        parameters: ['float32'],
        'output.values': ['float32'],
        'output.validity': ['uint32'],
        'output.labels': ['uint32', 'sint32']
      },
      ['output.labels', 'parameters']
    );
    const count = validateRasterExpansionViews(
      this.id,
      props.destinationGrid,
      [...getRasterBandViews(props.input), ...(props.parameters ? [props.parameters] : [])],
      Object.values(props.output)
    );
    validateRasterGrid(this.id, props.sourceGrid);
    if (props.parameters) {
      validateRasterParameters(this.id, props.parameters, GPU_RASTER_REPROJECTION_PARAMETER_LENGTH);
    }
    requireRasterLength(props.output.values, count, this.id, 'output.values');
    requireRasterLength(props.output.validity, count, this.id, 'output.validity');
    if (props.output.labels) {
      validateRasterLabelBand(this.id, props.input, props.sourceGrid);
      validateRequirement(
        this.id,
        props.method === 'nearest',
        `method must be nearest for output.labels (got ${props.method})`
      );
      validateRequirement(
        this.id,
        props.output.labels.format === props.input.format,
        `output.labels.format must match input.format ${props.input.format} (got ${props.output.labels.format})`
      );
      requireRasterLength(props.output.labels, count, this.id, 'output.labels');
    }
    const affine = props.sourceGrid.affine;
    validateRequirement(
      this.id,
      affine[0] * affine[4] - affine[1] * affine[3] !== 0,
      'sourceGrid.affine must be invertible (nonzero determinant)'
    );
    this.projectionShader = getRasterReprojectionShader(
      this.id,
      props.sourceGrid,
      props.destinationGrid,
      props.inverseProjection
    );
    getGPURasterReprojectionParameterValues(props);
  }
  /**
   * Releases the parameter buffers this contributor owns. If the device refuses to destroy a buffer
   * left by a failed parameter allocation, that buffer stays pending: call `destroy()` again to
   * retry (any later parameter-buffer operation on the device also retries it).
   */
  destroy(): void {
    this.parameterCleanupPending = true;
    this.projectionParameters?.destroy();
    this.projectionParameters = undefined;
    this.projectionParameterBuffer = undefined;
    this.projectionParameterView = undefined;
    this.affineParameters?.destroy();
    this.affineParameters = undefined;
    this.affineParameterBuffer = undefined;
    this.affineParameterView = undefined;
    // A failed allocation never reached this contributor; retry its refused cleanup here.
    if (this.parameterDevice) destroyPendingGPUParameterBuffers(this.parameterDevice);
    this.parameterCleanupPending = false;
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    const storageCellCount = storageProps.sourceGrid.width * storageProps.sourceGrid.height;
    validateRasterStorageBindings(
      graph,
      this.id,
      [
        ...getRasterBandViews(storageProps.input),
        storageProps.parameters,
        ...getRasterPreflightOutputViews(storageProps.output)
      ],
      {
        'canonical band planes': storageCellCount * 4,
        'projection parameters': storageProps.inverseProjection
          ? storageProps.inverseProjection.packParameters().byteLength
          : 0,
        'affine parameters': GPU_RASTER_REPROJECTION_PARAMETER_LENGTH * 4
      }
    );

    // Rebuilding a scheduled reprojection requires a new contributor.
    validateRequirement(
      this.id,
      !this.registeredPasses.has(`${this.id}-sample`),
      'getCommandNodes can run once; construct a new contributor for another graph'
    );
    validateRequirement(
      this.id,
      !this.parameterCleanupPending,
      'projection parameter cleanup is pending. Call destroy() before retrying getCommandNodes'
    );
    const {id, props} = this;
    const source = props.sourceGrid,
      destination = props.destinationGrid;
    const count = destination.width * destination.height;
    validateRasterBandBelongsToGraph(id, graph, props.input, []);
    validateRasterExpansionGraph(id, graph, [
      ...getRasterBandViews(props.input),
      ...(props.parameters ? [props.parameters] : []),
      ...Object.values(props.output)
    ]);
    // Canonicalization allocates one float32 and one uint32 source-sized binding. Check before
    // creating any nodes; the fused sampler has no row-proportional destination scratch.
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'sourceGrid canonical band',
      source.width * source.height * Float32Array.BYTES_PER_ELEMENT,
      'reduce sourceGrid dimensions'
    );
    const shader = this.projectionShader;
    const projectionValues = shader ? props.inverseProjection!.packParameters() : undefined;
    if (projectionValues) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'inverseProjection parameters',
        projectionValues.byteLength,
        'reduce the inverseProjection program size'
      );
    }
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'affine parameters',
      GPU_RASTER_REPROJECTION_PARAMETER_LENGTH * Float32Array.BYTES_PER_ELEMENT,
      'use a device with at least 80 bytes per storage binding'
    );
    this.parameterDevice = graph.device;
    // Allocate before importing anything so an affine allocation error leaves the graph untouched.
    if (!props.parameters) {
      this.affineParameters ??= new GPUParameterBuffer(graph.device, {
        id: `${id}-affine-parameters`,
        format: 'float32',
        length: GPU_RASTER_REPROJECTION_PARAMETER_LENGTH,
        values: getGPURasterReprojectionParameterValues(props)
      });
    }
    if (projectionValues && !this.projectionParameterBuffer) {
      try {
        this.projectionParameters = new GPUParameterBuffer(graph.device, {
          id: `${id}-projection-parameters`,
          format: 'uint32',
          length: projectionValues.length,
          values: projectionValues
        });
        this.projectionParameterBuffer = importRasterParameterBuffer(
          graph,
          this.projectionParameters
        );
      } catch (error) {
        const stage = this.projectionParameters ? 'import' : 'allocation';
        try {
          this.destroy();
        } catch (cleanupError) {
          throw new AggregateError(
            [error, cleanupError],
            `${id} projection parameter ${stage} and cleanup failed`,
            {cause: error}
          );
        }
        throw error;
      }
    }
    if (this.projectionParameterBuffer) {
      this.projectionParameterView ??= graph.createDataView(this.projectionParameterBuffer, {
        format: 'uint32',
        length: this.projectionParameters!.length
      });
    }
    const parameterView = this.projectionParameterView;
    let affineParameters = props.parameters;
    if (!affineParameters) {
      const parameterBuffer = this.affineParameters!;
      this.affineParameterBuffer ??= importRasterParameterBuffer(graph, parameterBuffer);
      this.affineParameterView ??= graph.createDataView(this.affineParameterBuffer, {
        format: 'float32',
        length: parameterBuffer.length
      });
      affineParameters = this.affineParameterView;
    }
    const nativeLabels = props.output.labels !== undefined;
    const labelType: 'u32' | 'i32' = props.input.format === 'uint32' ? 'u32' : 'i32';
    const band = nativeLabels
      ? nativeMosaicSamplers.has(this)
        ? {band: props.input as GPURasterBufferBand, nodes: []}
        : getRasterLabelBandNodes(graph, id, props.input, source, this.transientBuffers)
      : getRasterBufferBandNodes(graph, id, props.input, source, true, this.transientBuffers);
    const destinationPosition = `let destinationColumn=f32(index%${destination.width}u)${shader ? `+${destination.pixelInterpretation === 'area' ? '0.5' : '0.0'}` : '-readAffine(18u)'};
let destinationRow=f32(index/${destination.width}u)${shader ? `+${destination.pixelInterpretation === 'area' ? '0.5' : '0.0'}` : '-readAffine(19u)'};
let destinationPosition=vec2f(readAffine(0u)*destinationColumn+readAffine(1u)*destinationRow+readAffine(4u), readAffine(2u)*destinationColumn+readAffine(3u)*destinationRow+readAffine(5u));`;
    const projectedPosition = shader
      ? `let projected=${shader.entryPoint}(destinationPosition, 1u);
${
  props.inverseProjection!.precision === 'double-single'
    ? `let relativeX=sub_fp64(projected.position.xy, vec2f(readAffine(13u), readAffine(14u)));
let relativeY=sub_fp64(projected.position.zw, vec2f(readAffine(15u), readAffine(16u)));
let position=vec2f(relativeX.x+relativeX.y, relativeY.x+relativeY.y);`
    : `let position=projected.position+vec2f(readAffine(11u), readAffine(12u));`
}`
      : 'let position=destinationPosition;';
    const nodes = [
      ...band.nodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-sample`,
        operation: 'GPURasterReprojection',
        invocationCount: count,
        bindings: [
          ...(shader && parameterView
            ? [
                {
                  name: shader.bindingName,
                  view: parameterView,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          {name: 'affine', view: affineParameters, type: 'f32', access: 'read'},
          {
            name: 'source',
            view: band.band.storage.values,
            type: nativeLabels ? labelType : 'f32',
            access: 'read'
          },
          {name: 'sourceValidity', view: band.band.validity!, type: 'u32', access: 'read'},
          {name: 'values', view: props.output.values, type: 'f32', access: 'read_write'},
          {name: 'validity', view: props.output.validity, type: 'u32', access: 'read_write'},
          ...(props.output.labels
            ? [
                {
                  name: 'labels',
                  view: props.output.labels,
                  type: labelType,
                  access: 'read_write' as const
                }
              ]
            : [])
        ],
        declarations: `${shader?.source ?? ''}\n${IS_FINITE_VALUE_WGSL}\nfn readAffine(slot: u32) -> f32 { return affine[affineOffset + slot]; }`,
        modules: shader?.modules,
        defines: shader?.defines,
        body: `${destinationPosition}\n${projectedPosition}\n${shader ? `let column=readAffine(6u)*position.x+readAffine(7u)*position.y-${source.pixelInterpretation === 'area' ? '0.5' : '0.0'};let row=readAffine(8u)*position.x+readAffine(9u)*position.y-${source.pixelInterpretation === 'area' ? '0.5' : '0.0'};` : 'let column=position.x;let row=position.y;'}
var valid=readAffine(17u)==${GPU_RASTER_REPROJECTION_PARAMETER_VERSION}.0&&isFiniteValue(column)&&isFiniteValue(row)${shader ? '&&projected.valid!=0u' : ''};var total=0.0;var weightSum=0.0;${nativeLabels ? `var label:${labelType}=0;` : ''}
${props.method === 'nearest' ? `let sampleColumn=i32(floor(column))+select(0,1,fract(column)>=0.5);let sampleRow=i32(floor(row))+select(0,1,fract(row)>=0.5);if(sampleColumn<0||sampleRow<0||sampleColumn>=${source.width}||sampleRow>=${source.height}){valid=false;}else{let sampleIndex=u32(sampleRow)*${source.width}u+u32(sampleColumn);valid=valid&&sourceValidity[sourceValidityOffset+sampleIndex]!=0u;${nativeLabels ? 'label=source[sourceOffset+sampleIndex];total=f32(label);' : 'total=source[sourceOffset+sampleIndex];'}weightSum=1.0;}` : `let baseColumn=i32(floor(column));let baseRow=i32(floor(row));let fraction=vec2<f32>(fract(column),fract(row));for(var rowOffset=0;rowOffset<2;rowOffset++){for(var columnOffset=0;columnOffset<2;columnOffset++){let weight=select(1.0-fraction.x,fraction.x,columnOffset==1)*select(1.0-fraction.y,fraction.y,rowOffset==1);if(weight==0.0){continue;}let sampleColumn=baseColumn+columnOffset;let sampleRow=baseRow+rowOffset;var sampleValid=sampleColumn>=0&&sampleRow>=0&&sampleColumn<${source.width}&&sampleRow<${source.height};if(sampleValid){let sampleIndex=u32(sampleRow)*${source.width}u+u32(sampleColumn);sampleValid=sourceValidity[sourceValidityOffset+sampleIndex]!=0u;if(sampleValid){total+=weight*source[sourceOffset+sampleIndex];weightSum+=weight;}}${props.noDataPolicy === 'renormalize' ? '' : 'valid=valid&&sampleValid;'}}}`}
valid=valid&&weightSum>0.0;let result=total/select(1.0,weightSum,weightSum>0.0);valid=valid&&isFiniteValue(result);values[valuesOffset+index]=select(bitcast<f32>(0x7fc00000u | (index & 0u)),result,valid);validity[validityOffset+index]=u32(valid);${nativeLabels ? 'labels[labelsOffset+index]=label;' : ''}`
      })
    ];
    // graph.add is not transactional: once nodes are returned, a scheduling failure leaves the graph
    // partially built, so a retry needs a new graph and contributor.
    this.registeredPasses.add(`${id}-sample`);
    return nodes;
  }
}

const nativeMosaicSamplers = new WeakSet<GPURasterReprojection>();

/** Reuses the tile assembler's native labels and canonical validity. @internal */
export function createNativeRasterMosaicSampler(
  props: GPURasterReprojectionProps
): GPURasterReprojection {
  const sampler = new GPURasterReprojection(props);
  nativeMosaicSamplers.add(sampler);
  return sampler;
}
