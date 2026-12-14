// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphBufferHandle as GraphBufferHandle,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster} from '@luma.gl/graph/gpu-raster';
import type {
  GPURasterBufferBand,
  GPURasterHaloStage,
  GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getRasterBufferBandNodes,
  snapshotRasterGrid,
  validateRasterGrid
} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../remote-sensing/raster-binding-validation';
import {
  COHERENCE_SCALE_BODY,
  COHERENCE_SCALE_DECLARATIONS,
  getInterferometricCoherenceBody,
  getInterferometricCoherenceDeclarations
} from './interferometric-coherence-kernels';
import {
  COHERENCE_CANONICALIZATION_WORKGROUP_SIDE,
  COHERENCE_COMPONENT_COUNT,
  INTERFEROMETRIC_COHERENCE_PARAMETER_LENGTH,
  MAXIMUM_COHERENCE_CALIBRATION_CELL_COUNT,
  MAXIMUM_INTERFEROMETRIC_COHERENCE_RADIUS
} from './interferometric-coherence-parameters';

/** One complex image as co-located row-major float32 raster bands. */
export type GPUInterferometricComplexBand = {
  real: GPURasterBufferBand<'float32'>;
  imaginary: GPURasterBufferBand<'float32'>;
};

/** Caller-owned packed views with at least one row per raster cell. */
export type GPURasterInterferometricCoherenceOutput = {
  /** Magnitude in [0, 1], or NaN if either image has no normal nonzero component in the window. */
  magnitude: GraphDataView<'float32'>;
  /** Number of paired-valid pixels, including finite zero-valued signals. */
  validCount: GraphDataView<'uint32'>;
  /** 1 if magnitude is defined, 0 otherwise. Subnormal-only images have unusable power. */
  validity: GraphDataView<'uint32'>;
  /** Optional argument of sum(reference * conjugate(secondary)), in radians in [-pi, pi].
   * NaN if magnitude is undefined or the computed complex sum is zero.
   */
  phase?: GraphDataView<'float32'>;
};

export type GPURasterInterferometricCoherenceProps = {
  id?: string;
  /** Both images must already occupy this grid. Window distances are in pixels. */
  grid: GPURasterMetadata;
  reference: GPUInterferometricComplexBand;
  secondary: GPUInterferometricComplexBand;
  /** Centered square-window radius in [0, 8]. Raster edges clip the window. */
  radius: number;
  /** Optional eight float32 words packed by getGPURasterInterferometricCoherenceParameterValues.
   * Rounds the product to float32 before adding the offset. Omit band scale and offset when using
   * this view. Nonfinite parameters or calibration results exclude the corresponding samples.
   */
  parameters?: GraphDataView<'float32'>;
  output: GPURasterInterferometricCoherenceOutput;
};

/**
 * Unweighted complex coherence over paired-valid pixels in a clipped square window.
 * The two power sums and complex cross-product sum use the same pixels. A pair participates
 * when both components of both inputs are valid and finite after calibration. A missing
 * center can have a result from its valid neighbors. A single pair with nonzero normal signals
 * gives unit magnitude within float32 roundoff.
 * For tiled processing, supply a halo of `radius` cells and retain only the core.
 *
 * Compile-time: ID, grid, radius, band metadata, view layouts and the presence of optional views.
 * Per-frame: source values, validity masks and optional calibration parameters. All output cells
 * are overwritten on replay. With fixed band metadata, published raster calibration may fuse
 * multiplication and addition. A calibrated value can reach zero or become nonzero depending on
 * that rounding, changing magnitude, validity and phase. Use `parameters` for separate rounding
 * with the device's float32 rounding mode. Finite subnormal pairs count towards support, but a
 * subnormal-only image has unusable power, yielding validity 0 and NaNs. Values are independently
 * power-of-two normalized before products. Phase remains sensitive to product rounding near cancellation.
 */
export class GPURasterInterferometricCoherence
  implements GPUCommandNodeProducer, GPURasterHaloStage
{
  readonly id: string;
  readonly props: GPURasterInterferometricCoherenceProps;
  readonly requiredHalo: number;
  readonly estimatedCommandNodeCount: number;
  private readonly cellCount: number;
  private readonly transientBuffersByGraph = new WeakMap<object, Map<string, GraphBufferHandle>>();

  constructor(inputProps: GPURasterInterferometricCoherenceProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'reference',
      'secondary',
      'radius',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'raster-interferometric-coherence';
    this.id = id;
    const inputGrid =
      captured.grid &&
      captureConstructionFields(captured.grid, [
        'width',
        'height',
        'affine',
        'pixelInterpretation',
        'coordinateReferenceSystem',
        'level',
        'levelZeroOrigin'
      ]);
    validateRequirement(
      id,
      Array.isArray(inputGrid?.affine),
      'grid.affine must contain six finite values'
    );
    const origin = inputGrid.levelZeroOrigin;
    validateRequirement(
      id,
      origin === undefined ||
        (Array.isArray(origin) &&
          origin.length === 2 &&
          Number.isFinite(origin[0]) &&
          Number.isFinite(origin[1])),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    const grid = snapshotRasterGrid(inputGrid);
    this.cellCount = validateRasterGrid(id, grid);
    validateCapacity(id, 'radius', captured.radius, 0, MAXIMUM_INTERFEROMETRIC_COHERENCE_RADIUS);
    this.requiredHalo = captured.radius;
    const reference = captureComplexBand(id, 'reference', captured.reference, this.cellCount);
    const secondary = captureComplexBand(id, 'secondary', captured.secondary, this.cellCount);
    // Validate published grid metadata with one already-validated borrowed band. The real and
    // imaginary planes of the two images need not have different identifiers across images.
    new GPURaster({id: `${id} grid`, metadata: grid, bands: [reference.real]});
    validateRequirement(
      id,
      Boolean(captured.output),
      'output must provide magnitude, validCount and validity views'
    );
    const output = captureConstructionFields(captured.output, [
      'magnitude',
      'validCount',
      'validity',
      'phase'
    ]);
    const outputs = {
      'output.magnitude': output.magnitude,
      'output.validCount': output.validCount,
      'output.validity': output.validity,
      'output.phase': output.phase
    };
    const identity = {id, contributor: 'GPURasterInterferometricCoherence'};
    const bands = [reference.real, reference.imaginary, secondary.real, secondary.imaginary];
    const parameters = captured.parameters;
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
      validateViewLength(id, 'parameters', parameters, INTERFEROMETRIC_COHERENCE_PARAMETER_LENGTH);
      validateRequirement(
        id,
        bands.every(band => band.scale === undefined && band.offset === undefined),
        'parameters require all component bands to omit scale and offset'
      );
      validateMaximumCount(
        id,
        'grid cell count with parameters',
        this.cellCount,
        MAXIMUM_COHERENCE_CALIBRATION_CELL_COUNT
      );
    }
    for (const [name, view] of Object.entries(outputs)) {
      if (name === 'output.phase' && view === undefined) continue;
      const format = name === 'output.magnitude' || name === 'output.phase' ? 'float32' : 'uint32';
      validateRequirement(id, view !== undefined, `${name} must be one packed view`);
      validateSinglePackedView(view, [format], identity, name);
      validateRequirement(
        id,
        view.length >= this.cellCount,
        `${name} must hold at least ${this.cellCount} rows`
      );
    }
    const inputs = {
      'reference.real.storage.values': reference.real.storage.values,
      'reference.real.validity': reference.real.validity,
      'reference.imaginary.storage.values': reference.imaginary.storage.values,
      'reference.imaginary.validity': reference.imaginary.validity,
      'secondary.real.storage.values': secondary.real.storage.values,
      'secondary.real.validity': secondary.real.validity,
      'secondary.imaginary.storage.values': secondary.imaginary.storage.values,
      'secondary.imaginary.validity': secondary.imaginary.validity,
      parameters
    };
    validateWritableBuffersDisjointFromReadOnly(identity, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    this.estimatedCommandNodeCount =
      1 + bands.filter(needsCanonicalization).length + Number(parameters !== undefined);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = Object.freeze({...captured, grid, reference, secondary, output});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, cellCount, props} = this;
    const {grid, radius, reference, secondary, parameters, output} = props;
    const inputBands = {
      referenceReal: reference.real,
      referenceImaginary: reference.imaginary,
      secondaryReal: secondary.real,
      secondaryImaginary: secondary.imaginary
    };
    const inputViews = Object.values(inputBands).flatMap(band => [
      band.storage.values,
      band.validity
    ]);
    const views = [...inputViews, parameters, ...Object.values(output)].filter(
      view => view !== undefined
    );
    validateGraphViewsBelongToGraph(id, graph, views);
    const hasCanonicalization = Object.values(inputBands).some(needsCanonicalization);
    const scaledComponentCount = cellCount * COHERENCE_COMPONENT_COUNT;
    validateRasterStorageBindings(graph, id, views, {
      ...(hasCanonicalization
        ? {'canonical band plane': cellCount * Float32Array.BYTES_PER_ELEMENT}
        : {}),
      ...(parameters
        ? {'scaled components': scaledComponentCount * Float32Array.BYTES_PER_ELEMENT}
        : {})
    });
    const {limits} = graph.device;
    validateMaximumCount(
      id,
      'storage bindings per coherence kernel',
      parameters ? 6 : output.phase ? 8 : 7,
      limits.maxStorageBuffersPerShaderStage
    );
    if (hasCanonicalization) {
      // Check the published radius-zero stencil before its helper reserves scratch views.
      const side = COHERENCE_CANONICALIZATION_WORKGROUP_SIDE;
      validateMaximumCount(
        id,
        'grid.width canonicalization workgroups',
        Math.ceil(grid.width / side),
        limits.maxComputeWorkgroupsPerDimension
      );
      validateMaximumCount(
        id,
        'grid.height canonicalization workgroups',
        Math.ceil(grid.height / side),
        limits.maxComputeWorkgroupsPerDimension
      );
      validateMaximumCount(
        id,
        'canonicalization workgroup side',
        side,
        Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeWorkgroupSizeY)
      );
      validateMaximumCount(
        id,
        'canonicalization workgroup invocations',
        side ** 2,
        limits.maxComputeInvocationsPerWorkgroup
      );
      validateMaximumCount(
        id,
        'canonicalization workgroup bytes',
        side ** 2 * 2 * Float32Array.BYTES_PER_ELEMENT,
        limits.maxComputeWorkgroupStorageSize
      );
    }
    const nodes: GPUCommandNode<Parameters>[] = [];
    let transientBuffers = this.transientBuffersByGraph.get(graph);
    if (!transientBuffers) {
      transientBuffers = new Map<string, GraphBufferHandle>();
      this.transientBuffersByGraph.set(graph, transientBuffers);
    }
    const inputBindings = Object.entries(inputBands).map(([name, band]) => {
      // Raw float32 planes can be loaded directly. Reuse the published radius-zero raster
      // neighborhood through the same canonicalizer as GPURasterFocalPairs for metadata-bearing bands.
      const source = needsCanonicalization(band)
        ? getRasterBufferBandNodes(
            graph,
            `${id}-internal-${name}`,
            band,
            grid,
            true,
            transientBuffers
          )
        : {band, nodes: []};
      nodes.push(...source.nodes);
      return getWGSLKernelBinding(name, source.band.storage.values);
    });
    let bindings = inputBindings;
    if (parameters) {
      const bufferId = `${id}-internal-scaled-components`;
      let buffer = transientBuffers.get(bufferId);
      if (!buffer) {
        buffer = graph.createTransientBuffer({
          id: bufferId,
          byteLength: scaledComponentCount * Float32Array.BYTES_PER_ELEMENT,
          usage: Buffer.STORAGE
        });
        transientBuffers.set(bufferId, buffer);
      }
      const scaled = graph.createDataView(buffer, {
        format: 'float32',
        length: scaledComponentCount
      });
      const parameterBinding = getWGSLKernelBinding('parameters', parameters);
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-scale-components`,
          operation: 'GPURasterInterferometricCoherence',
          invocationCount: cellCount,
          bindings: [
            ...inputBindings,
            parameterBinding,
            getWGSLKernelBinding('scaledComponents', scaled, 'read_write')
          ],
          declarations: COHERENCE_SCALE_DECLARATIONS,
          body: COHERENCE_SCALE_BODY
        })
      );
      bindings = [getWGSLKernelBinding('scaledComponents', scaled), parameterBinding];
    }
    bindings.push(
      getWGSLKernelBinding('magnitude', output.magnitude, 'read_write'),
      getWGSLKernelBinding('validCount', output.validCount, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write')
    );
    if (output.phase) bindings.push(getWGSLKernelBinding('phase', output.phase, 'read_write'));
    const writePhase = output.phase !== undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-coherence`,
        operation: 'GPURasterInterferometricCoherence',
        invocationCount: cellCount,
        bindings,
        declarations: getInterferometricCoherenceDeclarations(
          grid.width,
          grid.height,
          radius,
          writePhase,
          parameters !== undefined
        ),
        body: getInterferometricCoherenceBody(writePhase)
      })
    );
    return nodes;
  }
}

function captureComplexBand(
  id: string,
  name: string,
  input: GPUInterferometricComplexBand,
  cellCount: number
): GPUInterferometricComplexBand {
  validateRequirement(id, Boolean(input), `${name} must provide real and imaginary bands`);
  const bands = captureConstructionFields(input, ['real', 'imaginary']);
  return Object.freeze({
    real: captureBand(id, `${name}.real`, bands.real, cellCount),
    imaginary: captureBand(id, `${name}.imaginary`, bands.imaginary, cellCount)
  });
}

function captureBand(
  id: string,
  name: string,
  input: GPURasterBufferBand<'float32'>,
  cellCount: number
): GPURasterBufferBand<'float32'> {
  validateRequirement(id, Boolean(input), `${name} must be a buffer-backed float32 raster band`);
  const band = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    `${name}.id must be nonempty`
  );
  validateRequirement(id, band.format === 'float32', `${name}.format must be float32`);
  const storage = band.storage && captureConstructionFields(band.storage, ['kind', 'values']);
  validateRequirement(id, storage?.kind === 'buffer', `${name}.storage.kind must be buffer`);
  const identity = {id, contributor: 'GPURasterInterferometricCoherence'};
  validateSinglePackedView(storage.values, ['float32'], identity, `${name}.storage.values`);
  validateViewLength(id, `${name}.storage.values`, storage.values, cellCount);
  if (band.validity !== undefined) {
    validateSinglePackedView(band.validity, ['uint32'], identity, `${name}.validity`);
    validateViewLength(id, `${name}.validity`, band.validity, cellCount);
    validateRequirement(
      id,
      band.validity.buffer.graph === storage.values.buffer.graph,
      `${name}.validity must belong to the same graph as ${name}.storage.values`
    );
  }
  for (const field of ['scale', 'offset', 'noDataValue'] as const) {
    const value = band[field];
    if (value === undefined) continue;
    validateRequirement(
      id,
      typeof value === 'number' &&
        (Number.isFinite(Math.fround(value)) || (field === 'noDataValue' && Number.isNaN(value))),
      `${name}.${field} must be ${field === 'noDataValue' ? 'NaN or ' : ''}a finite float32 value`
    );
  }
  return Object.freeze({...band, storage});
}

function needsCanonicalization(band: GPURasterBufferBand<'float32'>): boolean {
  return (
    band.validity !== undefined ||
    band.noDataValue !== undefined ||
    band.scale !== undefined ||
    band.offset !== undefined
  );
}
