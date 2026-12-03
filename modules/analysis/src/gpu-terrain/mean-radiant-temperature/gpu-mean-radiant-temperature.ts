// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterParameters
} from '../../raster-analysis/raster-band-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  getMeanRadiantTemperatureBody,
  MEAN_RADIANT_TEMPERATURE_DECLARATIONS
} from './mean-radiant-temperature-kernels';
import {
  GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH,
  MEAN_RADIANT_TEMPERATURE_ID
} from './mean-radiant-temperature-parameters';

export type GPUMeanRadiantTemperatureOutput = {
  /** Packed float32 mean radiant temperature in °C, with NaN for invalid cells. */
  temperature: GraphDataView<'float32'>;
  /** Packed per-cell flags. 1 means an outdoor estimate was written. */
  validity: GraphDataView<'uint32'>;
  /**
   * approximation is 1 on every submission. Its word may share a buffer handle
   * with a disjoint output view because a separate dispatch writes it.
   */
  status: Required<GPUApproximationStatusPort>;
};

export type GPUMeanRadiantTemperatureProps = {
  /** Node ID prefix. Defaults to 'mean-radiant-temperature'. */
  id?: string;
  /** Grid shared by all inputs. Output cells follow this grid's affine and storage order. */
  grid: GPURasterMetadata;
  /** Packed uint32, 0 for an outdoor receiver and nonzero for a building. Identity calibration. */
  buildingMask: GPURasterBufferBand<'uint32'>;
  /** Material for all above-horizon obstructions. Defaults to 'urban' (wall properties). */
  obstructionModel?: 'urban' | 'terrain-only';
  /** Fraction of open diffuse horizontal irradiance from the sky, in [0, 1]. */
  irradianceSkyViewFactor: GraphDataView<'float32'>;
  /**
   * Current solar disk visibility in [0, 1], from the same surface as the sky-view factor.
   * Supply zero when the entire disk is below the astronomical horizon.
   */
  sunVisibility: GraphDataView<'float32'>;
  /**
   * Optional horizontal direct + sky-diffuse irradiance in W/m², before wall reflections.
   * For example, GPUSolarIrradiance insolation for one sun-table row of numerically unit duration
   * with no slope/aspect. If absent, the contributor projects the beam using sunVisibility and
   * multiplies diffuse horizontal irradiance by irradianceSkyViewFactor. Used when the sun center
   * is above the astronomical horizon. The cardinal beam uses sunVisibility independently.
   */
  horizontalIrradiance?: GraphDataView<'float32'>;
  /** Packed 12-float meteorological record, see getGPUMeanRadiantTemperatureParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned destinations, disjoint from inputs. */
  output: GPUMeanRadiantTemperatureOutput;
};

/**
 * Six-direction mean radiant temperature for a standing person, after Lindberg et al. (2008),
 * equations (1)–(2), DOI 10.1007/s00484-008-0162-7.
 *
 * One invocation owns each cell. Cardinal panels share a uniform equivalent horizon derived
 * from the horizontal irradiance sky-view factor. The selected obstruction model applies one
 * material to the blocked upper hemisphere: wall properties for 'urban', ground properties
 * for 'terrain-only'. 'Urban' uses wall properties for terrain obstructions in a mixed skyline.
 * Ground occupies the lower hemisphere. Obstruction illumination is spatially uniform and sky
 * diffuse is isotropic. Ground reflection includes the shortwave already reflected by obstructions.
 * The cardinal beam follows visible disk fraction, including a partially risen disk.
 *
 * Compile-time: grid, mask metadata, obstruction model, view shapes, and presence of optional views.
 * Per-frame: parameters and all input contents. Any nonfinite or out-of-range live input makes
 * that cell invalid. Buildings and invalid cells receive NaN with validity zero on every replay.
 * No ground distances are inferred here; supply co-registered radiation inputs.
 */
export class GPUMeanRadiantTemperature implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: Readonly<GPUMeanRadiantTemperatureOutput>;

  private readonly props: Readonly<GPUMeanRadiantTemperatureProps>;
  private readonly cellCount: number;
  private readonly terrainOnly: boolean;

  constructor(inputProps: GPUMeanRadiantTemperatureProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'buildingMask',
      'obstructionModel',
      'irradianceSkyViewFactor',
      'sunVisibility',
      'horizontalIrradiance',
      'parameters',
      'output'
    ]);
    const id = props.id ?? MEAN_RADIANT_TEMPERATURE_ID;
    this.id = id;
    const grid = snapshotRasterGrid(props.grid);
    this.cellCount = validateRasterGrid(id, grid);
    const obstructionModel = props.obstructionModel ?? 'urban';
    validateRequirement(
      id,
      obstructionModel === 'urban' || obstructionModel === 'terrain-only',
      'obstructionModel must be urban or terrain-only'
    );
    this.terrainOnly = obstructionModel === 'terrain-only';
    const mask = captureConstructionFields(props.buildingMask, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    const storage = captureConstructionFields(mask.storage, ['kind', 'values']);
    const buildingMask = Object.freeze({...mask, storage});
    validateRequirement(
      id,
      mask.format === 'uint32' && storage.kind === 'buffer',
      'buildingMask must be a packed uint32 buffer band'
    );
    validateRequirement(
      id,
      (mask.scale ?? 1) === 1 && (mask.offset ?? 0) === 0,
      'buildingMask scale and offset must be 1 and 0'
    );
    if (mask.noDataValue !== undefined) {
      validateCapacity(id, 'buildingMask.noDataValue', mask.noDataValue, 0, 0xffffffff);
    }

    const destinations = captureConstructionFields(props.output, [
      'temperature',
      'validity',
      'status'
    ]);
    const status = captureWritableStatusFields(id, destinations.status, ['approximation']);
    this.output = Object.freeze({...destinations, status});
    this.props = Object.freeze({...props, grid, buildingMask, output: this.output});

    for (const [name, view, format] of [
      ['buildingMask.storage.values', storage.values, 'uint32'],
      ['irradianceSkyViewFactor', props.irradianceSkyViewFactor, 'float32'],
      ['sunVisibility', props.sunVisibility, 'float32'],
      ['output.temperature', this.output.temperature, 'float32'],
      ['output.validity', this.output.validity, 'uint32'],
      ...(mask.validity ? ([['buildingMask.validity', mask.validity, 'uint32']] as const) : []),
      ...(props.horizontalIrradiance
        ? ([['horizontalIrradiance', props.horizontalIrradiance, 'float32']] as const)
        : [])
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, this.cellCount);
    }
    new GPURaster({id: `${id} grid/buildingMask`, metadata: grid, bands: [buildingMask]});
    validateRasterParameters(id, props.parameters, GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH);
    validateSinglePackedView(status.approximation, ['uint32'], `${id} output.status.approximation`);
    validateViewLength(id, 'output.status.approximation', status.approximation, 1);

    const outputs = {
      'output.temperature': this.output.temperature,
      'output.validity': this.output.validity,
      'output.status.approximation': status.approximation
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      'buildingMask.storage.values': storage.values,
      'buildingMask.validity': mask.validity,
      irradianceSkyViewFactor: props.irradianceSkyViewFactor,
      sunVisibility: props.sunVisibility,
      horizontalIrradiance: props.horizontalIrradiance,
      parameters: props.parameters
    });
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {'output.temperature': this.output.temperature, 'output.validity': this.output.validity},
      {strictAlignedBindings: true}
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, output} = this;
    const {buildingMask, irradianceSkyViewFactor, sunVisibility, horizontalIrradiance, parameters} =
      props;
    const bindings: WGSLKernelBinding[] = [
      {name: 'buildingValues', view: buildingMask.storage.values, type: 'u32', access: 'read'},
      {name: 'skyFractions', view: irradianceSkyViewFactor, type: 'f32', access: 'read'},
      {name: 'sunFractions', view: sunVisibility, type: 'f32', access: 'read'},
      {name: 'settings', view: parameters, type: 'f32', access: 'read'},
      {name: 'temperatureValues', view: output.temperature, type: 'f32', access: 'read_write'},
      {name: 'validityValues', view: output.validity, type: 'u32', access: 'read_write'}
    ];
    if (buildingMask.validity) {
      bindings.push({
        name: 'buildingValidity',
        view: buildingMask.validity,
        type: 'u32',
        access: 'read'
      });
    }
    if (horizontalIrradiance) {
      bindings.push({
        name: 'horizontalValues',
        view: horizontalIrradiance,
        type: 'f32',
        access: 'read'
      });
    }
    validateGraphViewsBelongToGraph(id, graph, [
      ...bindings.map(binding => binding.view),
      output.status.approximation
    ]);
    validateTerrainBindings(graph, id, props);
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-temperature`,
        operation: 'GPUMeanRadiantTemperature',
        bindings,
        invocationCount: this.cellCount,
        declarations: MEAN_RADIANT_TEMPERATURE_DECLARATIONS,
        body: getMeanRadiantTemperatureBody(
          Boolean(horizontalIrradiance),
          Boolean(buildingMask.validity),
          buildingMask.noDataValue,
          this.terrainOnly
        )
      }),
      createFillNode(graph, {
        id: `${id}-approximation`,
        operation: 'GPUMeanRadiantTemperature',
        view: output.status.approximation,
        type: 'u32',
        value: '1u'
      })
    ];
  }
}
