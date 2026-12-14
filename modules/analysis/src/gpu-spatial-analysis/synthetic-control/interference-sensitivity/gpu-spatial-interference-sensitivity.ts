// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {snapshotWeightsDescription} from '../../spatial-weights/weights-construction-snapshot';
import {
  DIFFERENCE_STATUS_FIELDS,
  GPUSpatialSyntheticControl,
  type GPUSpatialDifferenceInDifferencesOutput,
  type GPUSpatialDifferenceInDifferencesProps
} from '../gpu-spatial-synthetic-control';
import {
  SPATIAL_CAUSAL_MAXIMUM_PERIOD_COUNT,
  SPATIAL_DID_MAXIMUM_UNIT_COUNT,
  SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE
} from '../spatial-causal-parameters';
import {
  captureInterferenceConfigurations,
  SPATIAL_INTERFERENCE_MAXIMUM_CONFIGURATION_COUNT,
  SPATIAL_INTERFERENCE_SENSITIVITY_ID
} from './interference-sensitivity-parameters';

export type GPUSpatialInterferenceSensitivityOutput = GPUSpatialDifferenceInDifferencesOutput & {
  /**
   * One packed row in order [untreated at zero, untreated at positive, treated at zero,
   * treated at positive exposure]. All four counts are zero if weight evidence is incomplete
   * or any treatment or exposure value is unusable. Independent of the outcome and cluster data.
   * Use validity to check whether the fit produced separately estimable effects.
   */
  supportCounts: GraphDataView<'uint32x4'>;
};

export type GPUSpatialInterferenceSensitivityProps = Omit<
  GPUSpatialDifferenceInDifferencesProps,
  'method' | 'spatialWeights' | 'output'
> & {
  /** CSR exposure mappings in caller order. Scale their weights to vary interference strength. */
  configurations: readonly {
    spatialWeights: GPUSpatialDifferenceInDifferencesProps['spatialWeights'];
    output: GPUSpatialInterferenceSensitivityOutput;
  }[];
};

/**
 * Reference-tier sensitivity of spillover DiD to a bounded set of exposure mappings.
 * Compile-time: panel shape, intervention boundary, configuration order and view bindings.
 * Per-frame: outcomes, treatment, clusters, tolerance, CSR contents and input certificates.
 * Each configuration publishes its own fit, support counts and status into caller-owned views.
 */
export class GPUSpatialInterferenceSensitivity implements GPUCommandNodeProducer {
  static readonly limits = Object.freeze({
    maximumConfigurationCount: SPATIAL_INTERFERENCE_MAXIMUM_CONFIGURATION_COUNT,
    maximumUnitCount: SPATIAL_DID_MAXIMUM_UNIT_COUNT,
    maximumPeriodCount: SPATIAL_CAUSAL_MAXIMUM_PERIOD_COUNT
  });

  readonly id: string;
  readonly inference = SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE;
  readonly estimatedCommandNodeCount: number;
  private readonly unitCount: number;
  private readonly treatment: GraphDataView<'uint32'>;
  private readonly configurations: readonly {
    fit: GPUSpatialSyntheticControl;
    output: GPUSpatialInterferenceSensitivityOutput;
  }[];
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(input: GPUSpatialInterferenceSensitivityProps) {
    const {
      id = SPATIAL_INTERFERENCE_SENSITIVITY_ID,
      configurations,
      ...panel
    } = captureConstructionFields(input, [
      'id',
      'configurations',
      'unitCount',
      'periodCount',
      'preTreatmentPeriodCount',
      'outcomes',
      'parameters',
      'treatment',
      'clusterIds'
    ]);
    const capturedConfigurations = captureInterferenceConfigurations(id, configurations, true);
    this.id = id;
    this.unitCount = panel.unitCount;
    this.treatment = panel.treatment;
    const inputs: Record<string, GraphDataView | undefined> = {
      outcomes: panel.outcomes,
      parameters: panel.parameters,
      treatment: panel.treatment,
      clusterIds: panel.clusterIds
    };
    const outputs: Record<string, GraphDataView> = {};

    this.configurations = capturedConfigurations.map((configuration, configurationIndex) => {
      const name = `configurations[${configurationIndex}]`;
      validateRequirement(
        id,
        typeof configuration === 'object' && configuration !== null,
        `${name} must supply spatialWeights and output`
      );
      const {spatialWeights: weightPort, output: outputPort} = captureConstructionFields(
        configuration,
        ['spatialWeights', 'output']
      );
      validateRequirement(
        id,
        typeof weightPort === 'object' && weightPort !== null,
        `${name}.spatialWeights must be a square CSR port`
      );
      validateRequirement(
        id,
        typeof outputPort === 'object' && outputPort !== null,
        `${name}.output must be a caller-owned view map`
      );
      const fields = captureConstructionFields(outputPort, [
        'exposure',
        'coefficients',
        'standardErrors',
        'validity',
        'clusterCount',
        'status',
        'supportCounts'
      ]);
      validateRequirement(
        id,
        typeof fields.status === 'object' && fields.status !== null,
        `${name}.output.status must be a map of uint32 scalar views`
      );
      const status = captureWritableStatusFields(
        id,
        fields.status,
        DIFFERENCE_STATUS_FIELDS,
        `${name}.output.status`
      );
      const output = {...fields, status};
      const supportName = `${name}.output.supportCounts`;
      validateViewLength(id, supportName, output.supportCounts, 1);
      validateSinglePackedView(output.supportCounts, ['uint32x4'], `${id} ${supportName}`, id);
      const spatialWeights = snapshotWeightsDescription(weightPort);
      const fit = new GPUSpatialSyntheticControl({
        ...panel,
        id: `${id}-configuration-${configurationIndex}`,
        method: 'difference-in-differences',
        spatialWeights,
        output
      });
      for (const field of ['offsets', 'neighbors', 'weights', 'distances'] as const) {
        inputs[`${name}.spatialWeights.${field}`] = spatialWeights[field];
      }
      for (const [field, view] of Object.entries(spatialWeights.status ?? {})) {
        inputs[`${name}.spatialWeights.status.${field}`] = view;
      }
      const {status: _status, ...views} = output;
      for (const [field, view] of Object.entries(views)) outputs[`${name}.output.${field}`] = view;
      for (const field of DIFFERENCE_STATUS_FIELDS) {
        outputs[`${name}.output.status.${field}`] = status[field];
      }
      return {fit, output};
    });
    const destinations = Object.values(outputs);
    validateRequirement(
      id,
      new Set(destinations.map(getGraphViewBufferIdentity)).size === destinations.length,
      'configurations output views must use distinct buffers across all configurations'
    );
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.views = {...inputs, ...outputs};
    this.estimatedCommandNodeCount = this.configurations.reduce(
      (count, {fit}) => count + fit.estimatedCommandNodeCount + 1,
      0
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    return this.configurations.flatMap(({fit, output}) => [
      ...fit.getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${fit.id}-support`,
        operation: 'GPUSpatialInterferenceSensitivity',
        // contract-allow: single-invocation support visits at most SPATIAL_DID_MAXIMUM_UNIT_COUNT = 256 rows.
        invocationCount: 1,
        workgroupSize: 32,
        bindings: [
          getWGSLKernelBinding('treatment', this.treatment),
          getWGSLKernelBinding('exposure', output.exposure),
          getWGSLKernelBinding('inputIncomplete', output.status.inputIncomplete),
          getWGSLKernelBinding('supportCounts', output.supportCounts, 'read_write')
        ],
        declarations: IS_FINITE_VALUE_WGSL,
        body: `
var counts = vec4u(0u);
if (inputIncomplete[inputIncompleteOffset] == 0u) {
  for (var unit = 0u; unit < ${this.unitCount}u; unit++) {
    let group = treatment[treatmentOffset + unit];
    let dose = exposure[exposureOffset + unit];
    if (group > 1u || !isFiniteValue(dose) || dose < 0.0) {
      counts = vec4u(0u);
      break;
    }
    let cell = 2u * group + select(0u, 1u, dose > 0.0);
    counts[cell] += 1u;
  }
}
supportCounts[supportCountsOffset] = counts.x;
supportCounts[supportCountsOffset + 1u] = counts.y;
supportCounts[supportCountsOffset + 2u] = counts.z;
supportCounts[supportCountsOffset + 3u] = counts.w;`
      })
    ]);
  }
}
