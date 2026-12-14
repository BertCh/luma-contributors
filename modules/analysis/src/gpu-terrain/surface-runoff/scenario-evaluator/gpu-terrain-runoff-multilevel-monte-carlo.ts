// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUMultilevelMonteCarlo,
  type GPUMultilevelMonteCarloOutput,
  type GPUMultilevelMonteCarloProps
} from '../../../analysis-core/multilevel-monte-carlo/index';
import {validateRasterReprojectionCRS} from '../../../raster-analysis/raster-band-utils';
import {
  getPublishEagerRunoffCostWGSL,
  PUBLISH_RUNOFF_SCENARIO_DECLARATIONS_WGSL
} from './terrain-runoff-scenario-kernels';
import {
  captureRunoffScenarioLevel,
  declareRunoffScenarioPath,
  preflightRunoffScenario,
  validateRunoffForcing,
  validateRunoffScenarioPorts,
  validateRunoffScenarioView,
  type GPUTerrainRunoffScenarioLevel,
  type RunoffScenarioLevel
} from './terrain-runoff-scenario-level';
import {
  MAXIMUM_RUNOFF_PATHS_PER_PHASE,
  RUNOFF_MONTE_CARLO_ID,
  RUNOFF_SCENARIO_OPERATION
} from './terrain-runoff-scenario-parameters';

export type GPUTerrainRunoffMultilevelMonteCarloOutput = GPUMultilevelMonteCarloOutput & {
  /**
   * Caller-owned response table, 8 * max(pilotSampleCount, maximumSampleCount) float32 rows.
   * Row = ((scenario & 3) * 2 + level) * stride + sampleIndex, where
   * scenario = scenarioOffset + 2 * term + phase, pilot phase = 0 and production phase = 1.
   * Level 0 is coarse and 1 is fine. Unused rows are unspecified. Nonfinite responses mark failures.
   */
  readonly responses: GraphDataView<'float32'>;
  /** Cost of all eager pilot and production evaluations, including failures and unused paths. */
  readonly eagerForwardCost: GraphDataView<'float32'>;
};

export type GPUTerrainRunoffMultilevelMonteCarloProps = Pick<
  GPUMultilevelMonteCarloProps,
  'id' | 'method' | 'parameters' | 'pilotSampleCount' | 'maximumSampleCount'
> & {
  /** Same metric, pixel-area domain as fine, with integer nesting and identical outer boundary. */
  readonly coarse: GPUTerrainRunoffScenarioLevel;
  /** Caller supplies the fine DEM and both levels' native parameter templates. */
  readonly fine: GPUTerrainRunoffScenarioLevel;
  /** Two float32 words from getGPUTerrainRunoffForcingParameterValues, common to both levels. */
  readonly forcing: GraphDataView<'float32'>;
  readonly output: GPUTerrainRunoffMultilevelMonteCarloOutput;
};

/**
 * Estimates the expected end-time whole-domain stored volume in m³. Runs the native runoff graph
 * for each declared path, then serves those scalar responses to the existing estimator. Adjacent
 * levels share the same forcing draw. Term 0 of multilevel uses only the coarse model.
 *
 * Compile-time: method, budgets, fixed step sizes, observation steps, grid and band metadata,
 * view identities and layouts. Per-frame: DEM, forcing, native parameter templates and estimator
 * parameters. Each observation workspace retains the last path at that level with its native
 * state and ledger. Every path starts dry.
 *
 * Reference tier: the estimator selects the production prefix and reports statistical cost
 * for consumed paths. The adapter eagerly evaluates the full bounded path capacity.
 */
export class GPUTerrainRunoffMultilevelMonteCarlo implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly coarse: RunoffScenarioLevel;
  private readonly fine: RunoffScenarioLevel;
  private readonly estimator: GPUMultilevelMonteCarlo;
  private readonly configuration: Pick<
    GPUTerrainRunoffMultilevelMonteCarloProps,
    'forcing' | 'parameters' | 'pilotSampleCount' | 'maximumSampleCount' | 'method'
  >;
  private readonly responses: GraphDataView<'float32'>;
  private readonly eagerForwardCost: GraphDataView<'float32'>;
  private readonly stride: number;
  private readonly ports: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUTerrainRunoffMultilevelMonteCarloProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'method',
      'parameters',
      'pilotSampleCount',
      'maximumSampleCount',
      'coarse',
      'fine',
      'forcing',
      'output'
    ]);
    const {
      method = 'multilevel',
      parameters,
      pilotSampleCount,
      maximumSampleCount,
      forcing
    } = fields;
    const id = fields.id ?? RUNOFF_MONTE_CARLO_ID;
    validateCapacity(id, 'pilotSampleCount', pilotSampleCount, 2, MAXIMUM_RUNOFF_PATHS_PER_PHASE);
    validateCapacity(
      id,
      'maximumSampleCount',
      maximumSampleCount,
      2,
      MAXIMUM_RUNOFF_PATHS_PER_PHASE
    );
    validateRunoffForcing(id, forcing);
    validateRequirement(
      id,
      fields.output != null,
      'output must supply estimator and response views'
    );
    const {
      responses,
      eagerForwardCost,
      status: callerStatus,
      ...estimatorViews
    } = captureConstructionFields(fields.output, [
      'responses',
      'eagerForwardCost',
      'mean',
      'variance',
      'pilotVariance',
      'sampleCount',
      'estimate',
      'estimatedMSE',
      'estimatedCost',
      'controlCoefficient',
      'validity',
      'status'
    ]);
    const stride = Math.max(pilotSampleCount, maximumSampleCount);
    validateRunoffScenarioView(id, 'output.responses', responses, 8 * stride);
    validateRunoffScenarioView(id, 'output.eagerForwardCost', eagerForwardCost, 1);
    validateRequirement(
      id,
      callerStatus != null,
      'output.status must supply invalidCount and approximation'
    );
    const status = captureWritableStatusFields(id, callerStatus, ['invalidCount', 'approximation']);
    const output = {...estimatorViews, status};
    const coarse = captureRunoffScenarioLevel(`${id} coarse`, fields.coarse);
    const fine = captureRunoffScenarioLevel(`${id} fine`, fields.fine);
    validateCoupledRunoffLevels(id, coarse, fine);

    const estimator = new GPUMultilevelMonteCarlo({
      id: `${id}-estimator`,
      method,
      levelCount: 2,
      parameters,
      pilotSampleCount,
      maximumSampleCount,
      modelParameters: responses,
      modelWGSL: getRunoffResponseLookupWGSL(stride),
      output
    });
    const coarseInputs = Object.fromEntries(
      Object.entries(coarse.inputs).map(([name, view]) => [`coarse.${name}`, view])
    );
    const fineInputs = Object.fromEntries(
      Object.entries(fine.inputs).map(([name, view]) => [`fine.${name}`, view])
    );
    const coarseOutputs = Object.fromEntries(
      Object.entries(coarse.outputs).map(([name, view]) => [`coarse.${name}`, view])
    );
    const fineOutputs = Object.fromEntries(
      Object.entries(fine.outputs).map(([name, view]) => [`fine.${name}`, view])
    );
    const inputs = {forcing, parameters, ...coarseInputs, ...fineInputs};
    const estimatorOutputs = {...estimatorViews, ...status};
    const workspaceOutputs = {...coarseOutputs, ...fineOutputs, responses, eagerForwardCost};
    // The estimator checks its own output ranges. Runoff workspaces use dedicated buffers
    // and must stay separate from both estimator inputs and estimator publications.
    validateRunoffScenarioPorts(id, inputs, workspaceOutputs, estimatorOutputs);
    const termCount = method === 'control-variate' ? 1 : 2;
    this.estimatedCommandNodeCount =
      1 +
      estimator.estimatedCommandNodeCount +
      (pilotSampleCount + maximumSampleCount) *
        (termCount * coarse.estimatedCommandNodeCount + fine.estimatedCommandNodeCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.coarse = coarse;
    this.fine = fine;
    this.estimator = estimator;
    this.configuration = {method, parameters, forcing, pilotSampleCount, maximumSampleCount};
    this.responses = responses;
    this.eagerForwardCost = eagerForwardCost;
    this.stride = stride;
    this.ports = {...inputs, ...estimatorOutputs, ...workspaceOutputs};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, coarse, fine, stride, responses} = this;
    const {method, forcing, parameters, pilotSampleCount, maximumSampleCount} = this.configuration;
    preflightRunoffScenario(graph, id, this.ports, {coarse, fine});
    const nodes: GPUCommandNode<Parameters>[] = [];
    const termCount = method === 'control-variate' ? 1 : 2;
    for (let term = 0; term < termCount; term++) {
      for (const [phase, count] of [pilotSampleCount, maximumSampleCount].entries()) {
        const scenarioLane = 2 * term + phase;
        const levels = method === 'control-variate' || term === 1 ? [coarse, fine] : [coarse];
        for (let sampleIndex = 0; sampleIndex < count; sampleIndex++) {
          for (const [levelIndex, level] of levels.entries()) {
            nodes.push(
              ...declareRunoffScenarioPath(
                graph,
                `${id}-term-${term}-phase-${phase}-path-${sampleIndex}-level-${levelIndex}`,
                level,
                {
                  forcing,
                  seedWords: parameters,
                  tableStride: stride,
                  scenarioLane,
                  sampleIndex,
                  result: responses,
                  outputRow: levelIndex * stride + sampleIndex
                }
              )
            );
          }
        }
      }
    }
    const pathsPerTerm = pilotSampleCount + maximumSampleCount;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-eager-cost`,
        operation: RUNOFF_SCENARIO_OPERATION,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('settings', parameters),
          getWGSLKernelBinding('eagerCost', this.eagerForwardCost, 'read_write')
        ],
        declarations: PUBLISH_RUNOFF_SCENARIO_DECLARATIONS_WGSL,
        body: getPublishEagerRunoffCostWGSL(termCount * pathsPerTerm, pathsPerTerm)
      })
    );
    nodes.push(...this.estimator.getCommandNodes(graph));
    return nodes;
  }
}

function validateCoupledRunoffLevels(
  id: string,
  coarse: RunoffScenarioLevel,
  fine: RunoffScenarioLevel
): void {
  const coarseGrid = coarse.forward.grid;
  const fineGrid = fine.forward.grid;
  const ratio = fineGrid.width / coarseGrid.width;
  validateRasterReprojectionCRS(`${id} coarse.grid and fine.grid`, coarseGrid, fineGrid, false);
  validateRequirement(
    id,
    Number.isInteger(ratio) &&
      ratio >= 2 &&
      fineGrid.height === ratio * coarseGrid.height &&
      coarseGrid.affine.every((value, index) => {
        const fineValue = fineGrid.affine[index];
        if (index === 2 || index === 5) return value === fineValue;
        const scaled = fineValue * ratio;
        // Products such as 3 * 0.1 can round away from the equivalent coarse literal.
        const tolerance = 2 * Number.EPSILON * Math.max(Math.abs(value), Math.abs(scaled));
        return Math.abs(value - scaled) <= tolerance;
      }),
    'fine.grid must be an integer subdivision (factor at least 2) of coarse.grid with the same affine footprint'
  );
  validateRequirement(
    id,
    coarse.forward.boundary === fine.forward.boundary,
    'coarse.boundary and fine.boundary must match'
  );
  validateRequirement(
    id,
    coarse.observations.length === fine.observations.length &&
      coarse.observations.every(
        ({stepCount}, index) =>
          stepCount * coarse.timeStep === fine.observations[index].stepCount * fine.timeStep
      ),
    'coarse and fine observations must match in physical time (stepCount times float32 timeStep)'
  );
}

function getRunoffResponseLookupWGSL(stride: number): string {
  return /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let row = ((key.scenario & 3u) * 2u + level) * ${stride}u + key.sampleIndex;
  return readMultilevelMonteCarloModelParameter(row);
}
`;
}
