// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUEnsembleCMAESModel,
  GPUEnsembleCMAESModelContext
} from '../../../analysis-core/cma-es/index';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureRunoffScenarioLevel,
  declareRunoffScenarioPath,
  preflightRunoffScenario,
  validateRunoffForcing,
  validateRunoffScenarioPorts,
  validateRunoffScenarioView,
  type GPUTerrainRunoffScenarioLevel
} from './terrain-runoff-scenario-level';
import {RUNOFF_CMA_ES_ID} from './terrain-runoff-scenario-parameters';

export type GPUTerrainRunoffCMAESScenario = {
  readonly level: GPUTerrainRunoffScenarioLevel;
  /** Two float32 words from getGPUTerrainRunoffForcingParameterValues. */
  readonly forcing: GraphDataView<'float32'>;
  /** Nonnegative observed whole-domain volumes in m³, one per level.observations entry. */
  readonly observedVolume: GraphDataView<'float32'>;
};

export type BindGPUTerrainRunoffCMAESScenario = <Parameters>(
  graph: GPUCommandGraph<Parameters>
) => GPUTerrainRunoffCMAESScenario;

/**
 * Creates GPUEnsembleCMAES.addModelNodes for one fitted parameter, a nonnegative rainfall multiplier.
 * The binder imports caller-owned resources on the optimizer's graph, once per graph declaration.
 * An optional id namespaces the model's commands and scratch. Each score slice has its own suffix.
 * All candidates start dry and use the same forcingSeed across generations at scenario and path zero.
 * Keep forcing and observations fixed during a search so retained scores remain comparable.
 * Scores are mean squared volume error in m⁶. A rejected forward run or bad observation yields NaN.
 * Each observation workspace retains the last candidate's accepted forward state and exact ledger.
 */
export function createGPUTerrainRunoffCMAESModel(
  bindScenario: BindGPUTerrainRunoffCMAESScenario,
  forcingSeed = 0,
  id = RUNOFF_CMA_ES_ID
): GPUEnsembleCMAESModel {
  validateRequirement(
    RUNOFF_CMA_ES_ID,
    typeof id === 'string' && id.trim().length > 0,
    'id must be a nonempty graph declaration namespace'
  );
  validateRequirement(
    id,
    typeof bindScenario === 'function',
    'bindScenario must supply a graph workspace binder'
  );
  validateCapacity(id, 'forcingSeed', forcingSeed, 0, 0xffffffff);
  return function declareCMAESRunoffModel<Parameters>({
    graph,
    parameters,
    seed,
    scores,
    parameterCount,
    populationSize
  }: GPUEnsembleCMAESModelContext<Parameters>): readonly GPUCommandNode<Parameters>[] {
    validateCapacity(id, 'parameterCount', parameterCount, 1, 1);
    const workspace = bindScenario(graph);
    validateRequirement(
      id,
      workspace != null,
      'bindScenario must supply level, forcing and observedVolume'
    );
    const {level: levelProps, forcing, observedVolume} = workspace;
    const level = captureRunoffScenarioLevel(id, levelProps);
    validateRunoffForcing(id, forcing);
    validateRunoffScenarioView(id, 'observedVolume', observedVolume, level.observations.length);
    const inputs = {...level.inputs, forcing, observedVolume, population: parameters, seed};
    const outputs = {...level.outputs, scores};
    validateRunoffScenarioPorts(id, inputs, outputs);
    preflightRunoffScenario(graph, id, {...inputs, ...outputs}, {level});
    validateCommandNodeBudget(id, populationSize * level.estimatedCommandNodeCount + 2);
    // The length keeps custom namespaces unambiguous when they contain buffer ID separators.
    const batchPrefix = `${id.length}-${id}-${scores.buffer.id}-byte-${scores.byteOffset}`;
    const nodes: GPUCommandNode<Parameters>[] = [];
    for (let candidate = 0; candidate < populationSize; candidate++) {
      nodes.push(
        ...declareRunoffScenarioPath(graph, `${batchPrefix}-candidate-${candidate}`, level, {
          forcing,
          seedWords: seed,
          scenarioLane: 0,
          sampleIndex: 0,
          result: scores,
          outputRow: candidate,
          objective: {
            observedVolume,
            multipliers: parameters,
            multiplierRow: candidate,
            forcingSeed
          }
        })
      );
    }
    return nodes;
  };
}
