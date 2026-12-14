// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  gpuCommandGraphContribution,
  type GPUCommandGraph,
  type GPUCommandGraphContribution,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {isRootObjectPrototype} from '../kernels/construction-snapshot';
import type {GPURecipeStatusPort} from '../contracts/index';
import {captureGraphCommandNodes, validateRequirement} from '../kernels/gpu-contributor-utils';
import {
  isRecipeDeclaration,
  registerRecipeContributor,
  scheduleRecipeStage
} from './prepared-recipe';

export type AnalysisCommandDefinition<Props, Result extends object> = {
  [gpuCommandGraphContribution]<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: Props & {id: string}
  ): GPUCommandGraphContribution<Result>;
};

export function defineAnalysisCommand<Props extends object, Result extends object>(
  declare: <Parameters>(graph: GPUCommandGraph<Parameters>, props: Props) => Result,
  release?: (result: Result) => void
): AnalysisCommandDefinition<Props, Result> {
  return {
    [gpuCommandGraphContribution](graph, props) {
      const result = declare(graph, props);
      return release ? {result, destroy: () => release(result)} : {result};
    }
  };
}

/** Destination names, including inherited and nonenumerable ports. @internal */
export function getRecipeDestinationKeys(...selections: (object | undefined)[]): string[] {
  const names = new Set<string>();
  for (const selection of selections) {
    for (
      let descriptor = selection;
      descriptor && !isRootObjectPrototype(descriptor);
      descriptor = Object.getPrototypeOf(descriptor)
    ) {
      for (const name of Object.getOwnPropertyNames(descriptor))
        if (name !== 'constructor') names.add(name);
    }
  }
  return [...names];
}

/** Fields every recipe result carries. */
export type GPURecipeResult<
  Outputs extends Record<string, unknown> = Record<string, unknown>,
  Intermediates extends Record<string, unknown> = Record<string, unknown>
> = {
  /** Contributors the recipe added to the graph, in declaration (execution) order. */
  contributors: readonly GPUCommandNodeProducer<never>[];
  /** Stable named terminal outputs. */
  outputs: Outputs;
  /** Useful named ports between stages; graph-owned views are not readback-capable. */
  intermediates: Intermediates;
  /** GPU-resident completeness and convergence views, grouped by the responsible stage. */
  status: GPURecipeStatusPort;
};

/**
 * Collects contributors and schedules them in chain order. The deferred mode constructs and
 * expands every stage before `addDeferredStages` schedules the recipe's command nodes.
 * @internal
 */
export class RecipeBuilder<Parameters> {
  readonly contributors: GPUCommandNodeProducer<Parameters>[] = [];
  /** Names of the glue stages added with {@link RecipeBuilder.addGlue}, in declaration order. */
  readonly glueStages: {stage: string; nodes: readonly GPUCommandNode<Parameters>[]}[] = [];

  constructor(
    readonly graph: GPUCommandGraph<Parameters>,
    /** Hold stages until `addDeferredStages`, so every constructor can validate first. */
    private readonly deferGraphAddition = isRecipeDeclaration(graph)
  ) {}

  /** Records and returns `contributor`; schedules it now unless graph addition is deferred. */
  add<Contributor extends GPUCommandNodeProducer<Parameters>>(
    contributor: Contributor
  ): Contributor {
    registerRecipeContributor(this.graph, contributor);
    if (isRecipeDeclaration(this.graph))
      scheduleRecipeStage(this.graph, () => this.graph.add(contributor));
    else if (!this.deferGraphAddition) this.graph.add(contributor);
    this.contributors.push(contributor);
    return contributor;
  }

  /**
   * Adds raw glue nodes (adapter kernels that are not a contributor) under a stage name. The
   * nodes join the graph in call order (on flush in deferred mode), and appear in {@link RecipeBuilder.contributors} as
   * one producer, so a recipe result lists every stage it added, and in
   * {@link RecipeBuilder.glueStages} under `stage`.
   */
  addGlue(
    stage: string,
    nodes: GPUCommandNode<Parameters> | readonly GPUCommandNode<Parameters>[]
  ): void {
    const stageNodes = 'type' in nodes ? [nodes] : nodes;
    if (isRecipeDeclaration(this.graph))
      scheduleRecipeStage(this.graph, () => this.graph.add(stageNodes));
    else if (!this.deferGraphAddition) this.graph.add(stageNodes);
    this.glueStages.push({stage, nodes: stageNodes});
    this.contributors.push({getCommandNodes: () => stageNodes});
  }

  /** Records a published addToGraph stage or raw adapter as one ordered contributor. */
  addAdapter(addNodes: (graph: GPUCommandGraph<Parameters>) => void): void {
    this.add({getCommandNodes: graph => captureGraphCommandNodes(graph, () => addNodes(graph))});
  }

  /** Expands all deferred stages before scheduling any, preserving declaration order. */
  addDeferredStages(): void {
    // The enclosing recipe owns the ordered ledger, including interleaved raw stages.
    if (isRecipeDeclaration(this.graph)) return;
    validateRequirement(
      'RecipeBuilder',
      this.deferGraphAddition,
      'deferred graph addition must be enabled'
    );
    const nodes = this.contributors.flatMap(contributor => [
      ...contributor.getCommandNodes(this.graph)
    ]);
    this.graph.add(nodes);
  }
}
