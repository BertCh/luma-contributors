// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer, GPUCommandGraphEncodeOptions} from '@luma.gl/graph/api';
import type {
  GPUAnalysisOperatorIdentity,
  GPUAnalysisPackage
} from '@luma-contributors/analysis/catalog';
import type {PipelinePlan} from '../planner/plan';
import {
  defineCommandPipeline,
  type CommandPipeline,
  type CommandPipelineOptions,
  type CommandPipelineContext
} from '../core/command-graph';

// Literal imports keep the package boundary visible to bundlers. Adding a new catalog package
// requires a loader here. Catalog searches never import an implementation or request a device.
const LOADERS = {
  '@luma-contributors/analysis/analysis-core': () =>
    import('@luma-contributors/analysis/analysis-core'),
  '@luma-contributors/analysis/computation-record': () =>
    import('@luma-contributors/analysis/computation-record'),
  '@luma-contributors/analysis/dataframe-analysis': () =>
    import('@luma-contributors/analysis/dataframe-analysis'),
  '@luma-contributors/analysis/geospatial-analysis': () =>
    import('@luma-contributors/analysis/geospatial-analysis'),
  '@luma-contributors/analysis/gpu-network': () =>
    import('@luma-contributors/analysis/gpu-network'),
  '@luma-contributors/analysis/gpu-spatial-analysis': () =>
    import('@luma-contributors/analysis/gpu-spatial-analysis'),
  '@luma-contributors/analysis/gpu-terrain': () =>
    import('@luma-contributors/analysis/gpu-terrain'),
  '@luma-contributors/analysis/pointcloud-analysis': () =>
    import('@luma-contributors/analysis/pointcloud-analysis'),
  '@luma-contributors/analysis/raster-analysis': () =>
    import('@luma-contributors/analysis/raster-analysis'),
  '@luma-contributors/analysis/splat-analysis': () =>
    import('@luma-contributors/analysis/splat-analysis'),
  '@luma-contributors/analysis/testing/inverse-problem': () =>
    import('@luma-contributors/analysis/testing/inverse-problem')
} satisfies Record<GPUAnalysisPackage, () => Promise<object>>;

/** Resolve a runtime search result by its exact catalogued package and export name. */
export async function loadAnalysisOperator(identity: GPUAnalysisOperatorIdentity) {
  const {getGPUAnalysisOperator} = await import('@luma-contributors/analysis/catalog');
  const descriptor = getGPUAnalysisOperator(identity);
  if (
    !descriptor ||
    descriptor.package !== identity.package ||
    descriptor.exportName !== identity.exportName
  ) {
    throw new Error(`Unknown analysis operator ${identity.package}:${identity.exportName}`);
  }
  const entry: Readonly<Record<string, unknown>> = await LOADERS[descriptor.package]();
  const implementation = entry[descriptor.exportName];
  if (!Object.hasOwn(entry, descriptor.exportName) || typeof implementation !== 'function') {
    throw new Error(`Missing implementation for ${descriptor.package}:${descriptor.exportName}`);
  }
  const kind =
    typeof implementation.prototype?.getCommandNodes === 'function'
      ? 'Command contributor'
      : 'Analysis API';
  return {name: descriptor.exportName, descriptor, implementation, kind};
}

/** Validate the entire plan before loading code. Preserve stage order and share repeated exports. */
export async function loadPipelineOperators(plan: PipelinePlan) {
  const {parsePipelinePlan} = await import('../planner/plan');
  const {stages} = parsePipelinePlan(plan);
  const pending = new Map<string, ReturnType<typeof loadAnalysisOperator>>();
  return Promise.all(
    stages.map(({operator}) => {
      const name = operator.package + ':' + operator.exportName;
      let loaded = pending.get(name);
      if (!loaded) {
        loaded = loadAnalysisOperator(operator);
        pending.set(name, loaded);
      }
      return loaded;
    })
  );
}

type OperatorLoaders = Record<PropertyKey, () => Promise<unknown>>;
type Resolved<Operators extends OperatorLoaders> = {
  readonly [Name in keyof Operators]: Awaited<ReturnType<Operators[Name]>>;
};

export type OperatorPipelineOptions<
  Operators extends OperatorLoaders,
  Setup,
  Input,
  Outputs extends object,
  Parameters = void
> = Omit<CommandPipelineOptions<Setup, Input, Outputs, Parameters>, 'build'> & {
  operators: Operators;
  build(
    context: CommandPipelineContext<Parameters> & {operators: Resolved<Operators>},
    setup: Setup
  ): ReturnType<CommandPipelineOptions<Setup, Input, Outputs, Parameters>['build']>;
};

/**
 * Run the record's own loader functions in parallel once per session before building the graph.
 * For example, operators: {terrain: () => import('@luma-contributors/analysis/gpu-terrain')}.
 * Port wiring stays explicit because the catalog's data kinds don't specify physical layouts.
 */
export function defineOperatorPipeline<
  Operators extends OperatorLoaders,
  Setup,
  Input,
  Outputs extends object,
  Parameters = void
>({
  operators,
  build,
  ...options
}: OperatorPipelineOptions<Operators, Setup, Input, Outputs, Parameters>): CommandPipeline<
  Setup,
  Input,
  Outputs
> {
  return defineCommandPipeline<Setup, Input, Outputs, Parameters>({
    ...options,
    async build(context, setup) {
      const bindings = await Promise.all(
        Reflect.ownKeys(operators).map(async name => {
          const load = operators[name];
          // Module namespaces and interop wrappers can have non-enumerable metadata.
          if (
            typeof load !== 'function' &&
            !Object.prototype.propertyIsEnumerable.call(operators, name)
          ) {
            return undefined;
          }
          return [name, await load()] as const;
        })
      );
      return build(
        {
          ...context,
          operators: Object.fromEntries(
            bindings.filter(binding => binding !== undefined)
          ) as Resolved<Operators>
        },
        setup
      );
    }
  });
}

export type ContributorPipelineOptions<Props, Setup, Input, Outputs extends object> = {
  setupKey?(setup: Setup): readonly unknown[];
  inputKey?(input: Input): readonly unknown[];
  prepare(
    context: CommandPipelineContext,
    setup: Setup
  ): {
    props: Props;
    outputs: Outputs;
    bind(input: Input): GPUCommandGraphEncodeOptions<void>;
  };
};

/** Pass an imported command contributor class with a single props argument. */
export function defineContributorPipeline<Props, Setup, Input, Outputs extends object>(
  Contributor: new (props: Props) => GPUCommandGraphNodeProducer,
  {prepare, ...keys}: ContributorPipelineOptions<NoInfer<Props>, Setup, Input, Outputs>
): CommandPipeline<Setup, Input, Outputs> {
  return defineCommandPipeline<Setup, Input, Outputs>({
    ...keys,
    id: Contributor.name || 'contributor',
    build(context, setup) {
      const plan = prepare(context, setup);
      context.graph.add(new Contributor(plan.props));
      return plan;
    }
  });
}
