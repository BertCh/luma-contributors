// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {captureUrbanLandscapeDestinations} from './urban-landscape-destinations';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getRecipeView} from '../recipes/expansion-recipe-utils';
import {RecipeBuilder} from '../recipes/recipe-utils';
import {validateUrbanLandscapeRecipeViews} from './urban-landscape-recipe-validation';
import {
  GPUPopulationSupportAlignment,
  validatePopulationSupportAlignmentViews,
  type GPUPopulationSupportAlignmentRecipeProps
} from './gpu-population-support-alignment';
import {GPUSegregationCounterfactualTables} from './segregation-counterfactual-stages/gpu-segregation-counterfactual-tables';
import {
  SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT,
  validateSegregationCounterfactualMethod,
  validateSegregationCounterfactualScratch,
  type SegregationCounterfactualMethod
} from './segregation-counterfactual-stages/segregation-counterfactual-parameters';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  addSegregationDecompositionRecipe,
  type GPUSegregationDecompositionOutput
} from './segregation-decomposition';

export {SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT} from './segregation-counterfactual-stages/segregation-counterfactual-parameters';

// The recipe never forwards `distribution` and `inference`, so they are not accepted as outputs.
export type GPUSegregationCounterfactualOutput = Omit<
  GPUSegregationDecompositionOutput,
  'distribution' | 'inference'
> & {
  /**
   * `float32x2`, one row per unit: the final composition on the baseline spatial structure (the
   * baseline units keep their ranks and totals and take the final table's composition
   * distribution; PySAL `counterfac_df1`).
   */
  compositionOnly: GraphDataView<'float32x2'>;
  /**
   * `float32x2`, one row per unit: the baseline composition on the final spatial structure (the
   * final units keep their ranks and totals and take the baseline table's composition
   * distribution; PySAL `counterfac_df2`).
   */
  spatialOnly: GraphDataView<'float32x2'>;
};

export type GPUSegregationCounterfactualProps = {
  id?: string;
  baseline: GraphDataView<'float32x2'>;
  final: GraphDataView<'float32x2'>;
  supportId: string;
  /**
   * PySAL empirical-CDF conventions, including average ties and linear quantiles. Share mode
   * withholds a column when its mapped mass is zero. Composition recovers complements by
   * subtraction and can lose a count when the total and mapped focal count round to the same
   * value, as with an unchanged unit containing counts (2 ** 60, 1).
   */
  method: SegregationCounterfactualMethod;
  /**
   * Caller-owned result views. Any view that is absent is a graph-owned transient view, as before.
   * Formats and lengths are those of {@link GPUSegregationCounterfactualOutput}; the decomposition
   * views are passed to the decomposition this recipe adds.
   */
  output?: Partial<GPUSegregationCounterfactualOutput>;
};

/**
 * Generates both replacement orders before the existing Shapley decomposition. Each named
 * scenario's complete word aliases its dissimilarity validity word in the packed destination.
 */
export function addSegregationCounterfactualRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUSegregationCounterfactualProps
) {
  const captured = captureConstructionFields(props, [
    'id',
    'baseline',
    'final',
    'supportId',
    'method',
    'output'
  ]);
  const id = captured.id ?? 'segregation-counterfactual';
  const count = captured.baseline.length;
  validateCapacity(id, 'baseline rows', count, 1, SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT);
  validateViewLength(id, 'final', captured.final, count);
  validateSinglePackedView(captured.baseline, ['float32x2'], `${id} baseline`);
  validateSinglePackedView(captured.final, ['float32x2'], `${id} final`);
  validateRequirement(id, captured.supportId.length > 0, 'supportId must not be empty');
  validateSegregationCounterfactualMethod(id, captured.method);
  const output = captureUrbanLandscapeDestinations(id, {output: captured.output}, [
    'compositionOnly',
    'spatialOnly',
    'indices',
    'validity',
    'decomposition'
  ]);
  // Preflight all supplied layouts and bindings before reserving any transient resource IDs.
  const inputs = {baseline: captured.baseline, final: captured.final};
  validateUrbanLandscapeRecipeViews(
    graph,
    id,
    inputs,
    {
      compositionOnly: {view: output?.compositionOnly, format: 'float32x2', length: count},
      spatialOnly: {view: output?.spatialOnly, format: 'float32x2', length: count},
      indices: {view: output?.indices, format: 'float32', length: 4},
      validity: {view: output?.validity, format: 'uint32', length: 4},
      decomposition: {view: output?.decomposition, format: 'float32x4', length: 1}
    },
    [
      {reads: inputs, writes: {compositionOnly: output?.compositionOnly}},
      {reads: inputs, writes: {spatialOnly: output?.spatialOnly}},
      {reads: {}, writes: {indices: output?.indices, validity: output?.validity}},
      {reads: {indices: output?.indices}, writes: {decomposition: output?.decomposition}}
    ]
  );
  validateWritableImportHandles(id, output ?? {}, inputs);
  validateSegregationCounterfactualScratch(graph.device, id, count);
  // Resolve every override before either scenario appends commands to the caller's graph.
  const indices = getRecipeView(
    graph,
    `${id}-decomposition-indices`,
    'float32',
    4,
    output?.indices
  );
  const validity = getRecipeView(
    graph,
    `${id}-decomposition-validity`,
    'uint32',
    4,
    output?.validity
  );
  const decomposition = getRecipeView(
    graph,
    `${id}-decomposition-decomposition`,
    'float32x4',
    1,
    output?.decomposition
  );
  const compositionOnly = getRecipeView(
    graph,
    `${id}-composition-only`,
    'float32x2',
    count,
    output?.compositionOnly
  );
  const spatialOnly = getRecipeView(
    graph,
    `${id}-spatial-only`,
    'float32x2',
    count,
    output?.spatialOnly
  );
  const builder = new RecipeBuilder(graph);
  builder.add(
    new GPUSegregationCounterfactualTables({
      id,
      baseline: captured.baseline,
      final: captured.final,
      method: captured.method,
      output: {compositionOnly, spatialOnly}
    })
  );
  const populations = [captured.baseline, compositionOnly, spatialOnly, captured.final] as const;
  const decompositionOutput = {indices, validity, decomposition};
  builder.addAdapter(target => {
    addSegregationDecompositionRecipe(target, {
      id: `${id}-decomposition`,
      populations,
      supportId: captured.supportId,
      counterfactualMethod: captured.method,
      output: decompositionOutput
    });
  });
  const stages = (['baseline', 'composition-only', 'spatial-only', 'final'] as const).map(
    (stage, wordIndex) => ({
      stage,
      status: {
        complete: graph.createDataView(validity.buffer, {
          format: 'uint32',
          length: 1,
          byteOffset: validity.byteOffset + wordIndex * Uint32Array.BYTES_PER_ELEMENT
        })
      }
    })
  );
  // The adapter can be deferred by an enclosing prepared recipe. Publish the resolved views now.
  const result: ReturnType<typeof addSegregationDecompositionRecipe<Parameters>> = {
    outputs: decompositionOutput,
    randomization: undefined,
    provenance: {
      supportId: captured.supportId,
      counterfactualMethod: captured.method,
      populations,
      statistic: 'dissimilarity',
      decomposition: 'two-factor-shapley',
      randomization: undefined
    }
  };
  return {
    ...result,
    contributors: builder.contributors,
    outputs: {...result.outputs, compositionOnly, spatialOnly},
    intermediates: {},
    status: {stages},
    counterfactuals: {compositionOnly, spatialOnly},
    provenance: {
      ...result.provenance,
      quantile: 'linear' as const,
      ties: 'average-percentile' as const,
      maximumUnits: SEGREGATION_COUNTERFACTUAL_MAXIMUM_UNIT_COUNT
    }
  };
}

export type {
  GPUPopulationSupportAlignmentOutput,
  GPUPopulationSupportAlignmentProps,
  GPUPopulationSupportAlignmentRecipeProps
} from './gpu-population-support-alignment';

/**
 * Exact ID alignment. Prefer the CPU operation when support data is already on the host.
 * The alignment stage certifies a one-to-one support match with no excluded sources.
 * The missing-targets, ambiguous-targets and excluded-sources stages report invalidCount.
 * Each scalar aliases its word in the contributor's status without additional commands.
 */
export function addPopulationSupportAlignmentRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  inputProps: GPUPopulationSupportAlignmentRecipeProps
) {
  const captured = captureConstructionFields(inputProps, [
    'id',
    'populations',
    'sourceIds',
    'targetIds',
    'output'
  ]);
  const id = captured.id ?? 'population-support-alignment';
  const props = {
    ...captured,
    output:
      captured.output &&
      captureConstructionFields(captured.output, [
        'populations',
        'alignmentCode',
        'matchedMask',
        'status'
      ])
  };
  // Preflight every input and supplied output before reserving transient resource IDs.
  validatePopulationSupportAlignmentViews(id, props, graph);
  const populations = getRecipeView(
    graph,
    `${id}-populations`,
    'float32x2',
    props.targetIds.length,
    props.output?.populations
  );
  const alignmentCode = getRecipeView(
    graph,
    `${id}-alignment-code`,
    'uint32',
    props.targetIds.length,
    props.output?.alignmentCode
  );
  const matchedMask = getRecipeView(
    graph,
    `${id}-matched-mask`,
    'uint32',
    props.targetIds.length,
    props.output?.matchedMask
  );
  const status = getRecipeView(graph, `${id}-status`, 'uint32x4', 1, props.output?.status);
  const builder = new RecipeBuilder(graph);
  builder.add(
    new GPUPopulationSupportAlignment({
      ...props,
      id,
      output: {populations, alignmentCode, matchedMask, status}
    })
  );
  const getStatusWord = (wordIndex: number) =>
    graph.createDataView(status.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: status.byteOffset + wordIndex * Uint32Array.BYTES_PER_ELEMENT
    });
  const stages = [
    {stage: 'missing-targets', status: {invalidCount: getStatusWord(1)}},
    {stage: 'ambiguous-targets', status: {invalidCount: getStatusWord(2)}},
    {stage: 'excluded-sources', status: {invalidCount: getStatusWord(3)}},
    {stage: 'alignment', status: {complete: getStatusWord(0)}}
  ] as const;
  return {
    contributors: builder.contributors,
    outputs: {populations, alignmentCode, matchedMask},
    intermediates: {},
    status: {stages},
    provenance: {
      sourceIds: props.sourceIds,
      targetIds: props.targetIds,
      alignment: 'exact-identifier-join' as const
    }
  };
}
