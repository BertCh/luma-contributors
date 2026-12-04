// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUClassificationAgreement,
  type GPUClassificationAgreementLabelColumn,
  type GPUClassificationAgreementOutput
} from '../../dataframe-analysis/classification-agreement/index';
import {
  GPUPointCloudRuleClassification,
  validateRuleClassificationAgreementAliases,
  type GPUPointCloudRuleClassificationOutput,
  type GPUPointCloudRuleClassificationProps
} from './gpu-pointcloud-rule-classification';
import {GPU_POINT_CLOUD_RULE_CLASS as CLASS} from './rule-classification-parameters';

const PREDICTED_LABELS = [CLASS.unknown, CLASS.ground, CLASS.vegetation, CLASS.building] as const;
const LAS_LOW_VEGETATION = 3;
const LAS_MEDIUM_VEGETATION = 4;

export type GPUPointCloudRuleClassificationRecipeProps = {
  id?: string;
  /** Evidence views from previously scheduled feature, height, ground and plane stages. */
  classification: Omit<GPUPointCloudRuleClassificationProps, 'id'>;
  /** Original or independently labeled references in the same source order. LAS 3–5 share bucket 5. */
  referenceLabels: GPUClassificationAgreementLabelColumn;
  /** Defaults to [1, 2, 5, 6]. Applies after grouping the LAS vegetation classes. */
  classOrder?: readonly number[];
  agreement: GPUClassificationAgreementOutput;
};

export type GPUPointCloudRuleClassificationRecipeResult = GPURecipeResult<
  {
    classification: GPUPointCloudRuleClassificationOutput;
    agreement: GPUClassificationAgreementOutput;
  },
  {
    /** Source-aligned reference used by agreement, with LAS low and medium vegetation mapped to 5. */
    referenceLabels: GPUClassificationAgreementLabelColumn;
  }
>;

/**
 * Adds point-cloud rule classification and evaluates its predictions against a separate column.
 * Unknown is a valid prediction. Agreement excludes rows with zero prediction validity or zero
 * reference mask. Its status describes that evaluated subset. The classification stage status
 * reports invalid rows and evidence loss separately.
 */
export function addPointCloudRuleClassificationRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPointCloudRuleClassificationRecipeProps
): GPUPointCloudRuleClassificationRecipeResult {
  return addPreparedRecipe(graph, props, declareRuleClassificationRecipe);
}

function declareRuleClassificationRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPointCloudRuleClassificationRecipeProps
): GPUPointCloudRuleClassificationRecipeResult {
  const {
    id = 'pointcloud-rule-classification',
    classification,
    referenceLabels,
    classOrder = PREDICTED_LABELS,
    agreement
  } = props;
  validateRequirement(
    id,
    classification != null,
    'classification must supply the rule classifier ports'
  );
  validateRequirement(
    id,
    referenceLabels != null,
    'referenceLabels must supply a source-aligned label column'
  );
  validateRequirement(
    id,
    Array.isArray(classOrder) && PREDICTED_LABELS.every(label => classOrder.includes(label)),
    'classOrder must include unknown (1), ground (2), vegetation (5) and building (6)'
  );

  const classifier = new GPUPointCloudRuleClassification({
    ...captureConstructionFields(classification, [
      'returnNumber',
      'mask',
      'features',
      'height',
      'ground',
      'plane',
      'parameters',
      'output'
    ]),
    id: `${id}-classify`
  });
  const predicted = classifier.output;
  const reference = captureConstructionFields(referenceLabels, ['values', 'mask']);
  const identity = {id, contributor: 'addPointCloudRuleClassificationRecipe'};
  validateSinglePackedView(
    reference.values,
    ['uint32', 'sint32', 'float32'],
    identity,
    'referenceLabels.values'
  );
  validateViewLength(
    id,
    'referenceLabels.values',
    reference.values,
    predicted.classifications.length
  );
  if (reference.values.length > 0) {
    validateGraphChunkBindingRanges(graph, id, {'referenceLabels.values': reference.values});
  }
  const normalizedReference = {
    ...reference,
    values:
      reference.values.length > 0
        ? createVegetationReferenceView(graph, id, reference.values)
        : reference.values
  };
  const agreementContributor = new GPUClassificationAgreement({
    id: `${id}-agreement`,
    classOrder,
    columns: {
      referenceLabels: normalizedReference,
      predictedLabels: {values: predicted.classifications, mask: predicted.validity}
    },
    output: agreement
  });
  const {status: agreementStatus, ...agreementRows} = agreementContributor.output;
  validateRuleClassificationAgreementAliases(
    classifier,
    {'referenceLabels.values': reference.values, 'referenceLabels.mask': reference.mask},
    {
      ...agreementRows,
      'agreement.status.validCount': agreementStatus.validCount,
      'agreement.status.invalidCount': agreementStatus.invalidCount,
      'agreement.status.complete': agreementStatus.complete,
      'agreement.status.code': agreementStatus.code
    }
  );
  const recipe = new RecipeBuilder(graph);
  recipe.add(classifier);
  if (reference.values.length > 0) {
    const source = reference.values;
    const destination = normalizedReference.values;
    const vegetationWord = (label: number) =>
      source.format === 'float32' ? `bitcast<u32>(${label}.0f)` : `${label}u`;
    recipe.addGlue(
      'vegetation-reference',
      createWGSLKernelNode(graph, {
        id: `${id}-vegetation-reference`,
        operation: 'addPointCloudRuleClassificationRecipe',
        invocationCount: source.length,
        bindings: [
          {...getWGSLKernelBinding('sourceLabels', source), type: 'u32'},
          {...getWGSLKernelBinding('agreementLabels', destination, 'read_write'), type: 'u32'}
        ],
        body: /* wgsl */ `
        let referenceWord = sourceLabels[sourceLabelsOffset + index];
        let collapse = referenceWord == ${vegetationWord(LAS_LOW_VEGETATION)} ||
          referenceWord == ${vegetationWord(LAS_MEDIUM_VEGETATION)};
        agreementLabels[agreementLabelsOffset + index] =
          select(referenceWord, ${vegetationWord(CLASS.vegetation)}, collapse);
      `
      })
    );
  }
  recipe.add(agreementContributor);
  const {code: planeCode, ...planeStatus} = classifier.planeStatus;
  return {
    contributors: recipe.contributors,
    outputs: {classification: predicted, agreement: agreementContributor.output},
    intermediates: {referenceLabels: normalizedReference},
    status: {
      stages: [
        {stage: 'plane', status: planeStatus, code: planeCode},
        {stage: 'classification', status: predicted.status},
        {
          stage: 'agreement',
          status: {complete: agreementStatus.complete, invalidCount: agreementStatus.invalidCount},
          code: agreementStatus.code
        }
      ]
    }
  };
}

function createVegetationReferenceView<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GPUClassificationAgreementLabelColumn['values']
): GPUClassificationAgreementLabelColumn['values'] {
  const scratch = createContributorTransientView(
    graph,
    `${id}-internal-vegetation-reference`,
    'uint32',
    source.length
  );
  // Preserve the original format and all other label bits, including NaN and missing sentinels.
  return graph.createDataView(scratch.buffer, {format: source.format, length: source.length});
}
