// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAnalysisOperator} from '../all-entry-points/analysis-operator-catalog';
import {freezeCatalog} from '../freeze-catalog';
import type {GPUAnalysisOperatorIdentity, GPUAnalysisPackage} from '../spatial-analysis-ontology';
import type {GPUAnalysisModelCapability, ModelCatalogDefinitions} from './model-catalog-record';
import {RASTER_EMBEDDING_MODELS} from './raster-embedding-models';
import {RASTER_IMAGE_MODELS} from './raster-image-models';
import {RASTER_SEGMENTATION_MODELS} from './raster-segmentation-models';
import {CORE_TENSOR_MODELS, RASTER_TENSOR_MODELS} from './tensor-models';

function registerModels(
  packageName: GPUAnalysisPackage,
  definitions: ModelCatalogDefinitions
): GPUAnalysisModelCapability[] {
  return Object.entries(definitions).map(([exportName, definition]) => ({
    operator: {package: packageName, exportName},
    ...definition
  }));
}

const MODEL_CAPABILITIES: readonly GPUAnalysisModelCapability[] = freezeCatalog([
  ...registerModels('@luma-contributors/analysis/analysis-core', CORE_TENSOR_MODELS),
  ...registerModels('@luma-contributors/analysis/raster-analysis', RASTER_IMAGE_MODELS),
  ...registerModels('@luma-contributors/analysis/raster-analysis', RASTER_SEGMENTATION_MODELS),
  ...registerModels('@luma-contributors/analysis/raster-analysis', RASTER_EMBEDDING_MODELS),
  ...registerModels('@luma-contributors/analysis/raster-analysis', RASTER_TENSOR_MODELS)
]);

const MODEL_CAPABILITIES_BY_OPERATOR = new Map(
  MODEL_CAPABILITIES.map(capability => [
    `${capability.operator.package}:${capability.operator.exportName}`,
    capability
  ])
);

/** Lists native tensor-model contracts for operators in the analysis catalog. */
export function getGPUAnalysisModelCapabilityCatalog(): readonly GPUAnalysisModelCapability[] {
  return MODEL_CAPABILITIES;
}

/** Resolves identity with the analysis operator catalog, including its ambiguity rules. */
export function getGPUAnalysisModelCapability(
  identity: string | GPUAnalysisOperatorIdentity
): GPUAnalysisModelCapability | undefined {
  const operator = getGPUAnalysisOperator(identity);
  if (operator) {
    return MODEL_CAPABILITIES_BY_OPERATOR.get(`${operator.package}:${operator.exportName}`);
  }
  return undefined;
}
