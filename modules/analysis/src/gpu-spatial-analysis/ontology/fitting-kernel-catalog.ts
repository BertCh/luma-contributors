// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisOperator, GPUSpatialAnalysisCapability} from './spatial-analysis-ontology';

import {ENTRY_POINT_OPERATOR_DETAILS} from './all-entry-points/entry-point-operator-details';
import {resolveOperatorDescriptor} from './all-entry-points/resolve-operator-descriptor';
import {GPU_ANALYSIS_OPERATOR_KIND_RECORDS} from './analysis-experience/analysis-operator-kind-records';
import {
  freezeCatalog,
  withCatalogStability,
  type CatalogCapabilityDefinition
} from './freeze-catalog';

const SOURCE = 'modules/analysis/src/analysis-core/kernels/';
const TEST = 'modules/analysis/test/analysis-core/fitting/fitting-kernels.spec.ts';
const DENSE_NETWORK_DETAIL = ENTRY_POINT_OPERATOR_DETAILS['GPUDenseNetwork'];
const POSE_LEAST_SQUARES_DETAIL = ENTRY_POINT_OPERATOR_DETAILS['GPUPoseLeastSquares'];

/** Shared fitting support, below every domain entry point. */
const FITTING_KERNEL_CAPABILITY_DEFINITION: CatalogCapabilityDefinition = {
  id: 'model-fitting-kernels',
  title: 'Model fitting kernels',
  status: 'available',
  domain: 'spatial-models',
  stage: 'infer',
  summary:
    'Dense networks, fixed-order gradients, budgeted Adam steps, seeded row orders and coordinate encodings.',
  inputs: ['attributes', 'points', 'parameters'],
  outputs: ['attributes'],
  coordinateModels: ['none', 'planar', 'spherical', 'local-cartesian'],
  outputBound: 'fixed-sized',
  operators: [
    'GPUFittingGradientSums',
    'GPUAdamStep',
    'GPUFittingMinibatchOrder',
    'GPUFittingCoordinateEncoder',
    'GPUPoseLeastSquares',
    'GPUDenseNetwork'
  ]
};

export const FITTING_KERNEL_CAPABILITY: GPUSpatialAnalysisCapability = freezeCatalog(
  withCatalogStability(FITTING_KERNEL_CAPABILITY_DEFINITION)
);

/** Algorithm references and precision conventions are recorded in the linked page. */
export const FITTING_KERNEL_OPERATORS: readonly GPUAnalysisOperator[] = (
  [
    {
      exportName: 'GPUFittingGradientSums',
      summary: 'Fixed-order row tiles followed by a binary tree of gradient partials.',
      coordinateModels: ['none'],
      limits: [
        {
          name: 'parameterCount',
          maximum: 100_000,
          reason: 'Tier-zero fitted model parameter budget.',
          source: `${SOURCE}gpu-fitting-gradient-sums.ts`
        }
      ]
    },
    {
      exportName: 'GPUAdamStep',
      summary:
        'Bias-corrected Adam with caller-owned moments, loss history, iteration budget and loss plateau status.',
      coordinateModels: ['none'],
      limits: [
        {
          name: 'maximumIterations',
          maximum: 10_000,
          reason: 'Bounds the loss history and float32 iteration powers.',
          source: `${SOURCE}gpu-adam-step.ts`
        }
      ],
      status: ['converged', 'iterationLimitReached', 'invalidCount']
    },
    {
      exportName: 'GPUFittingMinibatchOrder',
      summary:
        'Repeatable Philox random-key row permutation using the published stable radix sort.',
      coordinateModels: ['none'],
      limits: [
        {
          name: 'rowCount',
          maximum: 2 ** 24,
          reason: 'Counts remain exact float32 integers for downstream gradient normalization.',
          source: `${SOURCE}gpu-fitting-minibatch-order.ts`
        }
      ]
    },
    {
      exportName: 'GPUFittingCoordinateEncoder',
      summary:
        'Caller-supplied Fourier frequencies or normalized real spherical harmonics through degree 39.',
      coordinateModels: ['planar', 'spherical'],
      limits: [
        {
          name: 'maximumDegree',
          maximum: 39,
          reason: 'Bounds per-coordinate recurrence work and supports the 1600-value L=40 basis.',
          source: `${SOURCE}gpu-fitting-coordinate-encoder.ts`
        }
      ]
    },
    {
      exportName: 'GPUPoseLeastSquares',
      package: POSE_LEAST_SQUARES_DETAIL.package,
      summary: POSE_LEAST_SQUARES_DETAIL.summary,
      ...GPU_ANALYSIS_OPERATOR_KIND_RECORDS['GPUPoseLeastSquares'],
      coordinateModels: ['local-cartesian'],
      topology: POSE_LEAST_SQUARES_DETAIL.topology ?? 'unspecified',
      semantics: POSE_LEAST_SQUARES_DETAIL.semantics ?? 'unspecified',
      status: POSE_LEAST_SQUARES_DETAIL.status,
      evidence: {
        status: 'partial',
        tests: POSE_LEAST_SQUARES_DETAIL.tests,
        additionalTests: POSE_LEAST_SQUARES_DETAIL.additionalTests,
        documentation: POSE_LEAST_SQUARES_DETAIL.documentation,
        contract: POSE_LEAST_SQUARES_DETAIL.contract ?? 'unaudited'
      }
    },
    {
      exportName: 'GPUDenseNetwork',
      package: DENSE_NETWORK_DETAIL.package,
      summary: DENSE_NETWORK_DETAIL.summary,
      ...GPU_ANALYSIS_OPERATOR_KIND_RECORDS['GPUDenseNetwork'],
      coordinateModels: ['none'],
      status: DENSE_NETWORK_DETAIL.status,
      evidence: {
        status: 'partial',
        tests: DENSE_NETWORK_DETAIL.tests,
        additionalTests: DENSE_NETWORK_DETAIL.additionalTests,
        documentation: DENSE_NETWORK_DETAIL.documentation,
        contract: DENSE_NETWORK_DETAIL.contract ?? 'unaudited'
      }
    }
  ] satisfies readonly Partial<GPUAnalysisOperator>[]
).map(
  (detail): GPUAnalysisOperator =>
    resolveOperatorDescriptor({
      primaryCapability: FITTING_KERNEL_CAPABILITY.id,
      tags: [],
      package: '@luma-contributors/analysis/analysis-core',
      inputs: ['attributes', 'parameters'],
      outputs: ['attributes'],
      dimensionality: 'mixed',
      topology: 'unspecified',
      cardinality: 'fixed-sized',
      semantics: 'unspecified',
      deterministic: true,
      readback: 'none',
      role: 'helper',
      tier: 'scale',
      evidence: {
        status: 'partial',
        tests: TEST,
        documentation: 'docs/api/analysis-core/fitting-kernels.md',
        contract: 'GPUCommandNodeProducer; caller-supplied fitting state; no bundled weights'
      },
      ...detail
    })
);
