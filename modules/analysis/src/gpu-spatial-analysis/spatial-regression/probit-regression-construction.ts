// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotWeightsPort} from '../spatial-weights/weights-construction-snapshot';
import type {GPUProbitRegressionProps} from './gpu-probit-regression';
import type {ProbitRegressionOperationProps} from './gpu-probit-regression-operation';

type ProbitConstructionProps =
  | ProbitRegressionOperationProps
  | (GPUProbitRegressionProps & {rowCount?: never});

// The CPU operation delegates name and layout validation to the GPU operation.
const capturedOperationProps = new WeakSet<ProbitRegressionOperationProps>();

/** @internal Capture one weights port and one status map per shared identity. */
export function snapshotProbitWeightsPair<Weights extends object, Port extends object>(
  diagnostics: Weights | undefined,
  lag: Weights | undefined,
  selectPort: (weights: Weights) => Port
) {
  const statusSnapshots: NonNullable<Parameters<typeof snapshotWeightsPort>[1]> = new WeakMap();
  const diagnosticWeights =
    diagnostics && snapshotWeightsPort(selectPort(diagnostics), statusSnapshots);
  const lagWeights =
    lag === diagnostics
      ? diagnosticWeights
      : lag && snapshotWeightsPort(selectPort(lag), statusSnapshots);
  return {diagnosticWeights, lagWeights};
}

/** @internal Capture Probit settings and port maps for both named operations and direct views. */
export function snapshotProbitRegressionProps(
  props: ProbitRegressionOperationProps,
  kind: 'named'
): ProbitRegressionOperationProps;
export function snapshotProbitRegressionProps(
  props: GPUProbitRegressionProps
): GPUProbitRegressionProps;
export function snapshotProbitRegressionProps(
  props: ProbitConstructionProps,
  kind?: 'named'
): ProbitConstructionProps {
  const namedProps = kind === 'named' ? (props as ProbitRegressionOperationProps) : undefined;
  if (namedProps && capturedOperationProps.has(namedProps)) return namedProps;
  const captured = captureConstructionFields(props, [
    'id',
    'predictorCount',
    'predictors',
    'response',
    'mask',
    'maximumIterations',
    'tolerance',
    'parameters',
    'spatialDiagnostics',
    'spatialLag',
    'output'
  ]);
  const diagnostics =
    captured.spatialDiagnostics &&
    captureConstructionFields(captured.spatialDiagnostics, ['weights', 'output']);
  const lag =
    captured.spatialLag && captureConstructionFields(captured.spatialLag, ['weights', 'output']);

  const {diagnosticWeights, lagWeights} = snapshotProbitWeightsPair(
    diagnostics?.weights,
    lag?.weights,
    weights => weights
  );
  const snapshot = Object.freeze({
    ...captured,
    ...(namedProps ? captureConstructionFields(namedProps, ['rowCount']) : {}),
    output: captureConstructionFields(captured.output, [
      'coefficients',
      'standardErrors',
      'fitted',
      'marginalEffects',
      'summary',
      'status'
    ]),
    spatialDiagnostics:
      diagnostics &&
      Object.freeze({
        weights: diagnosticWeights!,
        output: captureConstructionFields(diagnostics.output, ['tests', 'status'])
      }),
    spatialLag:
      lag &&
      Object.freeze({
        weights: lagWeights!,
        output: captureConstructionFields(lag.output, ['coefficients', 'standardErrors', 'status'])
      })
  });
  // The same input determines every port type. A named snapshot contains only graph names,
  // while a direct snapshot contains only views.
  if (namedProps) capturedOperationProps.add(snapshot as ProbitRegressionOperationProps);
  return snapshot as ProbitConstructionProps;
}
