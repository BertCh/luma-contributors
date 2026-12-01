// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  snapshotRegressionConstructionProps,
  type RegressionFieldTuple,
  type RegressionStatusConstraint,
  type RegressionStatusMode
} from './regression-construction-snapshot';
import type {RegressionWeightsSnapshot} from './regression-weights-snapshot';
import {getRegressionCertificateViews} from './regression-weights-completeness';
import {
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSpatialWeights, GPUChunkedSpatialWeights} from '../spatial-weights/index';

type RegressionCertificateInput = {
  id?: string;
  weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
  output: object;
};

type EffectiveStatusFields<Fields extends readonly string[] | undefined> =
  Fields extends readonly string[] ? Fields : readonly ['code', 'converged'];

type CertificateStatusArguments<
  Fields extends readonly string[] | undefined,
  Shape extends 'map' | 'scalar'
> = [statusFields?: Fields, ...mode: RegressionStatusMode<Shape>] &
  (undefined extends Fields
    ? unknown
    : [statusFields: Fields, ...mode: RegressionStatusMode<Shape>]);

/** Projected regression inputs after the completeness checks. @internal */
export type RegressionCertificateSnapshot<
  Props extends RegressionCertificateInput,
  Fields extends readonly (keyof Props & string)[],
  OutputFields extends readonly (keyof Props['output'] & string)[],
  StatusFields extends readonly string[] | undefined,
  StatusShape extends 'map' | 'scalar'
> = ReturnType<
  typeof snapshotRegressionConstructionProps<
    Props,
    Fields,
    OutputFields,
    EffectiveStatusFields<StatusFields>,
    StatusShape
  >
>;

/** Capture regression inputs and validate optional positive completeness certificates. @internal */
export function snapshotRegressionConstructionPropsWithCompleteness<
  Props extends RegressionCertificateInput,
  const Fields extends readonly (keyof Props & string)[],
  const OutputFields extends readonly (keyof Props['output'] & string)[],
  const StatusFields extends readonly string[] | undefined = undefined,
  const StatusShape extends 'map' | 'scalar' = 'map'
>(
  input: Props &
    RegressionStatusConstraint<
      Props,
      Fields,
      OutputFields,
      StatusShape,
      EffectiveStatusFields<StatusFields>
    >,
  fields: RegressionFieldTuple<Fields>,
  outputFields: OutputFields & (number extends OutputFields['length'] ? never : unknown),
  defaultId: string,
  ...status: CertificateStatusArguments<StatusFields, StatusShape>
): RegressionCertificateSnapshot<Props, Fields, OutputFields, StatusFields, StatusShape> {
  const [statusFields, ...statusMode] = status;
  const props = snapshotRegressionConstructionProps<
    Props,
    Fields,
    OutputFields,
    EffectiveStatusFields<StatusFields>,
    StatusShape
  >(
    input,
    fields,
    outputFields,
    defaultId,
    statusFields as EffectiveStatusFields<StatusFields> | undefined,
    ...(statusMode as RegressionStatusMode<StatusShape>)
  );
  // The tuple requires weights. Use only the projected weight ports and the optional captured ID.
  const certificateProps = props as Readonly<{
    weights: RegressionWeightsSnapshot<RegressionCertificateInput['weights']>;
    id?: string;
  }>;
  for (const view of getRegressionCertificateViews(certificateProps.weights)) {
    validateSinglePackedView(
      view,
      ['uint32'],
      `${certificateProps.id ?? defaultId} weights.status.complete`
    );
    validateRequirement(
      certificateProps.id ?? defaultId,
      view.length >= 1,
      'weights.status.complete must hold at least one uint32'
    );
  }
  return props;
}
