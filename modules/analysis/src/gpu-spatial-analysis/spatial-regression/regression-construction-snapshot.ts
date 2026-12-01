// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRegressionWeights} from './regression-weights-snapshot';
import type {GPUSpatialWeights, GPUChunkedSpatialWeights} from '../spatial-weights/index';
import {getRegressionCompletenessViews} from './regression-weights-completeness';
import {
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

const OPERATION_FIELDS = [
  'id',
  'rowCount',
  'weights',
  'predictors',
  'response',
  'predictorCount',
  'estimator',
  'traceMode',
  'traceProbeCount',
  'traceParameters',
  'tileRowCount',
  'maximumPower',
  'mode',
  'probeCount',
  'parameters',
  'includeGramTraces',
  'probeBatchSize',
  'tailExtrapolation',
  'logDeterminant',
  'eigenvalues',
  'instrumentOrder',
  'robust',
  'output'
] as const;

const OPERATION_OUTPUT_FIELDS = [
  'table',
  'summary',
  'residuals',
  'status',
  'powerTraces',
  'powerSums',
  'powerTraceStandardErrors',
  'gramTraces',
  'infinityNorm'
] as const;

const ROBUST_FIELDS = ['method', 'clusters', 'clusterCount', 'kernel', 'output'] as const;
const ROBUST_OUTPUT_FIELDS = ['covariance', 'status'] as const;
const ROBUST_STATUS_FIELDS = ['code'] as const;
const DEFAULT_STATUS_FIELDS = ['code', 'converged'] as const;

type RobustInput<Weights extends object> = {
  method?: unknown;
  clusters?: unknown;
  clusterCount?: number;
  kernel?: Weights;
  output: object;
};

type RegressionInput<Weights extends object> = {
  id?: string;
  weights: Weights;
  output: object;
  robust?: RobustInput<Weights>;
};

type OperationInput = RegressionInput<object> &
  Partial<Record<(typeof OPERATION_FIELDS)[number], unknown>>;

type TupleContains<
  Keys extends readonly PropertyKey[],
  Key extends PropertyKey
> = Keys extends readonly [infer Head, ...infer Tail extends readonly PropertyKey[]]
  ? [Head] extends [Key]
    ? true
    : TupleContains<Tail, Key>
  : false;

export type RegressionFieldTuple<Keys extends readonly PropertyKey[]> = Keys &
  (false extends TupleContains<Keys, 'weights'> | TupleContains<Keys, 'output'> ? never : unknown) &
  (number extends Keys['length'] ? never : unknown);

type GuaranteedStatusKeys<Fields extends readonly string[], Key> = Key extends string
  ? false extends TupleContains<Fields, Key>
    ? never
    : Key
  : never;

type EmptyStatus = undefined | null | false | '' | 0 | 0n;

type StatusSnapshot<Status, Fields extends readonly string[]> = Fields extends unknown
  ? Status extends EmptyStatus
    ? Status
    : Readonly<
        Pick<Status, GuaranteedStatusKeys<Fields, Extract<keyof Status, Fields[number]>>> &
          Partial<
            Pick<
              Status,
              Exclude<
                Extract<keyof Status, Fields[number]>,
                GuaranteedStatusKeys<Fields, keyof Status>
              >
            >
          >
      >
  : never;

type AllowsMapStatusValue<Status, Fields extends readonly string[]> = Status extends unknown
  ? Status extends object | EmptyStatus
    ? true
    : [Fields[number]] extends [keyof Status]
      ? true
      : false
  : never;

type AllowsMapStatus<Output, Fields extends readonly string[]> = Output extends unknown
  ? 'status' extends keyof Output
    ? AllowsMapStatusValue<Output['status'], Fields>
    : true
  : never;

type MapStatusConstraint<Output, Fields extends readonly string[]> =
  false extends AllowsMapStatus<Output, Fields> ? never : unknown;

type RobustStatusConstraint<Input> = 'robust' extends keyof Input
  ? NonNullable<Input['robust']> extends {output: infer Output}
    ? MapStatusConstraint<Output, typeof ROBUST_STATUS_FIELDS>
    : unknown
  : unknown;

export type RegressionStatusConstraint<
  Props extends RegressionInput<object>,
  Fields extends readonly PropertyKey[],
  OutputFields extends readonly PropertyKey[],
  Shape extends 'map' | 'scalar',
  StatusFields extends readonly string[] = typeof DEFAULT_STATUS_FIELDS
> = ('map' extends Shape
  ? 'status' extends OutputFields[number]
    ? MapStatusConstraint<Props['output'], StatusFields>
    : unknown
  : unknown) &
  ('robust' extends Fields[number] ? RobustStatusConstraint<Props> : unknown);

type CapturedRegressionWeights<Weights> = Weights extends object
  ? ReturnType<typeof snapshotRegressionWeights<Weights>>
  : Weights;

type OutputSnapshot<
  Output,
  Fields extends string,
  StatusFields extends readonly string[],
  StatusShape extends 'map' | 'scalar'
> = Readonly<{
  [Field in keyof Output as Field extends Fields ? Field : never]: Field extends 'status'
    ? StatusShape extends 'scalar'
      ? Output[Field]
      : StatusSnapshot<Output[Field], StatusFields>
    : Output[Field];
}>;

type RobustSnapshot<Robust> = Readonly<{
  [Field in keyof Robust as Field extends (typeof ROBUST_FIELDS)[number]
    ? Field
    : never]: Field extends 'kernel'
    ? CapturedRegressionWeights<Robust[Field]>
    : Field extends 'output'
      ? OutputSnapshot<
          Robust[Field],
          (typeof ROBUST_OUTPUT_FIELDS)[number],
          typeof ROBUST_STATUS_FIELDS,
          'map'
        >
      : Robust[Field];
}>;

type RegressionSnapshot<
  Props,
  Fields extends string,
  OutputFields extends string,
  StatusFields extends readonly string[],
  StatusShape extends 'map' | 'scalar'
> = Readonly<{
  [Field in keyof Props as Field extends Fields ? Field : never]: Field extends 'output'
    ? OutputSnapshot<Props[Field], OutputFields, StatusFields, StatusShape>
    : Field extends 'robust'
      ? RobustSnapshot<Props[Field]>
      : Field extends 'weights'
        ? CapturedRegressionWeights<Props[Field]>
        : Props[Field];
}>;

/** The named robust and default cases have fixed key orders. */
function snapshotStatus(status: object, fields?: readonly string[]) {
  const defaultStatus: Readonly<Partial<Record<(typeof DEFAULT_STATUS_FIELDS)[number], unknown>>> =
    status;
  if (fields === undefined) return captureConstructionFields(defaultStatus, DEFAULT_STATUS_FIELDS);
  if (fields === ROBUST_STATUS_FIELDS)
    return captureConstructionFields(defaultStatus, ROBUST_STATUS_FIELDS);
  const customStatus: Partial<Record<string, unknown>> = status;
  return captureConstructionFieldSubset(customStatus, fields);
}

/** Keep the legacy read behavior for untyped primitive values in map mode. */
function snapshotPrimitiveStatus(status: unknown, fields: readonly string[], id: string) {
  const boxed = Object(status);
  const entries: [string, unknown][] = [];
  for (const field of fields) {
    // Property access supplies the primitive as the receiver, including to inherited getters.
    const value: unknown = Reflect.get(boxed, field, status);
    validateRequirement(id, value !== undefined, 'output.status must be a field map in map mode');
    entries.push([field, value]);
  }
  return Object.freeze(Object.fromEntries(entries));
}

/** Capture the nested status in the caller's order. Status key sets may be passed at run time. */
function snapshotOutput<Output extends object, const Fields extends readonly (keyof Output)[]>(
  output: Output,
  fields: Fields & (number extends Fields['length'] ? never : unknown),
  statusFields: readonly string[] | undefined,
  statusShape: 'map' | 'scalar',
  id: string
) {
  const captured = captureConstructionFields<Output, Fields>(output, fields);
  const status = 'status' in captured ? captured.status : undefined;
  return Object.freeze({
    ...captured,
    ...(status
      ? {
          status:
            statusShape === 'scalar'
              ? status
              : typeof status === 'object' || typeof status === 'function'
                ? snapshotStatus(status, statusFields)
                : snapshotPrimitiveStatus(status, statusFields ?? DEFAULT_STATUS_FIELDS, id)
        }
      : {})
  });
}

function snapshotRobust(robust: Readonly<RobustInput<object>>, id: string) {
  const output: Partial<Record<(typeof ROBUST_OUTPUT_FIELDS)[number], unknown>> = robust.output;
  return Object.freeze({
    ...robust,
    ...(robust.kernel ? {kernel: snapshotRegressionWeights(robust.kernel)} : {}),
    output: snapshotOutput(output, ROBUST_OUTPUT_FIELDS, ROBUST_STATUS_FIELDS, 'map', id)
  });
}

/** Named GPU/CPU forms capture scalar options and port-name maps before lowering. */
export function snapshotRegressionOperationProps<
  Props extends OperationInput,
  const StatusFields extends readonly string[] = typeof DEFAULT_STATUS_FIELDS
>(
  input: Props &
    RegressionStatusConstraint<
      Props,
      typeof OPERATION_FIELDS,
      typeof OPERATION_OUTPUT_FIELDS,
      'map',
      StatusFields
    >,
  statusFields?: StatusFields
): RegressionSnapshot<
  Props,
  (typeof OPERATION_FIELDS)[number],
  (typeof OPERATION_OUTPUT_FIELDS)[number],
  StatusFields,
  'map'
>;
export function snapshotRegressionOperationProps(
  input: OperationInput,
  statusFields?: readonly string[]
) {
  const props = captureConstructionFields(input, OPERATION_FIELDS);
  const capturedRobust = props.robust && captureConstructionFields(props.robust, ROBUST_FIELDS);
  const output: Partial<Record<(typeof OPERATION_OUTPUT_FIELDS)[number], unknown>> = props.output;
  const id = props.id ?? 'spatial-regression';
  return Object.freeze({
    ...props,
    weights: snapshotRegressionWeights(props.weights),
    output: snapshotOutput(output, OPERATION_OUTPUT_FIELDS, statusFields, 'map', id),
    ...(capturedRobust ? {robust: snapshotRobust(capturedRobust, id)} : {})
  });
}

type RegressionConstructionInput = RegressionInput<GPUSpatialWeights | GPUChunkedSpatialWeights>;

function captureRegressionFields<
  Props extends RegressionConstructionInput,
  const Fields extends readonly (keyof Props & string)[]
>(
  input: Props,
  fields: RegressionFieldTuple<Fields>
): Readonly<
  Pick<Props, Fields[number] | 'weights' | 'output'> &
    Partial<Pick<RegressionConstructionInput, 'id' | 'robust'>>
>;
function captureRegressionFields<
  Props extends RegressionConstructionInput,
  const Fields extends readonly (keyof Props & string)[]
>(input: Props, fields: Fields & (number extends Fields['length'] ? never : unknown)) {
  return captureConstructionFields<Props, Fields>(input, fields);
}

/** Scalar mode must be supplied explicitly because an omitted mode captures a map. @internal */
export type RegressionStatusMode<Shape extends 'map' | 'scalar'> = [statusShape?: Shape] &
  ('map' extends Shape ? unknown : [statusShape: Shape]);

/** Construction-time scalars and nested maps, including inherited getters, are read once. */
export function snapshotRegressionConstructionProps<
  Props extends RegressionConstructionInput,
  const Fields extends readonly (keyof Props & string)[],
  const OutputFields extends readonly (keyof Props['output'] & string)[],
  const StatusFields extends readonly string[] = typeof DEFAULT_STATUS_FIELDS,
  const StatusShape extends 'map' | 'scalar' = 'map'
>(
  input: Props & RegressionStatusConstraint<Props, Fields, OutputFields, StatusShape, StatusFields>,
  fields: RegressionFieldTuple<Fields>,
  outputFields: OutputFields & (number extends OutputFields['length'] ? never : unknown),
  defaultId: string,
  statusFields?: StatusFields,
  ...statusMode: RegressionStatusMode<StatusShape>
): RegressionSnapshot<Props, Fields[number], OutputFields[number], StatusFields, StatusShape>;
export function snapshotRegressionConstructionProps<
  Props extends RegressionConstructionInput,
  const Fields extends readonly (keyof Props & string)[],
  const OutputFields extends readonly (keyof Props['output'] & string)[]
>(
  input: Props,
  fields: RegressionFieldTuple<Fields>,
  outputFields: OutputFields & (number extends OutputFields['length'] ? never : unknown),
  defaultId: string,
  statusFields: readonly string[] | undefined = undefined,
  statusShape: 'map' | 'scalar' = 'map'
) {
  const captured = captureRegressionFields<Props, Fields>(input, fields);
  const weights = snapshotRegressionWeights<RegressionConstructionInput['weights']>(
    captured.weights
  );
  const id = captured.id ?? defaultId;
  for (const view of getRegressionCompletenessViews(weights)) {
    validateSinglePackedView(view, ['uint32'], `${id} weights status`);
    validateRequirement(id, view.length >= 1, 'weights status must hold at least one uint32');
  }
  const capturedRobust =
    captured.robust && captureConstructionFields(captured.robust, ROBUST_FIELDS);
  return Object.freeze({
    ...captured,
    weights,
    output: snapshotOutput<Props['output'], OutputFields>(
      captured.output,
      outputFields,
      statusFields,
      statusShape,
      id
    ),
    ...(capturedRobust ? {robust: snapshotRobust(capturedRobust, id)} : {})
  });
}
