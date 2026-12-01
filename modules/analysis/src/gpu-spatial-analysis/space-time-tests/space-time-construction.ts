// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUTemporalContext} from '../../analysis-core/contracts/temporal-context';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import type {GPUNeighborSearchOutput} from '../neighbor-search/gpu-neighbor-search';

export type JacquezNeighborhood = GPUSpatialWeights &
  Pick<GPUNeighborSearchOutput, 'neighborCounts'>;

type SpaceTimeConstructionProps = {
  id?: string;
  pairs?: GPUSpatialWeights;
  neighbors?: JacquezNeighborhood;
  output: {
    statistics?: GraphDataView;
    counts?: GraphDataView;
    summary: GraphDataView<'float32'>;
    permutationCount?: GraphDataView<'uint32'>;
    usablePermutationCount?: GraphDataView<'uint32'>;
  };
  temporalContext?: GPUTemporalContext;
  distanceTransform?: {constant: number; power: number};
  timeTransform?: {constant: number; power: number};
};

type NeighborhoodPort = 'pairs' | 'neighbors';
type CapturedNeighborhood<Port extends NeighborhoodPort, Weights> = Port extends NeighborhoodPort
  ? Record<Port, Weights>
  : never;

const OUTPUT_FIELDS = [
  'counts',
  'statistics',
  'summary',
  'permutationCount',
  'usablePermutationCount'
] as const satisfies readonly (keyof SpaceTimeConstructionProps['output'])[];

const TRANSFORM_FIELDS = ['constant', 'power'] as const;
type SpaceTimeTransform = NonNullable<SpaceTimeConstructionProps['distanceTransform']>;

/** Capture declared destinations and neighborhood status before validation or deferred lowering. @internal */
export function snapshotSpaceTimeTestProps<
  Props extends SpaceTimeConstructionProps,
  const Keys extends readonly (keyof Props)[],
  Neighborhood extends NeighborhoodPort
>(
  props: Props,
  fields: Keys & (number extends Keys['length'] ? never : unknown),
  neighborhood: Neighborhood
) {
  const captured = captureConstructionFields<Props, Keys>(props, fields);
  const core = captured as Readonly<Partial<Pick<Props, keyof SpaceTimeConstructionProps>>>;
  const id = core.id ?? 'space-time-test';
  const neighborhoodPorts = core[neighborhood];
  validateRequirement(
    id,
    !!neighborhoodPorts && typeof neighborhoodPorts === 'object',
    `${neighborhood} must be a weights port map; received ${String(neighborhoodPorts)}`
  );
  const output = core.output;
  validateRequirement(
    id,
    !!output && typeof output === 'object',
    `output must be a port map; received ${String(output)}`
  );
  const neighborhoodWeights: JacquezNeighborhood = neighborhoodPorts;
  const weights = captureConstructionFields(neighborhoodWeights, [
    'offsets',
    'neighbors',
    'weights',
    'distances',
    'status',
    'information',
    'spatialContext'
  ]);
  const status = weights.status;
  const information =
    weights.information &&
    captureConstructionFields(weights.information, [
      'rowCount',
      'transform',
      'symmetric',
      'hasSelfWeights',
      'provenance'
    ]);
  const provenance = information?.provenance;
  const weightFields: Omit<typeof weights, 'status' | 'information' | 'spatialContext'> = weights;
  const informationFields: Omit<NonNullable<typeof information>, 'provenance'> | undefined =
    information;
  const capturedWeights = Object.freeze({
    ...weightFields,
    ...(neighborhood === 'neighbors'
      ? captureConstructionFields(neighborhoodWeights, ['neighborCounts'])
      : {}),
    status:
      status &&
      captureConstructionFields(status, [
        'count',
        'requiredCount',
        'overflow',
        'candidateOverflow',
        'uncertainCount',
        'invalidCount',
        'iterationCount',
        'converged',
        'iterationLimitReached',
        'approximation',
        'complete',
        'unresolvedCount'
      ]),
    information:
      informationFields &&
      Object.freeze({
        ...informationFields,
        provenance:
          provenance &&
          captureConstructionFields(provenance, [
            'source',
            'criterion',
            'neighborCount',
            'radius',
            'order'
          ])
      }),
    spatialContext:
      weights.spatialContext && snapshotConstructionSpatialContext(weights.spatialContext)
  });
  validateRequirement(
    id,
    capturedWeights.status?.complete === undefined,
    `${neighborhood}.status.complete requires a completeness-aware consumer`
  );
  const base: Omit<
    typeof captured,
    NeighborhoodPort | 'output' | 'temporalContext' | 'distanceTransform' | 'timeTransform'
  > = captured;
  const result = Object.freeze({
    ...base,
    [neighborhood]: capturedWeights,
    output: captureConstructionFields<Props['output'], typeof OUTPUT_FIELDS>(output, OUTPUT_FIELDS),
    temporalContext: core.temporalContext && snapshotSpaceTimeTemporalContext(core.temporalContext),
    distanceTransform:
      core.distanceTransform &&
      captureConstructionFields<SpaceTimeTransform, typeof TRANSFORM_FIELDS>(
        core.distanceTransform,
        TRANSFORM_FIELDS
      ),
    timeTransform:
      core.timeTransform &&
      captureConstructionFields<SpaceTimeTransform, typeof TRANSFORM_FIELDS>(
        core.timeTransform,
        TRANSFORM_FIELDS
      )
  });
  const capturedProps: Readonly<
    typeof base &
      Pick<typeof result, 'output' | 'temporalContext' | 'distanceTransform' | 'timeTransform'>
  > = result;
  // The computed property sets exactly the selected neighborhood on the result.
  return capturedProps as typeof capturedProps &
    CapturedNeighborhood<Neighborhood, typeof capturedWeights>;
}

/** Capture temporal metadata, including calendar steps, without copying any live data. @internal */
export function snapshotSpaceTimeTemporalContext(context: GPUTemporalContext) {
  const captured = captureConstructionFields(context, [
    'unit',
    'epoch',
    'encoding',
    'timeZone',
    'axis'
  ]);
  const axis = captured.axis;
  // Preserve invalid declarations for the named temporal-context validator to reject.
  if (!axis) return captured;
  const capturedKind = captureConstructionFields(axis, ['kind']);
  const kind = capturedKind.kind;
  if (kind !== 'regular' && kind !== 'irregular') return captured;
  if (kind === 'irregular') return Object.freeze({...captured, axis: Object.freeze({kind})});
  const capturedStep = captureConstructionFields(
    axis as Extract<GPUTemporalContext['axis'], {kind: 'regular'}>,
    ['step']
  );
  const step = capturedStep.step;
  return Object.freeze({
    ...captured,
    axis: Object.freeze({
      kind,
      step:
        step && typeof step === 'object'
          ? captureConstructionFields(step, ['calendarUnit', 'interval'])
          : step
    })
  });
}
