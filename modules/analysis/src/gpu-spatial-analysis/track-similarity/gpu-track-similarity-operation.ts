// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUTrackSimilarity, type GPUTrackSimilarityProps} from './gpu-track-similarity';
import {validateMultipartTrackMeasures} from './multipart-track-layout';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

/** Graph-value properties shared by the GPU and CPU track similarity operations. */
export type TrackSimilarityOperationProps = Omit<
  GPUTrackSimilarityProps,
  'linesA' | 'linesB' | 'pairA' | 'pairB' | 'activePairCount' | 'frechetEpsilon' | 'output'
> & {
  linesA: {positions: string; lineOffsets: string; featureOffsets?: string};
  linesB?: {positions: string; lineOffsets: string; featureOffsets?: string};
  pairA: string;
  pairB: string;
  /** Explicit pair capacity, inferred from pairA.length by the contributor. */
  pairCount: number;
  activePairCount?: string;
  frechetEpsilon?: string;
  output: {[Port in keyof GPUTrackSimilarityProps['output']]?: string};
};

/**
 * Vector operation form of GPUTrackSimilarity.
 * All props are compile-time; input vector contents can change on each run. Contributor validation
 * runs when the graph resolves its views. CPUTrackSimilarityOperation is the uncapped CPU twin.
 */
export class GPUTrackSimilarityOperation extends GPUContributorOperation {
  constructor(input: TrackSimilarityOperationProps) {
    const props = snapshotTrackSimilarityOperationProps(input);
    validateMultipartTrackMeasures(
      props.id ?? 'track-similarity',
      Boolean(props.linesA.featureOffsets || props.linesB?.featureOffsets),
      Object.keys(props.output).filter(
        key => props.output[key as keyof typeof props.output] !== undefined
      )
    );
    const inputs: Record<string, string> = {
      positionsA: props.linesA.positions,
      offsetsA: props.linesA.lineOffsets,
      pairA: props.pairA,
      pairB: props.pairB
    };
    if (props.linesA.featureOffsets) inputs['featuresA'] = props.linesA.featureOffsets;
    if (props.linesB) {
      inputs['positionsB'] = props.linesB.positions;
      inputs['offsetsB'] = props.linesB.lineOffsets;
      if (props.linesB.featureOffsets) inputs['featuresB'] = props.linesB.featureOffsets;
    }
    if (props.activePairCount !== undefined) inputs['activePairCount'] = props.activePairCount;
    if (props.frechetEpsilon !== undefined) inputs['frechetEpsilon'] = props.frechetEpsilon;
    const outputs: Record<string, GPUContributorOperationOutput> = {};
    for (const [port, value] of Object.entries(props.output)) {
      if (value !== undefined) {
        outputs[port] = {
          value,
          format: port === 'pairStatus' || port === 'frechetWithin' ? 'uint32' : 'float32',
          length: props.pairCount
        };
      }
    }
    super({
      id: props.id ?? 'track-similarity',
      emptyOutputPorts: Object.keys(outputs),
      inputs,
      outputs,
      createContributor: getView =>
        new GPUTrackSimilarity({
          ...props,
          linesA: {
            kind: 'lines',
            positions: getView('positionsA', 'float32x2'),
            lineOffsets: getView('offsetsA', 'uint32'),
            ...(props.linesA.featureOffsets ? {featureOffsets: getView('featuresA', 'uint32')} : {})
          },
          linesB: props.linesB
            ? {
                kind: 'lines',
                positions: getView('positionsB', 'float32x2'),
                lineOffsets: getView('offsetsB', 'uint32'),
                ...(props.linesB.featureOffsets
                  ? {featureOffsets: getView('featuresB', 'uint32')}
                  : {})
              }
            : undefined,
          pairA: getView('pairA', 'uint32'),
          pairB: getView('pairB', 'uint32'),
          activePairCount:
            props.activePairCount === undefined ? undefined : getView('activePairCount', 'uint32'),
          frechetEpsilon:
            props.frechetEpsilon === undefined ? undefined : getView('frechetEpsilon', 'float32'),
          output: Object.fromEntries(Object.keys(outputs).map(port => [port, getView(port)]))
        })
    });
  }
}

/** @internal Shared descriptor snapshot for both operation forms. */
export function snapshotTrackSimilarityOperationProps(props: TrackSimilarityOperationProps) {
  // Preserve the order and values of owned enumerable fields. Inherited and non-enumerable
  // construction fields fall through to the original receiver without re-reading owned getters.
  const ownFields = {...props};
  const enumerableFields: object = ownFields;
  const constructionFields = captureConstructionFields(
    new Proxy(ownFields, {
      get: (own, key) => Reflect.get(Object.hasOwn(own, key) ? own : props, key),
      has: (own, key) => Object.hasOwn(own, key) || Reflect.has(props, key)
    }),
    [
      'id',
      'spatialContext',
      'pairA',
      'pairB',
      'pairCount',
      'activePairCount',
      'densify',
      'maximumFrechetVertexCount',
      'frechetEpsilon',
      'dynamicTimeWarpingBandRadius',
      'editDistanceTolerance',
      'lcssTolerance',
      'lcssBandRadius'
    ]
  );
  return Object.freeze({
    ...enumerableFields,
    ...constructionFields,
    linesA: captureConstructionFields(props.linesA, ['positions', 'lineOffsets', 'featureOffsets']),
    linesB:
      props.linesB &&
      captureConstructionFields(props.linesB, ['positions', 'lineOffsets', 'featureOffsets']),
    output: Object.freeze({...props.output}),
    editDistanceGapPoint:
      props.editDistanceGapPoint &&
      (Object.freeze([...props.editDistanceGapPoint]) as readonly [number, number])
  });
}
