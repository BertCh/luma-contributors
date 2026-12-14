// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGroupAggregation} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  CONFLATION_PREPARE_WGSL,
  EDGE_WORDS,
  FEATURE_HEADER_WORDS
} from '../feature-conflation/feature-conflation-kernels';
import {
  CONFLATION_STATUS_KEYS,
  getGPUFeatureConflationCommandNodes
} from '../feature-conflation/gpu-feature-conflation';
import {
  GPU_FEATURE_CONFLATION_PARAMETER_LENGTH,
  GPUFeatureConflation,
  type GPUFeatureConflationOutput
} from '../feature-conflation/index';
import {
  CONFLATION_PARAMETER_CHECK_WGSL,
  CONFLATION_PARAMETERS_WGSL
} from '../feature-conflation/feature-conflation-parameters';
import type {GPUPredictionReconciliation} from './gpu-prediction-reconciliation';
import {
  getReconciliationClassifyWGSL,
  getReconciliationLivePredictionWGSL,
  getReconciliationPublishFeatureWGSL,
  getReconciliationPublishSummaryWGSL,
  PREDICTION_LIVE_COUNT_WORD,
  RECONCILIATION_CLASSIFICATION_WGSL,
  RECONCILIATION_COMMON_WGSL,
  RECONCILIATION_COUNT_WORDS,
  RECONCILIATION_FEATURE_WORDS,
  RECONCILIATION_KEYS_WGSL,
  RECONCILIATION_PARAMETER_CHECK_WGSL,
  RECONCILIATION_SUMMARY_WGSL,
  RECONCILIATION_THRESHOLDS_WGSL
} from './prediction-reconciliation-kernels';
import {PREDICTION_RECONCILIATION_ID} from './prediction-reconciliation-parameters';
import {RECONCILIATION_INPUT_STATUS_FIELDS} from './prediction-reconciliation-types';
import {ZONE_ISSUES_WGSL} from './prediction-reconciliation-zone-kernels';
import {getPredictionReconciliationZoneNodes} from './prediction-reconciliation-zone-nodes';

function read(name: string, view: GraphDataView, type: 'u32' | 'f32' = 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(
  name: string,
  view: GraphDataView,
  type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

export function getPredictionReconciliationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUPredictionReconciliation,
  featureStride: number
): GPUCommandNode<Parameters>[] {
  const {id, props, predictionCount, referenceCount, zoneCount, maximumVerticesPerFeature} =
    contributor;
  const {output, zones, candidateCapacity, predictionCount: residentCount} = props;
  const featureCount = predictionCount + referenceCount;
  const scratchRows = Math.max(1, featureCount);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const scalar = (name: string) => words(name, 1);
  const add = (
    variant: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: PREDICTION_RECONCILIATION_ID,
        variant,
        ...options
      })
    );
  };

  const header =
    RECONCILIATION_COMMON_WGSL +
    `
const PREDICTION_COUNT: u32 = ${predictionCount}u;
`;
  const livePrediction = residentCount ? getReconciliationLivePredictionWGSL(predictionCount) : '';
  const control = words(
    'control',
    residentCount ? PREDICTION_LIVE_COUNT_WORD + 1 : PREDICTION_LIVE_COUNT_WORD
  );
  let prediction = props.prediction;
  if (residentCount) {
    add('read-prediction-count', {
      invocationCount: 1,
      bindings: [read('predictionCount', residentCount), write('control', control)],
      declarations: header + livePrediction,
      body: `let count = predictionCount[predictionCountOffset];
  let countValid = count <= PREDICTION_COUNT;
  control[controlOffset + PREDICTION_LIVE_COUNT] = select(0u, count, countValid);
  control[controlOffset + INPUT_INCOMPLETE] = u32(!countValid);`
    });
    const featureOffsets = words('masked-prediction-offsets', predictionCount + 1);
    add('mask-prediction-offsets', {
      invocationCount: featureOffsets.length,
      bindings: [
        read('sourceOffsets', prediction.featureOffsets),
        read('control', control),
        write('featureOffsets', featureOffsets)
      ],
      declarations: livePrediction,
      // Preserve the terminal offset and repeat it for empty suffix spans. Conflation rejects
      // those spans before reading polygon offsets or vertices, and gives them inverted bounds.
      body: `let liveCount = control[controlOffset + PREDICTION_LIVE_COUNT];
  featureOffsets[featureOffsetsOffset + index] = sourceOffsets[sourceOffsetsOffset + min(index, liveCount)];`
    });
    prediction = {...prediction, featureOffsets};
  }

  const conflationFeatures = (side: string, length: number) => ({
    matchRows: words(`${side}-matches`, length),
    componentRows: words(`${side}-components`, length),
    changeClasses: words(`${side}-classes`, length),
    validity: words(`${side}-validity`, length)
  });
  const conflationOutput: GPUFeatureConflationOutput = {
    leftRows: words('candidate-prediction-rows', candidateCapacity),
    rightRows: words('candidate-reference-rows', candidateCapacity),
    scores: createTransientView(graph, `${id}-candidate-scores`, 'float32x3', candidateCapacity),
    distances: createTransientView(
      graph,
      `${id}-candidate-distances`,
      'float32x4',
      candidateCapacity
    ),
    left: conflationFeatures('prediction-conflation', predictionCount),
    right: conflationFeatures('reference-conflation', referenceCount),
    status: Object.fromEntries(
      CONFLATION_STATUS_KEYS.map(name => [name, scalar(`conflation-${name}`)])
    ) as GPUFeatureConflationOutput['status']
  };
  const conflation = new GPUFeatureConflation({
    id: `${id}-conflation`,
    left: prediction,
    right: props.reference,
    spatialContext: contributor.spatialContext,
    maximumIterations: contributor.maximumIterations,
    maximumVerticesPerFeature,
    parameters: graph.createDataView(props.parameters.buffer, {
      format: 'float32',
      byteOffset: props.parameters.byteOffset,
      length: GPU_FEATURE_CONFLATION_PARAMETER_LENGTH
    }),
    output: conflationOutput
  });
  const componentActivity = residentCount
    ? graph.createDataView(control.buffer, {
        format: 'uint32',
        byteOffset: control.byteOffset + PREDICTION_LIVE_COUNT_WORD * Uint32Array.BYTES_PER_ELEMENT,
        length: 1
      })
    : undefined;
  nodes.push(...getGPUFeatureConflationCommandNodes(graph, conflation, componentActivity));

  const pairs = words('matched-pair-rows', 2 * scratchRows);
  add('initialize-pair-rows', {
    invocationCount: scratchRows,
    bindings: [write('pairRows', pairs)],
    declarations: header,
    body: `let address = pairRowsOffset + index * 2u;
  pairRows[address] = NO_ROW;
  pairRows[address + 1u] = NO_ROW;`
  });
  if (predictionCount > 0 && referenceCount > 0) {
    add('index-mutual-pairs', {
      invocationCount: candidateCapacity,
      bindings: [
        read('candidateCount', conflationOutput.status.count),
        read('predictionRows', conflationOutput.leftRows),
        read('referenceRows', conflationOutput.rightRows),
        read('predictionMatches', conflationOutput.left.matchRows),
        read('referenceMatches', conflationOutput.right.matchRows),
        write('pairRows', pairs)
      ],
      declarations: header,
      body: `if (index >= candidateCount[candidateCountOffset]) { return; }
  let predictionRow = predictionRows[predictionRowsOffset + index];
  let referenceRow = referenceRows[referenceRowsOffset + index];
  if (predictionMatches[predictionMatchesOffset + predictionRow] != referenceRow ||
      referenceMatches[referenceMatchesOffset + referenceRow] != predictionRow) { return; }
  // A retained candidate occurs once, and mutual-best pairs have disjoint endpoints.
  let predictionAddress = pairRowsOffset + predictionRow * 2u;
  let referenceAddress = pairRowsOffset + (PREDICTION_COUNT + referenceRow) * 2u;
  pairRows[predictionAddress] = index;
  pairRows[predictionAddress + 1u] = referenceRow;
  pairRows[referenceAddress] = index;
  pairRows[referenceAddress + 1u] = predictionRow;`
    });
  }

  const areas = createTransientView(graph, `${id}-areas`, 'float32', scratchRows);
  const centers =
    zones && featureCount > 0
      ? createTransientView(graph, `${id}-centers`, 'float32x4', featureCount)
      : undefined;
  if (featureCount > 0) {
    // The same bounded preparation used by conflation avoids a second area or centroid convention.
    // Its two side-specific passes reuse scratch, packing only the measures reconciliation needs.
    const preparationRows = Math.max(predictionCount, referenceCount);
    const prepared = createTransientView(
      graph,
      `${id}-prepared`,
      'float32',
      preparationRows * featureStride
    );
    const minima = createTransientView(graph, `${id}-minima`, 'float32x2', preparationRows);
    const maxima = createTransientView(graph, `${id}-maxima`, 'float32x2', preparationRows);
    for (const [side, count, base] of [
      ['prediction', predictionCount, 0],
      ['reference', referenceCount, predictionCount]
    ] as const) {
      if (count === 0) continue;
      const {positions, featureOffsets, polygonOffsets, ringOffsets} =
        side === 'prediction' ? prediction : props.reference;
      add(`measure-${side}`, {
        invocationCount: count,
        bindings: [
          read('positions', positions, 'f32'),
          read('featureOffsets', featureOffsets),
          read('polygonOffsets', polygonOffsets),
          read('ringOffsets', ringOffsets),
          write('prepared', prepared, 'f32'),
          write('minima', minima, 'f32'),
          write('maxima', maxima, 'f32')
        ],
        declarations: `const FEATURE_HEADER: u32 = ${FEATURE_HEADER_WORDS}u;
const FEATURE_STRIDE: u32 = ${featureStride}u;
const EDGE_WORDS: u32 = ${EDGE_WORDS}u;
const POSITION_COUNT: u32 = ${positions.length}u;
const POLYGON_OFFSET_COUNT: u32 = ${polygonOffsets.length}u;
const RING_OFFSET_COUNT: u32 = ${ringOffsets.length}u;
const MAXIMUM_VERTICES: u32 = ${maximumVerticesPerFeature}u;
const MAXIMUM_RINGS: u32 = ${Math.floor(maximumVerticesPerFeature / 3)}u;
${CONFLATION_PREPARE_WGSL}`,
        body: 'prepareFeature(index);'
      });
      add(`pack-measures-${side}`, {
        invocationCount: count,
        bindings: [
          read('prepared', prepared, 'f32'),
          write('areas', areas, 'f32'),
          ...(centers ? [write('centers', centers, 'f32')] : [])
        ],
        body: `let record = preparedOffset + index * ${featureStride}u;
  let row = ${base}u + index;
  var area = 0.0;
  var center = vec4f(0.0);
  if (prepared[record] > 0.0) {
    area = prepared[record + 1u];
    center = vec4f(prepared[record + 2u], prepared[record + 3u],
      prepared[record + 4u], prepared[record + 5u]);
  }
  areas[areasOffset + row] = area;
  ${
    centers
      ? `let address = centersOffset + row * 4u;
  centers[address] = center.x;
  centers[address + 1u] = center.y;
  centers[address + 2u] = center.z;
  centers[address + 3u] = center.w;`
      : ''
  }`
      });
    }
  }

  if (!residentCount) {
    add('initialize-input-certificates', {
      invocationCount: 1,
      bindings: [write('control', control)],
      declarations: header,
      body: 'control[controlOffset + INPUT_INCOMPLETE] = 0u;'
    });
  }
  for (const side of ['prediction', 'reference'] as const) {
    const status = side === 'prediction' ? props.predictionStatus : props.referenceStatus;
    if (!status) continue;
    const checks: string[] = [];
    const bindings: WGSLKernelBinding[] = [];
    for (const name of RECONCILIATION_INPUT_STATUS_FIELDS) {
      const view = status[name];
      if (!view) continue;
      bindings.push(read(name, view));
      const expected = name === 'complete' || name === 'converged' ? '1u' : '0u';
      checks.push(`${name}[${name}Offset] == ${expected}`);
    }
    if (checks.length === 0) continue;
    add(`check-${side}-certificates`, {
      invocationCount: 1,
      bindings: [...bindings, write('control', control)],
      declarations: header,
      body: `if (!(${checks.join(' && ')})) {
    control[controlOffset + INPUT_INCOMPLETE] = 1u;
  }`
    });
  }

  const parameters = read('parameters', props.parameters, 'f32');
  const conflationStatus = conflationOutput.status;
  // Every masked span contributes exactly one empty-feature rejection in the reused preparation.
  const maskedCount = residentCount
    ? 'PREDICTION_COUNT - control[controlOffset + PREDICTION_LIVE_COUNT]'
    : '0u';
  // Conflation's complete certificate also covers overlap components. This consumer uses
  // only mutual-best rows and pair measures, both selected before component labelling.
  add('certify-correspondence', {
    invocationCount: 1,
    bindings: [
      read('conflationOverflow', conflationStatus.overflow),
      read('conflationInvalid', conflationStatus.invalidCount),
      read('conflationUnresolved', conflationStatus.unresolvedCount),
      parameters,
      write('control', control)
    ],
    declarations:
      header +
      livePrediction +
      RECONCILIATION_PARAMETER_CHECK_WGSL +
      IS_FINITE_BITS_WGSL +
      CONFLATION_PARAMETERS_WGSL,
    body: `let globalValid = conflationOverflow[conflationOverflowOffset] == 0u &&
    conflationInvalid[conflationInvalidOffset] == ${maskedCount} &&
    conflationUnresolved[conflationUnresolvedOffset] == 0u &&
    control[controlOffset + INPUT_INCOMPLETE] == 0u &&
    (${CONFLATION_PARAMETER_CHECK_WGSL}) &&
    validChangeThreshold(shiftThreshold()) && validChangeThreshold(shapeThreshold());
  control[controlOffset + GLOBAL_VALID] = u32(globalValid);`
  });

  const zoneStage =
    zones &&
    getPredictionReconciliationZoneNodes(graph, {
      id,
      zones,
      spatialContext: contributor.spatialContext,
      centers,
      control,
      predictionCapacity: residentCount ? predictionCount : undefined
    });
  if (zoneStage) nodes.push(...zoneStage.nodes);
  const rawZones = zoneStage?.rawZones;
  const zoneOverflow = zoneStage?.overflow;
  const zoneUnresolved = zoneStage?.unresolved;
  const zoneIssues = zoneStage?.issues;
  add('certify-zoning', {
    invocationCount: 1,
    bindings: [
      write('control', control),
      ...(zoneIssues ? [read('zoneIssues', zoneIssues)] : []),
      ...(zoneOverflow ? [read('zoneOverflow', zoneOverflow)] : []),
      ...(zoneUnresolved ? [read('zoneUnresolved', zoneUnresolved)] : [])
    ],
    declarations: header + ZONE_ISSUES_WGSL,
    body: `let zoneValid = control[controlOffset + GLOBAL_VALID] == 1u
    ${
      zoneIssues
        ? `&& zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT] == 0u
    && zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES] == 0u`
        : ''
    }
    ${zoneOverflow ? '&& zoneOverflow[zoneOverflowOffset] == 0u' : ''}
    ${zoneUnresolved ? '&& zoneUnresolved[zoneUnresolvedOffset] == 0u' : ''};
  control[controlOffset + ZONES_VALID] = u32(zoneValid);`
  });

  const records = words('feature-results', scratchRows * RECONCILIATION_FEATURE_WORDS);
  if (featureCount > 0) {
    add('classify', {
      invocationCount: featureCount,
      bindings: [
        read('pairRows', pairs),
        parameters,
        read('areas', areas, 'f32'),
        read('scores', conflationOutput.scores, 'f32'),
        read('pairDistances', conflationOutput.distances, 'f32'),
        read('control', control),
        ...(rawZones ? [read('rawZones', rawZones)] : []),
        write('records', records)
      ],
      declarations:
        header +
        livePrediction +
        RECONCILIATION_THRESHOLDS_WGSL +
        RECONCILIATION_CLASSIFICATION_WGSL +
        `
fn zoneForRow(row: u32) -> u32 {
  ${
    rawZones
      ? `if (control[controlOffset + ZONES_VALID] != 0u) {
    return rawZones[rawZonesOffset + row];
  }`
      : ''
  }
  return NO_ROW;
}
`,
      body: getReconciliationClassifyWGSL(Boolean(residentCount))
    });
  }

  const keyStride = zones ? 6 : 3;
  const keys = words('summary-group-keys', scratchRows * keyStride);
  const coverageUnresolved = scalar('coverage-unresolved');
  add('initialize-coverage-status', {
    invocationCount: 1,
    bindings: [write('coverageUnresolved', coverageUnresolved)],
    body: 'coverageUnresolved[coverageUnresolvedOffset] = 0u;'
  });
  add('make-summary-keys', {
    invocationCount: scratchRows,
    bindings: [
      ...(featureCount > 0
        ? [read('records', records), write('coverageUnresolved', coverageUnresolved, 'atomic<u32>')]
        : []),
      write('keys', keys)
    ],
    declarations: header + RECONCILIATION_KEYS_WGSL,
    body: `let keyAddress = keysOffset + index * ${keyStride}u;
  clearKeys(keyAddress);
  ${zones ? 'clearKeys(keyAddress + 3u);' : ''}
  ${
    featureCount > 0
      ? `let address = recordsOffset + index * RECORD_WORDS;
  let opposite = records[address];
  let flags = records[address + 1u];
  if (flags == NO_ROW || (opposite != NO_ROW && index < PREDICTION_COUNT)) { return; }
  let completenessBits = records[address + 3u] & 0x7fffffffu;
  let correctnessBits = records[address + 4u] & 0x7fffffffu;
  if (opposite != NO_ROW && max(completenessBits, correctnessBits) > 0x7f800000u) {
    atomicAdd(&coverageUnresolved[coverageUnresolvedOffset], 1u);
  }
  let event = select(select(0u, 1u, (flags & MISSING) != 0u), 2u, (flags & EXTRA) != 0u);
  writeKeys(keyAddress, 0u, event, flags);
  ${
    zones
      ? `let zone = records[address + 2u];
  if (zone != NO_ROW) { writeKeys(keyAddress + 3u, zone + 1u, event, flags); }`
      : ''
  }`
      : ''
  }`
  });
  const countTable = words('summary-count-table', (zoneCount + 1) * RECONCILIATION_COUNT_WORDS);
  nodes.push(
    ...new GPUGroupAggregation({
      id: `${id}-count-events`,
      keys,
      operation: 'count',
      output: countTable
    }).getCommandNodes(graph)
  );

  for (const [side, count, base] of [
    ['prediction', predictionCount, 0],
    ['reference', referenceCount, predictionCount]
  ] as const) {
    if (count === 0) continue;
    const feature = output[side];
    const residentPrediction = residentCount !== undefined && side === 'prediction';
    add(`publish-${side}`, {
      invocationCount: count,
      bindings: [
        read('records', records),
        read('control', control),
        write('matchRows', feature.matchRows),
        write('changeFlags', feature.changeFlags),
        write('metrics', feature.metrics, residentPrediction ? 'u32' : 'f32'),
        write('distances', feature.distances, residentPrediction ? 'u32' : 'f32'),
        write('zoneRows', feature.zoneRows),
        write('validity', feature.validity)
      ],
      declarations: header + livePrediction + `const ROW_BASE: u32 = ${base}u;`,
      body: getReconciliationPublishFeatureWGSL(residentPrediction)
    });
  }

  for (const [name, summary, count, base] of [
    ['summary', output.summary, 1, 0],
    ['zones', output.zones, zoneCount, 1]
  ] as const) {
    if (!summary) continue;
    add(`publish-${name}`, {
      invocationCount: count,
      bindings: [
        read('countTable', countTable),
        read('control', control),
        write('counts', summary.counts),
        write('changeCounts', summary.changeCounts),
        write('metrics', summary.metrics, 'f32'),
        write('validity', summary.validity)
      ],
      declarations: header + RECONCILIATION_SUMMARY_WGSL + `const BUCKET_BASE: u32 = ${base}u;`,
      body: getReconciliationPublishSummaryWGSL(name === 'zones')
    });
  }

  add('publish-completeness', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      read('coverageUnresolved', coverageUnresolved),
      write('complete', output.status.complete)
    ],
    declarations: header,
    body: `complete[completeOffset] = u32(control[controlOffset + ZONES_VALID] == 1u &&
    coverageUnresolved[coverageUnresolvedOffset] == 0u);`
  });
  add('publish-loss', {
    invocationCount: 1,
    bindings: [
      read('conflationOverflow', conflationStatus.overflow),
      read('conflationUnresolved', conflationStatus.unresolvedCount),
      read('coverageUnresolved', coverageUnresolved),
      ...(zoneOverflow ? [read('zoneOverflow', zoneOverflow)] : []),
      ...(zoneUnresolved ? [read('zoneUnresolved', zoneUnresolved)] : []),
      ...(zoneIssues ? [read('zoneIssues', zoneIssues)] : []),
      write('candidateOverflow', output.status.candidateOverflow),
      write('unresolvedCount', output.status.unresolvedCount)
    ],
    declarations: ZONE_ISSUES_WGSL,
    body: `candidateOverflow[candidateOverflowOffset] = conflationOverflow[conflationOverflowOffset]
    ${zoneOverflow ? '| zoneOverflow[zoneOverflowOffset]' : ''};
  unresolvedCount[unresolvedCountOffset] = conflationUnresolved[conflationUnresolvedOffset] +
    coverageUnresolved[coverageUnresolvedOffset]
    ${
      zoneIssues
        ? `+ zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT]
    + zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES]`
        : ''
    }
    ${zoneUnresolved ? '+ zoneUnresolved[zoneUnresolvedOffset]' : ''};`
  });
  add('publish-iterations', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      read('sourceIterations', conflationStatus.iterationCount),
      read('sourceConverged', conflationStatus.converged),
      read('sourceLimit', conflationStatus.iterationLimitReached),
      write('inputIncomplete', output.status.inputIncomplete),
      write('iterationCount', output.status.iterationCount),
      write('converged', output.status.converged),
      write('iterationLimitReached', output.status.iterationLimitReached)
    ],
    declarations: header,
    body: `inputIncomplete[inputIncompleteOffset] = control[controlOffset + INPUT_INCOMPLETE];
  iterationCount[iterationCountOffset] = sourceIterations[sourceIterationsOffset];
  converged[convergedOffset] = sourceConverged[sourceConvergedOffset];
  iterationLimitReached[iterationLimitReachedOffset] = sourceLimit[sourceLimitOffset];`
  });
  add('publish-diagnostics', {
    invocationCount: 1,
    bindings: [
      read('sourceInvalid', conflationStatus.invalidCount),
      read('sourceApproximation', conflationStatus.approximation),
      ...(residentCount ? [read('control', control)] : []),
      write('invalidCount', output.status.invalidCount),
      write('approximation', output.status.approximation)
    ],
    declarations: residentCount ? header + livePrediction : undefined,
    body: `invalidCount[invalidCountOffset] = sourceInvalid[sourceInvalidOffset]${
      residentCount ? ` - (${maskedCount})` : ''
    };
  approximation[approximationOffset] = sourceApproximation[sourceApproximationOffset];`
  });
  return nodes;
}
