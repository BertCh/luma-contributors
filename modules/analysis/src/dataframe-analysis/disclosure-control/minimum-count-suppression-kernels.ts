// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUMinimumCountSuppressionProps} from './gpu-minimum-count-suppression';
import {
  GPU_MINIMUM_COUNT_SUPPRESSION_ROW_STATUS,
  MINIMUM_COUNT_SUPPRESSION_OPERATION
} from './minimum-count-suppression-parameters';

const STATE_WORD_COUNT = 5;
const STATE_LAYOUT = /* wgsl */ `
const LIVE_GROUP_COUNT: u32 = 0u;
const MINIMUM_PERSON_COUNT: u32 = 1u;
const CANNOT_PUBLISH: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
const SOURCE_OVERFLOW: u32 = 4u;
`;
const MISSING_KEYS = /* wgsl */ `
const MISSING_KEY: u32 = 0xffffffffu;
`;

/** Declares the private distinct-person count and caller-owned publication passes. @internal */
export function getMinimumCountSuppressionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUMinimumCountSuppressionProps>
): GPUCommandNode<Parameters>[] {
  const {groupRows, personIds, mask, values, output} = props;
  const groupCount = values.length;
  const rowCount = groupRows.length;
  const operation = MINIMUM_COUNT_SUPPRESSION_OPERATION;
  const namespace = `${id}-internal`;
  const makeWords = (name: string, length: number) =>
    createContributorTransientView(graph, `${namespace}-${name}`, 'uint32', length);
  const control = makeWords('control', STATE_WORD_COUNT);
  const nodes = [createInitializeNode(graph, namespace, props, control)];
  const personCounts = groupCount > 0 ? makeWords('person-counts', groupCount) : undefined;
  if (personCounts) {
    nodes.push(
      createFillNode(graph, {
        id: `${namespace}-clear-counts`,
        operation,
        view: personCounts,
        type: 'u32',
        value: '0u'
      })
    );
  }

  if (rowCount > 0) {
    const personKeys = makeWords('person-keys', rowCount);
    const groupKeys = makeWords('group-keys', rowCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${namespace}-prepare-keys`,
        operation,
        variant: 'prepare-keys',
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('groupRows', groupRows),
          getWGSLKernelBinding('personIds', personIds),
          ...(mask ? [getWGSLKernelBinding('rowMask', mask)] : []),
          getWGSLKernelBinding('control', control, 'atomic'),
          getWGSLKernelBinding('personKeys', personKeys, 'read_write'),
          getWGSLKernelBinding('groupKeys', groupKeys, 'read_write')
        ],
        declarations: STATE_LAYOUT + MISSING_KEYS,
        body: /* wgsl */ `
  var groupKey = MISSING_KEY;
  var personKey = MISSING_KEY;
  if (${mask ? 'rowMask[rowMaskOffset + index] != 0u' : 'true'}) {
    let groupRow = groupRows[groupRowsOffset + index];
    let personId = personIds[personIdsOffset + index];
    if (groupRow < atomicLoad(&control[controlOffset + LIVE_GROUP_COUNT]) && personId != MISSING_KEY) {
      groupKey = groupRow;
      personKey = personId;
    } else {
      atomicAdd(&control[controlOffset + INVALID_COUNT], 1u);
    }
  }
  personKeys[personKeysOffset + index] = personKey;
  groupKeys[groupKeysOffset + index] = groupKey;`
      })
    );

    if (personCounts) {
      const sortedPersonKeys = makeWords('sorted-person-keys', rowCount);
      const groupsByPerson = makeWords('groups-by-person', rowCount);
      nodes.push(
        ...new GPUSort({
          id: `${namespace}-sort-person`,
          keys: personKeys,
          values: groupKeys,
          outputKeys: sortedPersonKeys,
          outputValues: groupsByPerson,
          algorithm: 'radix'
        }).getCommandNodes(graph)
      );
      // The stable second sort keeps the first pass's person order within each group.
      nodes.push(
        ...new GPUSort({
          id: `${namespace}-sort-group`,
          keys: groupsByPerson,
          values: sortedPersonKeys,
          outputKeys: groupKeys,
          outputValues: personKeys,
          algorithm: 'radix'
        }).getCommandNodes(graph)
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${namespace}-count-people`,
          operation,
          variant: 'count-people',
          invocationCount: rowCount,
          bindings: [
            getWGSLKernelBinding('sortedGroupKeys', groupKeys),
            getWGSLKernelBinding('sortedPersonKeys', personKeys),
            getWGSLKernelBinding('personCounts', personCounts, 'atomic')
          ],
          declarations: MISSING_KEYS,
          body: /* wgsl */ `
  let groupKey = sortedGroupKeys[sortedGroupKeysOffset + index];
  if (groupKey == MISSING_KEY) { return; }
  if (index > 0u) {
    let previous = index - 1u;
    if (groupKey == sortedGroupKeys[sortedGroupKeysOffset + previous] &&
        sortedPersonKeys[sortedPersonKeysOffset + index] ==
          sortedPersonKeys[sortedPersonKeysOffset + previous]) {
      return;
    }
  }
  atomicAdd(&personCounts[personCountsOffset + groupKey], 1u);`
        })
      );
    }
  }

  if (personCounts) {
    nodes.push(createValuesNode(graph, namespace, props, control, personCounts));
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${namespace}-publish-status`,
      operation,
      variant: 'publish-status',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('control', control),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('invalidCount', output.status.invalidCount, 'read_write'),
        ...(output.status.overflow
          ? [getWGSLKernelBinding('overflow', output.status.overflow, 'read_write')]
          : [])
      ],
      declarations: STATE_LAYOUT,
      body: /* wgsl */ `
  let malformedCount = control[controlOffset + INVALID_COUNT];
  let sourceOverflow = control[controlOffset + SOURCE_OVERFLOW];
  invalidCount[invalidCountOffset] = malformedCount;
  complete[completeOffset] = u32(malformedCount == 0u &&
    control[controlOffset + CANNOT_PUBLISH] == 0u && sourceOverflow == 0u);
  ${output.status.overflow ? 'overflow[overflowOffset] = sourceOverflow;' : ''}`
    })
  );
  return nodes;
}

function createInitializeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  namespace: string,
  {
    values,
    parameters,
    sourceStatus,
    sourceOverflowPolicy
  }: Readonly<GPUMinimumCountSuppressionProps>,
  control: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const sourceCount = sourceStatus?.count;
  const sourceComplete = sourceStatus?.complete;
  const sourceOverflow = sourceStatus?.overflow;
  const overflowPolicy = sourceOverflowPolicy ?? 'withhold';
  const lossBindings = [
    ['sourceCandidateOverflow', sourceStatus?.candidateOverflow],
    ['sourcePairOverflow', sourceStatus?.pairOverflow],
    ['sourceSumOverflow', sourceStatus?.sumOverflow]
  ] as const;
  const suppliedLoss = lossBindings.flatMap(([name, view]) =>
    view ? [getWGSLKernelBinding(name, view)] : []
  );
  const incompleteChecks = [
    'minimumPersonCount == 0u',
    'sourceCountValue > GROUP_COUNT',
    ...(overflowPolicy === 'retain-exact-rows' ? [] : ['sourceTruncated']),
    ...(sourceComplete ? ['sourceComplete[sourceCompleteOffset] != 1u'] : []),
    ...suppliedLoss.map(({name}) => `${name}[${name}Offset] != 0u`)
  ];
  return createWGSLKernelNode(graph, {
    id: `${namespace}-initialize`,
    operation: MINIMUM_COUNT_SUPPRESSION_OPERATION,
    // The recording path verifies this compiled workload variant against the contributor policy.
    variant: overflowPolicy,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('parameters', parameters),
      ...(sourceCount ? [getWGSLKernelBinding('sourceCount', sourceCount)] : []),
      ...(sourceComplete ? [getWGSLKernelBinding('sourceComplete', sourceComplete)] : []),
      ...(sourceOverflow ? [getWGSLKernelBinding('sourceOverflow', sourceOverflow)] : []),
      ...suppliedLoss,
      getWGSLKernelBinding('control', control, 'read_write')
    ],
    declarations: STATE_LAYOUT + 'override GROUP_COUNT: u32;\n',
    constants: {GROUP_COUNT: values.length},
    body: /* wgsl */ `
  let minimumPersonCount = parameters[parametersOffset];
  let sourceCountValue = ${sourceCount ? 'sourceCount[sourceCountOffset]' : 'GROUP_COUNT'};
  let sourceTruncated = ${sourceOverflow ? 'sourceOverflow[sourceOverflowOffset] != 0u' : 'false'};
  control[controlOffset + LIVE_GROUP_COUNT] = min(sourceCountValue, GROUP_COUNT);
  control[controlOffset + MINIMUM_PERSON_COUNT] = minimumPersonCount;
  control[controlOffset + CANNOT_PUBLISH] = u32(${incompleteChecks.join(' ||\n    ')});
  control[controlOffset + INVALID_COUNT] = 0u;
  control[controlOffset + SOURCE_OVERFLOW] = u32(sourceTruncated);`
  });
}

function createValuesNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  namespace: string,
  {values, aggregateValidity, geometryMask, output}: Readonly<GPUMinimumCountSuppressionProps>,
  control: GraphDataView<'uint32'>,
  personCounts: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const rowStatus = GPU_MINIMUM_COUNT_SUPPRESSION_ROW_STATUS;
  const isFloat = values.format === 'float32';
  const wordCount = values.rowByteLength / Uint32Array.BYTES_PER_ELEMENT;
  const invalidValueChecks = [
    'control[controlOffset + CANNOT_PUBLISH] != 0u',
    'control[controlOffset + INVALID_COUNT] != 0u',
    ...(aggregateValidity ? ['aggregateValidity[aggregateValidityOffset + index] == 0u'] : []),
    ...(isFloat ? ['!isFiniteValueBits(sourceValues[inputWord])'] : [])
  ];
  return createWGSLKernelNode(graph, {
    id: `${namespace}-publish-values`,
    operation: MINIMUM_COUNT_SUPPRESSION_OPERATION,
    variant: 'publish-values',
    invocationCount: values.length,
    bindings: [
      getWGSLKernelBinding('control', control),
      getWGSLKernelBinding('personCounts', personCounts),
      // Bind raw words so finite float values retain signed zero and subnormal encodings.
      {name: 'sourceValues', view: values, type: 'u32', access: 'read'},
      ...(aggregateValidity ? [getWGSLKernelBinding('aggregateValidity', aggregateValidity)] : []),
      ...(geometryMask ? [getWGSLKernelBinding('geometryMask', geometryMask)] : []),
      {name: 'publishedValues', view: output.values, type: 'u32', access: 'read_write'},
      getWGSLKernelBinding('validity', output.validity, 'read_write'),
      getWGSLKernelBinding('publicationStatus', output.rowStatus, 'read_write')
    ],
    declarations: isFloat ? STATE_LAYOUT + IS_FINITE_VALUE_BITS_WGSL : STATE_LAYOUT,
    body: /* wgsl */ `
  let inputWord = sourceValuesOffset + index * ${wordCount}u;
  let outputWord = publishedValuesOffset + index * ${wordCount}u;
  var code = ${rowStatus.absent}u;
  if (index < control[controlOffset + LIVE_GROUP_COUNT]
      ${geometryMask ? '&& geometryMask[geometryMaskOffset + index] != 0u' : ''}) {
    if (${invalidValueChecks.join(' ||\n        ')}) {
      code = ${rowStatus.invalid}u;
    } else if (personCounts[personCountsOffset + index] < control[controlOffset + MINIMUM_PERSON_COUNT]) {
      code = ${rowStatus.suppressed}u;
    } else {
      code = ${rowStatus.published}u;
    }
  }
  let published = code == ${rowStatus.published}u;
  publishedValues[outputWord] = select(0u, sourceValues[inputWord], published);
  ${
    wordCount === 2
      ? 'publishedValues[outputWord + 1u] = select(0u, sourceValues[inputWord + 1u], published);'
      : ''
  }
  validity[validityOffset + index] = u32(published);
  publicationStatus[publicationStatusOffset + index] = code;`
  });
}
