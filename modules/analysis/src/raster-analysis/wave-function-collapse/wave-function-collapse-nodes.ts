// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding,
  type WGSLDispatchGate
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUWaveFunctionCollapsePropagationOutput} from './gpu-wave-function-collapse-propagation';
import type {GPUWaveFunctionCollapseOutput} from './gpu-wave-function-collapse';
import type {WaveFunctionCollapseGrid} from './wave-function-collapse-configuration';
import {
  getWaveCollapseAdvanceBody,
  getWaveCollapseAdvanceDeclarations,
  getWaveCollapseInitialDomainDeclarations,
  getWaveCollapsePropagationBody,
  getWaveCollapsePropagationDeclarations,
  WAVE_COLLAPSE_RUN_STATE_LENGTH,
  WAVE_COLLAPSE_STATE_DECLARATIONS,
  WAVE_COLLAPSE_SUMMARY_DECLARATIONS,
  WAVE_COLLAPSE_TIE_BODY
} from './wave-function-collapse-kernels';

export type WaveFunctionCollapseNodeProps = WaveFunctionCollapseGrid &
  (
    | {mode: 'propagate'; output: GPUWaveFunctionCollapsePropagationOutput}
    | {mode: 'collapse'; maximumRestarts: number; output: GPUWaveFunctionCollapseOutput}
  );

// GPUReduction's public contract specifies one workgroup per 256 input rows and a final pass.
// The grid cap (256² cells) limits the packed uint32 input to at most two reduction levels.
const REDUCTION_WORKGROUP_SIZE = 256;
const DISPATCH_WORDS = 3;
const ROUND_DISPATCH_SLOTS = 3;
export const ROUND_DISPATCH_WORDS = ROUND_DISPATCH_SLOTS * DISPATCH_WORDS;

export function getWaveFunctionCollapseNodeCount(
  cellCount: number,
  maximumIterations: number,
  mode: WaveFunctionCollapseNodeProps['mode']
): number {
  const reductionNodeCount = cellCount > REDUCTION_WORKGROUP_SIZE ? 3 : 2;
  const roundNodeCount = mode === 'collapse' ? 3 + 2 * reductionNodeCount : 2 + reductionNodeCount;
  return 4 + maximumIterations * roundNodeCount;
}

function getWaveFunctionCollapseMinimumNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GraphDataView<'uint32'>,
  output: GraphDataView<'uint32'>,
  gate: WGSLDispatchGate<Parameters>,
  firstSlot: number
): GPUCommandNode<Parameters>[] {
  return new GPUReduction({id, input, output, operation: 'min'})
    .getCommandNodes(graph)
    .map((node, level) => {
      validateRequirement(
        id,
        node.type === 'compute',
        'each GPUReduction level must be one compute node'
      );
      // Each reduction level records one dispatch. Preserve the published node metadata while
      // replacing its execution with a GPU-written indirect dispatch of the same dimensions.
      const {condition, extraResources} = gate.getGate(firstSlot + (level === 0 ? 1 : 2));
      return {...node, condition, resources: [...(node.resources ?? []), ...extraResources]};
    });
}

export function getWaveFunctionCollapseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: WaveFunctionCollapseNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, width, height, tileCount, maximumIterations, initialDomains, parameters} = props;
  const collapse = props.mode === 'collapse';
  const operation = collapse ? 'GPUWaveFunctionCollapse' : 'GPUWaveFunctionCollapsePropagation';
  const cellCount = width * height;
  const propagationWorkgroupSize = getAutomaticWGSLKernelWorkgroupSize(cellCount);
  // Preflight guarantees the same one-dimensional geometry as the gated kernels and reduction.
  // All later reduction levels and scalar advance use one workgroup per dispatch.
  const roundWorkgroups = [
    Math.ceil(cellCount / propagationWorkgroupSize),
    Math.ceil(cellCount / REDUCTION_WORKGROUP_SIZE),
    1
  ];
  if (maximumIterations > 0) {
    const workgroupSizeLimit = Math.min(
      graph.device.limits.maxComputeWorkgroupSizeX,
      graph.device.limits.maxComputeInvocationsPerWorkgroup
    );
    validateRequirement(
      id,
      workgroupSizeLimit >= REDUCTION_WORKGROUP_SIZE,
      `device compute workgroup size must support ${REDUCTION_WORKGROUP_SIZE} invocations for the reduction (limit ${workgroupSizeLimit})`
    );
    const requiredWorkgroups = Math.max(...roundWorkgroups);
    const workgroupCountLimit = graph.device.limits.maxComputeWorkgroupsPerDimension;
    validateRequirement(
      id,
      workgroupCountLimit >= requiredWorkgroups,
      `device compute workgroups per dimension must be at least ${requiredWorkgroups} for grid cell count (limit ${workgroupCountLimit})`
    );
  }

  const recordsPerTable = Math.max(1, Math.ceil(maximumIterations / 2));
  const roundShapes = [[cellCount], [cellCount, REDUCTION_WORKGROUP_SIZE], [1]] as const;
  const shapes = Array.from({length: recordsPerTable}, () => roundShapes).flat();
  const firstGate = createWGSLDispatchGate<Parameters>(graph, {
    id: `${id}-first-dispatch`,
    operation,
    shapes
  });
  const secondGate = createWGSLDispatchGate<Parameters>(graph, {
    id: `${id}-second-dispatch`,
    operation,
    shapes
  });
  // Each round consumes its own record and can arm only its successor. Alternating physical
  // tables keeps the current indirect argument separate from the writable next argument.
  const initializeGates = roundWorkgroups
    .map((groups, slot) => {
      const offset = slot * DISPATCH_WORDS;
      const firstGroups = maximumIterations > 0 ? groups : 0;
      return /* wgsl */ `
firstDispatch[firstDispatchOffset + recordBase + ${offset}u] = select(0u, ${firstGroups}u, index == 0u);
firstDispatch[firstDispatchOffset + recordBase + ${offset + 1}u] = 1u;
firstDispatch[firstDispatchOffset + recordBase + ${offset + 2}u] = 1u;
secondDispatch[secondDispatchOffset + recordBase + ${offset}u] = 0u;
secondDispatch[secondDispatchOffset + recordBase + ${offset + 1}u] = 1u;
secondDispatch[secondDispatchOffset + recordBase + ${offset + 2}u] = 1u;`;
    })
    .join('\n');
  const armNext = roundWorkgroups
    .map(
      (groups, slot) =>
        `dispatch[dispatchOffset + NEXT_ROUND_WORD_OFFSET + ${slot * DISPATCH_WORDS}u] = ${groups}u;`
    )
    .join('\n  ');
  const firstDomains = createTransientView(graph, `${id}-first-domains`, 'uint32', cellCount);
  const secondDomains = createTransientView(graph, `${id}-second-domains`, 'uint32', cellCount);
  const cellKeys = createTransientView(graph, `${id}-cell-keys`, 'uint32', cellCount);
  const minimumKey = createTransientView(graph, `${id}-minimum-key`, 'uint32', 1);
  const tieKeys = collapse
    ? createTransientView(graph, `${id}-tie-keys`, 'uint32', cellCount)
    : undefined;
  const minimumTieKey = collapse
    ? createTransientView(graph, `${id}-minimum-tie-key`, 'uint32', 1)
    : undefined;
  const runState = createTransientView(
    graph,
    `${id}-run-state`,
    'uint32',
    WAVE_COLLAPSE_RUN_STATE_LENGTH
  );
  const initialBindings = initialDomains
    ? [getWGSLKernelBinding('initialDomains', initialDomains)]
    : [];
  const runStateRead = getWGSLKernelBinding('runState', runState);
  const runStateWrite = getWGSLKernelBinding('runState', runState, 'read_write');
  const parametersRead = getWGSLKernelBinding('parameters', parameters);
  const summaryRead = getWGSLKernelBinding('minimumKey', minimumKey);
  const tieKeysWrite = tieKeys ? [getWGSLKernelBinding('tieKeys', tieKeys, 'read_write')] : [];

  const nodes = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-initialize-run`,
      operation,
      invocationCount: recordsPerTable,
      bindings: [
        runStateWrite,
        getWGSLKernelBinding('firstDispatch', firstGate.view, 'read_write'),
        getWGSLKernelBinding('secondDispatch', secondGate.view, 'read_write')
      ],
      declarations: WAVE_COLLAPSE_STATE_DECLARATIONS,
      body: /* wgsl */ `
let recordBase = index * ${ROUND_DISPATCH_WORDS}u;
${initializeGates}
if (index == 0u) {
  runState[runStateOffset + ITERATION_COUNT] = 0u;
  runState[runStateOffset + RESTART_COUNT] = 0u;
  runState[runStateOffset + RESET_DOMAINS] = 0u;
  runState[runStateOffset + OBSERVED_CELL] = MISSING_TILE;
  runState[runStateOffset + OBSERVED_MASK] = 0u;
  runState[runStateOffset + COMPLETE] = 0u;
  runState[runStateOffset + CONTRADICTION] = 0u;
  runState[runStateOffset + ITERATION_LIMIT_REACHED] = ${Number(maximumIterations === 0)}u;
}
`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-initialize-domains`,
      operation,
      invocationCount: cellCount,
      bindings: [
        ...initialBindings,
        getWGSLKernelBinding('firstDomains', firstDomains, 'read_write'),
        getWGSLKernelBinding('secondDomains', secondDomains, 'read_write')
      ],
      declarations: getWaveCollapseInitialDomainDeclarations(tileCount, Boolean(initialDomains)),
      body: /* wgsl */ `
let domain = getInitialDomain(index);
firstDomains[firstDomainsOffset + index] = domain;
secondDomains[secondDomainsOffset + index] = domain;
`
    })
  ];

  const propagationDeclarations = getWaveCollapsePropagationDeclarations(
    width,
    height,
    tileCount,
    Boolean(initialDomains),
    collapse
  );
  const propagationBody = getWaveCollapsePropagationBody(collapse);
  const advanceDeclarations = getWaveCollapseAdvanceDeclarations(collapse, armNext);
  const advanceBody = getWaveCollapseAdvanceBody(collapse);
  for (let round = 0; round < maximumIterations; round++) {
    const even = round % 2 === 0;
    const [source, destination] = even
      ? [firstDomains, secondDomains]
      : [secondDomains, firstDomains];
    const [currentGate, nextGate] = even ? [firstGate, secondGate] : [secondGate, firstGate];
    const firstSlot = Math.floor(round / 2) * ROUND_DISPATCH_SLOTS;
    const hasNext = round + 1 < maximumIterations;
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-propagate-${round}`,
        operation,
        invocationCount: cellCount,
        ...currentGate.getGate(firstSlot),
        bindings: [
          parametersRead,
          ...(collapse ? [runStateRead, ...initialBindings] : []),
          getWGSLKernelBinding('sourceDomains', source),
          getWGSLKernelBinding('destinationDomains', destination, 'read_write'),
          getWGSLKernelBinding('cellKeys', cellKeys, 'read_write'),
          ...tieKeysWrite
        ],
        declarations: propagationDeclarations,
        body: propagationBody
      }),
      ...getWaveFunctionCollapseMinimumNodes(
        graph,
        `${id}-minimum-${round}`,
        cellKeys,
        minimumKey,
        currentGate,
        firstSlot
      )
    );
    if (tieKeys && minimumTieKey) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-resolve-tie-${round}`,
          operation,
          invocationCount: cellCount,
          ...currentGate.getGate(firstSlot),
          bindings: [summaryRead, getWGSLKernelBinding('cellKeys', cellKeys), ...tieKeysWrite],
          declarations: WAVE_COLLAPSE_STATE_DECLARATIONS + WAVE_COLLAPSE_SUMMARY_DECLARATIONS,
          body: WAVE_COLLAPSE_TIE_BODY
        }),
        ...getWaveFunctionCollapseMinimumNodes(
          graph,
          `${id}-minimum-tie-${round}`,
          tieKeys,
          minimumTieKey,
          currentGate,
          firstSlot
        )
      );
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-advance-${round}`,
        operation,
        invocationCount: 1,
        ...currentGate.getGate(firstSlot + 2),
        bindings: [
          runStateWrite,
          summaryRead,
          nextGate.binding,
          ...(minimumTieKey
            ? [
                parametersRead,
                getWGSLKernelBinding('minimumTieKey', minimumTieKey),
                getWGSLKernelBinding('revisedDomains', destination)
              ]
            : [])
        ],
        declarations: advanceDeclarations,
        constants: {
          HAS_NEXT_ROUND: Number(hasNext),
          NEXT_ROUND_WORD_OFFSET: hasNext ? Math.floor((round + 1) / 2) * ROUND_DISPATCH_WORDS : 0,
          ...(props.mode === 'collapse' ? {MAXIMUM_RESTARTS: props.maximumRestarts} : {})
        },
        body: advanceBody
      })
    );
  }

  const {status} = props.output;
  const publication =
    props.mode === 'collapse'
      ? {
          name: 'tiles',
          view: props.output.tileIds,
          value: 'select(MISSING_TILE, firstTrailingBit(domain), countOneBits(domain) == 1u)'
        }
      : {name: 'domains', view: props.output.domains, value: 'domain'};
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-${publication.name}`,
      operation,
      invocationCount: cellCount,
      bindings: [
        runStateRead,
        getWGSLKernelBinding('firstDomains', firstDomains),
        getWGSLKernelBinding('secondDomains', secondDomains),
        getWGSLKernelBinding('resultValues', publication.view, 'read_write')
      ],
      declarations: WAVE_COLLAPSE_STATE_DECLARATIONS,
      body: /* wgsl */ `
var domain = firstDomains[firstDomainsOffset + index];
if ((runState[runStateOffset + ITERATION_COUNT] & 1u) != 0u) {
  domain = secondDomains[secondDomainsOffset + index];
}
resultValues[resultValuesOffset + index] = ${publication.value};
`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-status`,
      operation,
      invocationCount: 1,
      bindings: [
        runStateRead,
        ...Object.entries(status).map(([name, view]) =>
          getWGSLKernelBinding(name, view, 'read_write')
        )
      ],
      declarations: WAVE_COLLAPSE_STATE_DECLARATIONS,
      body: /* wgsl */ `
let finished = runState[runStateOffset + COMPLETE];
complete[completeOffset] = finished;
converged[convergedOffset] = finished;
contradiction[contradictionOffset] = runState[runStateOffset + CONTRADICTION];
iterationCount[iterationCountOffset] = runState[runStateOffset + ITERATION_COUNT];
iterationLimitReached[iterationLimitReachedOffset] = runState[runStateOffset + ITERATION_LIMIT_REACHED];
${collapse ? 'restartCount[restartCountOffset] = runState[runStateOffset + RESTART_COUNT];' : ''}
`
    })
  );
  return nodes;
}
