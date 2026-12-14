// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateGraphViewsBelongToGraph} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createPointCloudGridIndex,
  validatePointCloudGridIndexBindings
} from '../pointcloud-grid-index';
import {
  getPointCloudICPCorrespondenceSource,
  POINT_CLOUD_ICP_CORRESPONDENCE_WGSL
} from '../pointcloud-icp-correspondence-wgsl';
import {POINT_CLOUD_ICP_MERGE_BLOCK_COUNT} from '../pointcloud-icp-reduction';
import {
  getPointCloudKernelDeclarations,
  getPointCloudKernelNodes,
  validatePointCloudScratchBindings,
  type PointCloudKernelProps
} from '../pointcloud-kernel-nodes';
import type {GPUPointCloudICPProps} from '../gpu-pointcloud-icp';
import {
  GENERALIZED_ICP_COVARIANCE_WORDS,
  GENERALIZED_ICP_COVARIANCE_WGSL,
  GENERALIZED_ICP_MOMENT_WORDS,
  GENERALIZED_ICP_PAIR_WORDS,
  GENERALIZED_ICP_SOLVE_WGSL,
  GENERALIZED_ICP_VALIDATE_COVARIANCE_BODY,
  getGeneralizedICPMergeBody,
  getGeneralizedICPMomentsBody,
  getGeneralizedICPPairBody,
  getGeneralizedICPSolveBody
} from './generalized-icp-kernels';

// Rigid pose (16), status code, last count and residual, completed history row count.
const GENERALIZED_ICP_STATE_WORDS = 20;
const LOAD_TRANSFORM = /* wgsl */ `
let rotation = mat3x3f(
  vec3f(readState(0u), readState(1u), readState(2u)),
  vec3f(readState(4u), readState(5u), readState(6u)),
  vec3f(readState(8u), readState(9u), readState(10u))
);
let translation = vec3f(readState(12u), readState(13u), readState(14u));
`;

type GeneralizedICPStatus = {
  converged: number;
  iterationLimit: number;
  insufficientMatches: number;
  degenerate: number;
  invalidCovariance: number;
};

type GeneralizedICPProps = Pick<
  GPUPointCloudICPProps,
  | 'source'
  | 'target'
  | 'parameters'
  | 'targetGrid'
  | 'maximumDistance'
  | 'robust'
  | 'translationTolerance'
  | 'rotationTolerance'
  | 'output'
> & {
  sourceCovariance: GraphDataView<'float32'>;
  targetCovariance: GraphDataView<'float32'>;
};

function getGeneralizedICPWeightSource(props: GeneralizedICPProps): string {
  const {robust, parameters} = props;
  switch (robust?.method) {
    case 'huber': {
      const scale = parameters ? 'readParameters(2u)' : getWGSLFloatLiteral(robust.scale);
      return `
let robustScale = ${scale};
if (!(robustScale > 0.0) || !isFiniteValue(robustScale)) { return; }
let distance = sqrt(distanceSquared);
var weight = 1.0;
if (distance > robustScale) { weight = robustScale / distance; }
`;
    }
    case 'tukey': {
      const square = parameters ? 'readParameters(3u)' : getWGSLFloatLiteral(robust.scale ** 2);
      return `
let robustSquare = ${square};
if (!(distanceSquared < robustSquare) || !isFiniteValue(robustSquare)) { return; }
let remaining = 1.0 - distanceSquared / robustSquare;
let weight = remaining * remaining;
`;
    }
    default:
      return 'let weight = 1.0;';
  }
}

/** Iterative GICP round graph with a canonical pose and GPU-gated row work. */
export function getGeneralizedICPCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GeneralizedICPProps,
  maximumIterations: number,
  initial: readonly number[],
  code: GeneralizedICPStatus
): GPUCommandNode<Parameters>[] {
  const {
    source,
    target,
    sourceCovariance,
    targetCovariance,
    parameters,
    targetGrid,
    output: {transform, history, inlierMask, status}
  } = props;
  const approximation = props.output.globalAlignment?.status.approximation;
  const blockCount = Math.ceil(source.length / POINT_CLOUD_ICP_MERGE_BLOCK_COUNT);
  const hasPairs = source.length > 0 && target.length > 0;
  validateGraphViewsBelongToGraph(id, graph, [
    source,
    target,
    sourceCovariance,
    targetCovariance,
    parameters,
    transform,
    history,
    inlierMask,
    status,
    approximation
  ]);
  // An empty view can end exactly at its buffer boundary. Only bound views need a backing row.
  validateGraphChunkBindingRanges(graph, id, {
    ...(hasPairs ? {source, target} : {}),
    sourceCovariance: sourceCovariance.length ? sourceCovariance : undefined,
    targetCovariance: targetCovariance.length ? targetCovariance : undefined,
    parameters,
    transform,
    history,
    inlierMask: source.length ? inlierMask : undefined,
    status,
    approximation
  });
  const levelCounts = [blockCount];
  while (levelCounts.at(-1)! > 1) {
    levelCounts.push(Math.ceil(levelCounts.at(-1)! / POINT_CLOUD_ICP_MERGE_BLOCK_COUNT));
  }
  validatePointCloudScratchBindings(graph, id, {
    'generalized ICP state': GENERALIZED_ICP_STATE_WORDS * 4,
    'generalized ICP covariance validation flag': 4,
    ...(hasPairs && {
      'generalized ICP matches': source.length * 4,
      'generalized ICP whitened pairs': source.length * GENERALIZED_ICP_PAIR_WORDS * 4,
      'generalized ICP block moments': blockCount * GENERALIZED_ICP_MOMENT_WORDS * 4,
      'generalized ICP indirect dispatch slots': (2 + levelCounts.length) * 12
    })
  });
  if (hasPairs && targetGrid) {
    validatePointCloudGridIndexBindings(graph, id, target, targetGrid.dimensions);
  }

  const state = createTransientView(
    graph,
    `${id}-generalized-state`,
    'float32',
    GENERALIZED_ICP_STATE_WORDS
  );
  const invalidCovariance = createTransientView(graph, `${id}-invalid-covariance`, 'uint32', 1);
  const parameterInput: Record<string, GraphDataView<'float32'>> = parameters ? {parameters} : {};
  const nodes = getPointCloudKernelNodes(graph, {
    id: `${id}-generalized-initialize`,
    length: 1,
    inputs: parameterInput,
    outputs: {state, invalidCovariance},
    body: `
${
  parameters
    ? 'for (var entry = 0u; entry < 16u; entry++) { writeState(entry, readParameters(entry + 6u)); }'
    : initial
        .map((value, index) => `writeState(${index}u, ${getWGSLFloatLiteral(value)});`)
        .join('\n')
}
writeState(16u, ${hasPairs ? code.iterationLimit : code.insufficientMatches}.0);
writeState(17u, 0.0);
writeState(18u, 0.0);
writeState(19u, 0.0);
writeInvalidCovariance(0u, 0u);`
  });
  for (const [cloud, covarianceWords] of [
    ['source', sourceCovariance],
    ['target', targetCovariance]
  ] as const) {
    if (!covarianceWords.length) continue;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-check-${cloud}-covariance`,
        operation: 'GPUPointCloud',
        invocationCount: covarianceWords.length / GENERALIZED_ICP_COVARIANCE_WORDS,
        bindings: [
          {name: 'covarianceWords', view: covarianceWords, type: 'f32', access: 'read'},
          {
            name: 'invalidCovariance',
            view: invalidCovariance,
            type: 'atomic<u32>',
            access: 'read_write'
          }
        ],
        declarations: GENERALIZED_ICP_COVARIANCE_WGSL,
        body: GENERALIZED_ICP_VALIDATE_COVARIANCE_BODY
      })
    );
  }
  nodes.push(
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-generalized-covariance-status`,
      length: 1,
      inputs: {invalidCovariance},
      outputs: {state},
      body: `if (readInvalidCovariance(0u) != 0u) { writeState(16u, ${code.invalidCovariance}.0); }`
    })
  );

  if (hasPairs) {
    const indexed = targetGrid
      ? createPointCloudGridIndex(
          graph,
          `${id}-target-index`,
          target,
          targetGrid,
          false,
          'north',
          undefined,
          true
        )
      : undefined;
    if (indexed) nodes.push(...indexed.nodes);
    const matchIds = createTransientView(
      graph,
      `${id}-generalized-matches`,
      'uint32',
      source.length
    );
    const pairs = createTransientView(
      graph,
      `${id}-generalized-pairs`,
      'float32',
      source.length * GENERALIZED_ICP_PAIR_WORDS
    );
    const levels = levelCounts.map((count, level) =>
      createTransientView(
        graph,
        `${id}-generalized-moment-level-${level}`,
        'float32',
        count * GENERALIZED_ICP_MOMENT_WORDS
      )
    );
    const maximumDistance = parameters
      ? 'readParameters(0u)'
      : getWGSLFloatLiteral(props.maximumDistance);
    const maximumDistanceSquared = parameters
      ? 'readParameters(1u)'
      : getWGSLFloatLiteral(props.maximumDistance ** 2);
    const search = getPointCloudICPCorrespondenceSource(
      LOAD_TRANSFORM,
      maximumDistance,
      maximumDistanceSquared,
      target.length,
      targetGrid,
      indexed
    );
    const pairBody = getGeneralizedICPPairBody(
      LOAD_TRANSFORM,
      getGeneralizedICPWeightSource(props)
    );
    const gate = createWGSLDispatchGate(graph, {
      id: `${id}-generalized-dispatch`,
      operation: 'GPUPointCloud',
      shapes: [[source.length], ...levelCounts.map(count => [count] as const), [1]]
    });
    const getRoundNode = (kernelProps: PointCloudKernelProps, slot?: number) => {
      const inputs = Object.entries(kernelProps.inputs);
      const bindings: WGSLKernelBinding[] = [...inputs, ...Object.entries(kernelProps.outputs)].map(
        ([name, view], index) => ({
          name,
          view,
          type: view.format === 'uint32' ? 'u32' : 'f32',
          access: index < inputs.length ? 'read' : 'read_write'
        })
      );
      return createWGSLKernelNode(graph, {
        id: kernelProps.id,
        operation: 'GPUPointCloud',
        invocationCount: kernelProps.length,
        bindings,
        declarations:
          getPointCloudKernelDeclarations(kernelProps) + (kernelProps.declarations ?? ''),
        body: kernelProps.body,
        ...(slot === undefined ? {} : gate.getGate(slot))
      });
    };
    const getPairNodes = (round: string, gateSlot?: number) => [
      getRoundNode(
        {
          id: `${id}-generalized-match-${round}`,
          length: source.length,
          inputs: {
            source,
            ...parameterInput,
            targetPositions: target,
            state,
            ...(indexed ? {sortedIndices: indexed.sortedIndices, offsets: indexed.offsets} : {})
          },
          outputs: {matchIds},
          declarations: POINT_CLOUD_ICP_CORRESPONDENCE_WGSL + (indexed?.declarations ?? ''),
          body: `
if (readState(16u) == ${code.invalidCovariance}.0) { writeMatchIds(index, 0xffffffffu); return; }
${search}writeMatchIds(index, nearestId);`
        },
        gateSlot
      ),
      getRoundNode(
        {
          id: `${id}-generalized-pair-${round}`,
          length: source.length,
          inputs: {
            source,
            targetPositions: target,
            matchIds,
            state,
            sourceCovariance,
            targetCovariance,
            ...parameterInput
          },
          outputs: {pairs},
          declarations: GENERALIZED_ICP_COVARIANCE_WGSL,
          body: pairBody
        },
        gateSlot
      )
    ];
    const solveBody = getGeneralizedICPSolveBody(
      LOAD_TRANSFORM,
      maximumDistance,
      parameters ? 'readParameters(4u)' : getWGSLFloatLiteral(props.translationTolerance ?? 1e-5),
      parameters ? 'readParameters(5u)' : getWGSLFloatLiteral(props.rotationTolerance ?? 1e-5),
      code
    );
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      nodes.push(
        ...getPointCloudKernelNodes(graph, {
          id: `${id}-generalized-gate-${iteration}`,
          length: 1,
          inputs: {state},
          outputs: {dispatch: gate.view},
          body: `${gate.armWGSL}
if (readState(16u) != ${code.iterationLimit}.0) { ${gate.disarmWGSL} }`
        }),
        ...getPairNodes(String(iteration), 0),
        getRoundNode(
          {
            id: `${id}-generalized-moments-${iteration}`,
            length: blockCount,
            inputs: {pairs},
            outputs: {moments: levels[0]},
            body: getGeneralizedICPMomentsBody(source.length)
          },
          1
        )
      );
      for (let level = 1; level < levels.length; level++) {
        nodes.push(
          getRoundNode(
            {
              id: `${id}-generalized-merge-${iteration}-${level}`,
              length: levelCounts[level],
              inputs: {partials: levels[level - 1]},
              outputs: {moments: levels[level]},
              body: getGeneralizedICPMergeBody(levelCounts[level - 1])
            },
            level + 1
          )
        );
      }
      nodes.push(
        getRoundNode(
          {
            id: `${id}-generalized-solve-${iteration}`,
            length: 1,
            inputs: {moments: levels.at(-1)!, ...parameterInput},
            outputs: {state, history},
            declarations: GENERALIZED_ICP_SOLVE_WGSL,
            body: solveBody
          },
          levelCounts.length + 1
        )
      );
    }
    nodes.push(
      ...getPairNodes('final'),
      ...getPointCloudKernelNodes(graph, {
        id: `${id}-generalized-mask`,
        length: source.length,
        inputs: {pairs},
        outputs: {inlierMask},
        body: `writeInlierMask(index, u32(readPairs(index * ${GENERALIZED_ICP_PAIR_WORDS}u) > 0.0));`
      })
    );
  } else if (source.length) {
    nodes.push(
      ...getPointCloudKernelNodes(graph, {
        id: `${id}-generalized-empty-mask`,
        length: source.length,
        inputs: {},
        outputs: {inlierMask},
        body: 'writeInlierMask(index, 0u);'
      })
    );
  }
  nodes.push(
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-generalized-freeze-history`,
      length: maximumIterations,
      inputs: {state},
      outputs: {history},
      body: `if (index >= u32(readState(19u))) {
  writeHistory(index, vec3f(readState(17u), readState(18u), 0.0));
}`
    }),
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-generalized-publish`,
      length: 1,
      inputs: {state},
      outputs: {transform, status, ...(approximation ? {approximation} : {})},
      body: `
for (var entry = 0u; entry < 16u; entry++) { writeTransform(entry, readState(entry)); }
writeStatus(0u, u32(readState(16u)));
${approximation ? 'writeApproximation(0u, 0u);' : ''}`
    })
  );
  return nodes;
}
