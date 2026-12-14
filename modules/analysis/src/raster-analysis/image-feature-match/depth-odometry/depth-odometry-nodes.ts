// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DEPTH_ODOMETRY_DRIFT_BODY,
  DEPTH_ODOMETRY_DRIFT_DECLARATIONS,
  DEPTH_ODOMETRY_FIT_BODY,
  DEPTH_ODOMETRY_FIT_DECLARATIONS,
  DEPTH_ODOMETRY_LIFT_DECLARATIONS,
  DEPTH_ODOMETRY_MOMENT_WRITE,
  DEPTH_ODOMETRY_RELATIVE_BODY,
  DEPTH_ODOMETRY_RELATIVE_DECLARATIONS,
  getDepthOdometryLeafBody,
  getDepthOdometryLeafDeclarations,
  getDepthOdometryLiftBody,
  getDepthOdometryMergeBody,
  getDepthOdometryMomentReadSource,
  getDepthOdometryPathBody,
  getDepthOdometryPathDeclarations
} from './depth-odometry-kernels';
import {DEPTH_ODOMETRY_FIT_LENGTH, DEPTH_ODOMETRY_MOMENT_LENGTH} from './depth-odometry-parameters';
import type {DepthOdometryPlan} from './gpu-depth-odometry';

const binding = getWGSLKernelBinding;

export function createDepthOdometryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: DepthOdometryPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    first,
    second,
    leftRows,
    rightRows,
    matchEvidence,
    previousPose,
    knownPose,
    parameters,
    levelRows,
    output
  } = plan;
  const nodes: GPUCommandNode<Parameters>[] = [];
  function kernel(
    name: string,
    description: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...description,
        id: `${id}-${name}`,
        operation: 'GPUDepthOdometry'
      })
    );
  }
  const matchCapacity = levelRows[0];
  const matchHeader = createTransientView(graph, `${id}-match-header`, 'uint32', 2);
  const firstLifted = createTransientView(
    graph,
    `${id}-first-lifted`,
    'float32',
    matchCapacity * 4
  );
  const secondLifted = createTransientView(
    graph,
    `${id}-second-lifted`,
    'float32',
    matchCapacity * 4
  );
  const moments = levelRows.map((rowCount, level) =>
    createTransientView(
      graph,
      `${id}-moment-level-${level}`,
      'float32',
      rowCount * DEPTH_ODOMETRY_MOMENT_LENGTH
    )
  );
  const rootMoment = moments[moments.length - 1];
  const initialFit = createTransientView(
    graph,
    `${id}-initial-fit`,
    'float32',
    DEPTH_ODOMETRY_FIT_LENGTH
  );
  const refinedFit = createTransientView(
    graph,
    `${id}-refined-fit`,
    'float32',
    DEPTH_ODOMETRY_FIT_LENGTH
  );

  const optionalEvidence = [
    [
      'requiredCount',
      matchEvidence.requiredCount,
      'requiredCount[requiredCountOffset] != suppliedCount'
    ],
    ['overflow', matchEvidence.overflow, 'overflow[overflowOffset] != 0u'],
    ['complete', matchEvidence.complete, 'complete[completeOffset] == 0u'],
    [
      'candidateOverflow',
      matchEvidence.candidateOverflow,
      'candidateOverflow[candidateOverflowOffset] != 0u'
    ]
  ] as const;
  const headerBindings = [binding('matchCount', matchEvidence.count)];
  const loss = [`suppliedCount > ${matchCapacity}u`];
  for (const [name, view, expression] of optionalEvidence) {
    if (view !== undefined) {
      headerBindings.push(binding(name, view));
      loss.push(expression);
    }
  }
  kernel('check-match-count', {
    bindings: [...headerBindings, binding('matchHeader', matchHeader, 'read_write')],
    invocationCount: 1,
    body: `
let suppliedCount = matchCount[matchCountOffset];
let incomplete = ${loss.join(' || ')};
matchHeader[matchHeaderOffset] = select(suppliedCount, 0u, incomplete);
matchHeader[matchHeaderOffset + 1u] = select(0u, 1u, incomplete);
`
  });
  for (const [name, frame, points, lifted, intrinsicsOffset] of [
    ['first', first, leftRows, firstLifted, 0],
    ['second', second, rightRows, secondLifted, 4]
  ] as const) {
    kernel(`lift-${name}`, {
      bindings: [
        binding('matchHeader', matchHeader),
        binding('pointRows', points),
        binding('coordinates', frame.coordinates),
        binding('depthValues', frame.values),
        ...(frame.validity ? [binding('depthMask', frame.validity)] : []),
        binding('parameters', parameters),
        binding('lifted', lifted, 'read_write')
      ],
      invocationCount: matchCapacity,
      declarations: DEPTH_ODOMETRY_LIFT_DECLARATIONS,
      body: getDepthOdometryLiftBody(
        frame.width,
        frame.height,
        frame.pointCount,
        intrinsicsOffset,
        Boolean(frame.validity)
      )
    });
  }

  function reduceMoments(stage: string, fit?: GraphDataView<'float32'>): void {
    kernel(`${stage}-leaves`, {
      bindings: [
        binding('firstLifted', firstLifted),
        binding('secondLifted', secondLifted),
        ...(fit ? [binding('fit', fit), binding('parameters', parameters)] : []),
        binding('momentOutput', moments[0], 'read_write')
      ],
      invocationCount: matchCapacity,
      declarations: getDepthOdometryLeafDeclarations(Boolean(fit)),
      body: getDepthOdometryLeafBody(Boolean(fit))
    });
    for (let level = 1; level < moments.length; level++) {
      kernel(`${stage}-merge-${level}`, {
        bindings: [
          binding('momentInput', moments[level - 1]),
          binding('momentOutput', moments[level], 'read_write')
        ],
        invocationCount: levelRows[level],
        declarations: getDepthOdometryMomentReadSource('momentInput') + DEPTH_ODOMETRY_MOMENT_WRITE,
        body: getDepthOdometryMergeBody(levelRows[level - 1])
      });
    }
  }

  function solve(stage: string, fit: GraphDataView<'float32'>): void {
    kernel(`${stage}-fit`, {
      bindings: [binding('momentInput', rootMoment), binding('fit', fit, 'read_write')],
      invocationCount: 1,
      declarations: DEPTH_ODOMETRY_FIT_DECLARATIONS,
      body: DEPTH_ODOMETRY_FIT_BODY
    });
  }

  reduceMoments('initial');
  solve('initial', initialFit);
  reduceMoments('refinement', initialFit);
  solve('refinement', refinedFit);
  reduceMoments('final-support', refinedFit);
  kernel('publish-relative', {
    bindings: [
      binding('momentInput', rootMoment),
      binding('fit', refinedFit),
      binding('relativeTransform', output.relativeTransform, 'read_write'),
      binding('relativeValidity', output.validity, 'read_write'),
      binding('inlierCount', output.inlierCount, 'read_write')
    ],
    invocationCount: 1,
    declarations: DEPTH_ODOMETRY_RELATIVE_DECLARATIONS,
    body: DEPTH_ODOMETRY_RELATIVE_BODY
  });
  kernel('publish-path', {
    bindings: [
      binding('relativeTransform', output.relativeTransform),
      binding('relativeValidity', output.validity),
      ...(previousPose
        ? [
            binding('previousTransform', previousPose.transform),
            binding('previousValidity', previousPose.validity)
          ]
        : []),
      binding('pathTransform', output.path.transform, 'read_write'),
      binding('pathValidity', output.path.validity, 'read_write'),
      ...(output.drift ? [] : [binding('complete', output.status.complete, 'read_write')])
    ],
    invocationCount: 1,
    declarations: getDepthOdometryPathDeclarations(Boolean(previousPose)),
    body: getDepthOdometryPathBody(Boolean(previousPose), Boolean(output.drift))
  });
  if (knownPose && output.drift) {
    kernel('publish-drift', {
      bindings: [
        binding('pathTransform', output.path.transform),
        binding('pathValidity', output.path.validity),
        binding('knownTransform', knownPose),
        binding('driftValues', output.drift.values, 'read_write'),
        binding('driftValidity', output.drift.validity, 'read_write'),
        binding('complete', output.status.complete, 'read_write')
      ],
      invocationCount: 1,
      declarations: DEPTH_ODOMETRY_DRIFT_DECLARATIONS,
      body: DEPTH_ODOMETRY_DRIFT_BODY
    });
  }
  kernel('publish-diagnostics', {
    bindings: [
      binding('matchHeader', matchHeader),
      binding('initialFit', initialFit),
      binding('relativeValidity', output.validity),
      binding('invalidCount', output.status.invalidCount, 'read_write'),
      binding('inputIncomplete', output.status.inputIncomplete, 'read_write'),
      binding('approximation', output.status.approximation, 'read_write')
    ],
    invocationCount: 1,
    body: `
invalidCount[invalidCountOffset] = matchHeader[matchHeaderOffset] - u32(initialFit[initialFitOffset + 13u]);
inputIncomplete[inputIncompleteOffset] = matchHeader[matchHeaderOffset + 1u];
approximation[approximationOffset] = relativeValidity[relativeValidityOffset];
`
  });
  return nodes;
}
