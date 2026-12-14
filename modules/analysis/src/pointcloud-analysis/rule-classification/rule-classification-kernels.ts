// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_STATUS as PLANE_STATUS
} from '../plane-segmentation/index';
import type {RuleClassificationBindings} from './gpu-pointcloud-rule-classification';
import {
  GPU_POINT_CLOUD_RULE_CLASS as CLASS,
  RULE_CLASSIFICATION_MAXIMUM_RETURN_NUMBER,
  RULE_CLASSIFICATION_PARAMETER_FIELDS,
  RULE_CLASSIFICATION_PLANE_CONTROL_WORD_COUNT
} from './rule-classification-parameters';

const OPERATION = 'GPUPointCloudRuleClassification';

// Frame flags, first possible omitted row, and omitted count precede the dense membership flags.
const STATUS_DECLARATIONS = /* wgsl */ `
const QUALIFIED_PLANE: u32 = 1u;
const INCOMPLETE_PLANE: u32 = 2u;
const INCOMPLETE_GROUND: u32 = 4u;
const INVALID_PARAMETERS: u32 = 8u;
const LIVE_PLANE: u32 = 16u;
const MALFORMED_PLANE: u32 = 32u;
// The WGSL test parser needs an explicit u32 cast when folding a bitwise constant.
const INCOMPLETE_INPUT: u32 = u32(INCOMPLETE_PLANE | INCOMPLETE_GROUND);
const TAIL_BEGIN_WORD: u32 = 1u;
const OMITTED_COUNT_WORD: u32 = 2u;
const MEMBERSHIP_BASE: u32 = ${RULE_CLASSIFICATION_PLANE_CONTROL_WORD_COUNT}u;
`;

const RULE_DECLARATIONS = /* wgsl */ `
const ADMITTED: u32 = 1u;
const USABLE_EVIDENCE: u32 = 2u;
const BUILDING_EVIDENCE: u32 = 4u;
const VEGETATION_EVIDENCE: u32 = 8u;
`;

const PARAMETER_READS = RULE_CLASSIFICATION_PARAMETER_FIELDS.map(
  (field, word) => `let ${field} = bitcast<f32>(thresholds[thresholdsOffset + ${word}u]);`
).join('\n');
const PARAMETER_WORD_CHECKS = RULE_CLASSIFICATION_PARAMETER_FIELDS.map(
  (_, word) => `!isSubnormalWord(thresholds[thresholdsOffset + ${word}u])`
).join(' && ');

const FLOAT_EVIDENCE_DECLARATIONS = /* wgsl */ `
fn isSubnormalWord(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude > 0u && magnitude < 0x00800000u;
}

fn inUnitInterval(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value <= 1.0;
}
`;

const PARAMETER_VALIDATION = /* wgsl */ `
fn isHeightThreshold(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0;
}

fn isReturnThreshold(value: f32) -> bool {
  return isFiniteValue(value) && value >= 1.0 &&
    value <= ${RULE_CLASSIFICATION_MAXIMUM_RETURN_NUMBER}.0 && value == floor(value);
}
`;

export function createRuleClassificationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  identifier: string,
  inputs: RuleClassificationBindings
): GPUCommandNode<Parameters>[] {
  const {returnNumber, mask, features, height, ground, plane, parameters, output} = inputs;
  const pointCount = returnNumber.length;
  const {status} = output;
  const makeScratch = (name: string, length: number) =>
    createContributorTransientView(graph, `${identifier}-internal-${name}`, 'uint32', length);
  const planeState = makeScratch(
    'plane-state',
    pointCount + RULE_CLASSIFICATION_PLANE_CONTROL_WORD_COUNT
  );
  const nodes: GPUCommandNode<Parameters>[] = [];
  const binding = getWGSLKernelBinding;
  const thresholds: WGSLKernelBinding = {...binding('thresholds', parameters), type: 'u32'};
  const addKernel = (name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    nodes.push(
      createWGSLKernelNode(graph, {
        ...props,
        id: `${identifier}-${name}`,
        operation: OPERATION,
        variant: name
      })
    );

  nodes.push(
    createFillNode(graph, {
      id: `${identifier}-clear-plane-state`,
      operation: OPERATION,
      view: planeState,
      type: 'u32',
      value: '0u'
    })
  );
  addKernel('check-evidence', {
    invocationCount: 1,
    bindings: [
      thresholds,
      binding('planeValidity', plane.validity),
      binding('planeCount', plane.status.count),
      binding('planeRequiredCount', plane.status.requiredCount),
      binding('planeOverflow', plane.status.overflow),
      binding('planeCode', plane.status.code),
      ...(ground.complete ? [binding('groundComplete', ground.complete)] : []),
      binding('planeState', planeState, 'read_write')
    ],
    declarations:
      IS_FINITE_VALUE_WGSL +
      STATUS_DECLARATIONS +
      FLOAT_EVIDENCE_DECLARATIONS +
      PARAMETER_VALIDATION,
    body: /* wgsl */ `
      ${PARAMETER_READS}
      let parametersValid = ${PARAMETER_WORD_CHECKS} && inUnitInterval(minimumBuildingPlanarity) &&
        isHeightThreshold(minimumBuildingHeight) &&
        isReturnThreshold(maximumBuildingReturnNumber) &&
        isFiniteValue(minimumPlaneSupport) && minimumPlaneSupport >= 3.0 &&
        minimumPlaneSupport <= ${GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS}.0 &&
        minimumPlaneSupport == floor(minimumPlaneSupport) &&
        inUnitInterval(maximumVegetationPlanarity) &&
        isHeightThreshold(minimumVegetationHeight) &&
        isReturnThreshold(minimumVegetationReturnNumber);
      let liveCount = planeCount[planeCountOffset];
      let requiredCount = planeRequiredCount[planeRequiredCountOffset];
      let overflow = planeOverflow[planeOverflowOffset];
      let outcome = planeCode[planeCodeOffset];
      let planeIsValid = planeValidity[planeValidityOffset];
      let fullPrefix = overflow == 0u && liveCount == requiredCount;
      let clippedPrefix = overflow == 1u && liveCount == ${plane.sourceRows.length}u &&
        requiredCount > liveCount;
      let emptyPlane = (outcome == ${PLANE_STATUS.degenerate}u ||
        outcome == ${PLANE_STATUS.insufficientSupport}u) && planeIsValid == 0u &&
        liveCount == 0u && fullPrefix;
      let usablePlane = outcome == ${PLANE_STATUS.valid}u && planeIsValid == 1u &&
        requiredCount >= 3u && requiredCount <= ${pointCount}u &&
        requiredCount <= ${GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS}u &&
        liveCount <= ${plane.sourceRows.length}u && (fullPrefix || clippedPrefix);
      var flags = select(INCOMPLETE_PLANE | MALFORMED_PLANE, 0u, emptyPlane || usablePlane);
      if (usablePlane) {
        flags |= select(0u, INCOMPLETE_PLANE, clippedPrefix);
        flags |= LIVE_PLANE;
        planeState[planeStateOffset + OMITTED_COUNT_WORD] = requiredCount - liveCount;
        if (parametersValid && f32(requiredCount) >= minimumPlaneSupport) {
          flags |= QUALIFIED_PLANE;
        }
      }
      flags |= select(INVALID_PARAMETERS, 0u, parametersValid);
      ${ground.complete ? 'flags |= select(INCOMPLETE_GROUND, 0u, groundComplete[groundCompleteOffset] == 1u);' : ''}
      planeState[planeStateOffset] = flags;
    `
  });

  if (pointCount > 0) {
    if (plane.sourceRows.length > 0) {
      addKernel('scatter-plane-membership', {
        invocationCount: plane.sourceRows.length,
        bindings: [
          binding('planeRows', plane.sourceRows),
          binding('planeCount', plane.status.count),
          binding('planeState', planeState, 'atomic')
        ],
        declarations: STATUS_DECLARATIONS,
        body: /* wgsl */ `
          let liveCount = planeCount[planeCountOffset];
          if (index >= liveCount ||
              (atomicLoad(&planeState[planeStateOffset]) & LIVE_PLANE) == 0u) {
            return;
          }
          let sourceRow = planeRows[planeRowsOffset + index];
          if (sourceRow >= ${pointCount}u ||
              (index > 0u && planeRows[planeRowsOffset + index - 1u] >= sourceRow)) {
            atomicOr(&planeState[planeStateOffset], INCOMPLETE_PLANE | MALFORMED_PLANE);
            return;
          }
          // Even malformed nonadjacent duplicate IDs cannot create a write race.
          atomicStore(&planeState[planeStateOffset + MEMBERSHIP_BASE + sourceRow], 1u);
          if (index + 1u == liveCount) {
            let firstOmittedRow = sourceRow + 1u;
            let omittedCount = atomicLoad(&planeState[planeStateOffset + OMITTED_COUNT_WORD]);
            if (omittedCount > ${pointCount}u - firstOmittedRow) {
              atomicOr(&planeState[planeStateOffset], INCOMPLETE_PLANE | MALFORMED_PLANE);
            }
            atomicStore(&planeState[planeStateOffset + TAIL_BEGIN_WORD], firstOmittedRow);
          }
        `
      });
    }
    const rowRules = makeScratch('row-rules', pointCount);
    const invalidFlags = makeScratch('invalid-flags', pointCount);
    addKernel('evaluate-non-ground-rules', {
      invocationCount: pointCount,
      bindings: [
        binding('returnNumbers', returnNumber),
        ...(mask ? [binding('sourceMask', mask)] : []),
        {...binding('shapes', features.shapes), type: 'u32'},
        binding('featureStatus', features.status),
        {...binding('heights', height.heights), type: 'u32'},
        binding('heightStatus', height.status),
        thresholds,
        binding('rowRules', rowRules, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL + RULE_DECLARATIONS + FLOAT_EVIDENCE_DECLARATIONS,
      body: /* wgsl */ `
        ${
          mask
            ? `if (sourceMask[sourceMaskOffset + index] == 0u) {
          rowRules[rowRulesOffset + index] = 0u;
          return;
        }`
            : ''
        }
        let planarityWord = shapes[shapesOffset + 3u * index + 1u];
        let heightWord = heights[heightsOffset + index];
        let planarity = bitcast<f32>(planarityWord);
        let relativeHeight = bitcast<f32>(heightWord);
        let returnNumber = returnNumbers[returnNumbersOffset + index];
        var flags = ADMITTED;
        if (featureStatus[featureStatusOffset + index] == 0u &&
            heightStatus[heightStatusOffset + index] == 0u &&
            !isSubnormalWord(planarityWord) && !isSubnormalWord(heightWord) &&
            inUnitInterval(planarity) && isFiniteValue(relativeHeight) &&
            returnNumber >= 1u && returnNumber <= ${RULE_CLASSIFICATION_MAXIMUM_RETURN_NUMBER}u) {
          ${PARAMETER_READS}
          flags |= USABLE_EVIDENCE;
          if (planarity >= minimumBuildingPlanarity && relativeHeight >= minimumBuildingHeight &&
              f32(returnNumber) <= maximumBuildingReturnNumber) {
            flags |= BUILDING_EVIDENCE;
          }
          if (planarity <= maximumVegetationPlanarity && relativeHeight >= minimumVegetationHeight &&
              f32(returnNumber) >= minimumVegetationReturnNumber) {
            flags |= VEGETATION_EVIDENCE;
          }
        }
        rowRules[rowRulesOffset + index] = flags;
      `
    });
    addKernel('publish-classifications', {
      invocationCount: pointCount,
      bindings: [
        binding('rowRules', rowRules),
        binding('groundMask', ground.groundMask),
        binding('groundEvidence', ground.evidence),
        binding('planeState', planeState),
        binding('classOut', output.classifications, 'read_write'),
        binding('validityOut', output.validity, 'read_write'),
        binding('invalidFlags', invalidFlags, 'read_write')
      ],
      declarations: STATUS_DECLARATIONS + RULE_DECLARATIONS,
      body: /* wgsl */ `
        let frameFlags = planeState[planeStateOffset];
        let rules = rowRules[rowRulesOffset + index];
        let admitted = (rules & ADMITTED) != 0u;
        var label = ${CLASS.missing}u;
        if (admitted && (frameFlags & INCOMPLETE_GROUND) == 0u &&
            groundEvidence[groundEvidenceOffset + index] ${ground.kind === 'cloth' ? '!=' : '=='} 0u) {
          if (groundMask[groundMaskOffset + index] != 0u) {
            label = ${CLASS.ground}u;
          } else if ((frameFlags & INVALID_PARAMETERS) == 0u &&
                     (rules & USABLE_EVIDENCE) != 0u) {
            let buildingCandidate = (rules & BUILDING_EVIDENCE) != 0u;
            let qualifiedPlane = (frameFlags & QUALIFIED_PLANE) != 0u;
            let planeMember = planeState[planeStateOffset + MEMBERSHIP_BASE + index] != 0u;
            let malformedPlane = (frameFlags & MALFORMED_PLANE) != 0u;
            let firstOmittedRow = planeState[planeStateOffset + TAIL_BEGIN_WORD];
            let omittedCount = planeState[planeStateOffset + OMITTED_COUNT_WORD];
            let inOmittedRange = omittedCount != 0u && index >= firstOmittedRow;
            let allTailRowsAreMembers = omittedCount == ${pointCount}u - firstOmittedRow;
            let unresolved = buildingCandidate &&
              (malformedPlane || (qualifiedPlane && inOmittedRange && !allTailRowsAreMembers));
            if (!unresolved) {
              label = select(${CLASS.unknown}u, ${CLASS.vegetation}u, (rules & VEGETATION_EVIDENCE) != 0u);
              if (buildingCandidate && qualifiedPlane &&
                  (planeMember || (inOmittedRange && allTailRowsAreMembers))) {
                label = ${CLASS.building}u;
              }
            }
          }
        }
        let valid = label != ${CLASS.missing}u;
        classOut[classOutOffset + index] = label;
        validityOut[validityOutOffset + index] = u32(valid);
        invalidFlags[invalidFlagsOffset + index] = u32(admitted && !valid);
      `
    });
    nodes.push(
      ...new GPUReduction({
        id: `${identifier}-internal-count-invalid`,
        input: invalidFlags,
        output: status.invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  } else {
    nodes.push(
      createFillNode(graph, {
        id: `${identifier}-clear-invalid-count`,
        operation: OPERATION,
        view: status.invalidCount,
        type: 'u32',
        value: '0u'
      })
    );
  }

  addKernel('publish-status', {
    invocationCount: 1,
    bindings: [
      binding('planeState', planeState),
      binding('invalidCount', status.invalidCount),
      binding('inputIncompleteOut', status.inputIncomplete, 'read_write'),
      binding('completeOut', status.complete, 'read_write')
    ],
    declarations: STATUS_DECLARATIONS,
    body: /* wgsl */ `
      let flags = planeState[planeStateOffset];
      inputIncompleteOut[inputIncompleteOutOffset] = u32((flags & INCOMPLETE_INPUT) != 0u);
      completeOut[completeOutOffset] = u32(
        (flags & (INCOMPLETE_INPUT | INVALID_PARAMETERS)) == 0u && invalidCount[invalidCountOffset] == 0u
      );
    `
  });
  return nodes;
}
