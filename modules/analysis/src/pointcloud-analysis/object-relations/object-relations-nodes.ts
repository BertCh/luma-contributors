// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSegmentedSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUObjectRelationsProps} from './gpu-object-relations';
import {
  OBJECT_RELATIONS_BOX_WGSL,
  OBJECT_RELATIONS_CLASS_WGSL,
  OBJECT_RELATIONS_GEOMETRY_WGSL,
  OBJECT_RELATIONS_PARAMETERS_WGSL,
  OBJECT_RELATIONS_RAY_WGSL
} from './object-relations-kernels';
import {OBJECT_RELATIONS_MIXED_BOX_DISTANCE_WGSL} from './object-relations-mixed-box-distance';
import {
  GPU_OBJECT_RELATION_FLAGS,
  GPU_OBJECT_RELATIONS_MISSING_ROW
} from './object-relations-parameters';

/** Declares all-pairs geometry, visibility and two stable rankings. @internal */
export function getObjectRelationsNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  objectCount: number,
  {
    boxes,
    liveCount,
    inputComplete,
    output
  }: Pick<GPUObjectRelationsProps, 'boxes' | 'liveCount' | 'inputComplete' | 'output'>,
  perFrameParameters: GraphDataView<'float32'> | Float32Array
): GPUCommandNode<Parameters>[] {
  const {status, visibility, flags, distance, nearestRows} = output;
  const pairCount = objectCount ** 2;
  const internalId = `${id}-internal`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const atomic = (name: string, view: GraphDataView<'uint32'>) => read(name, view, 'atomic');
  const addKernel = (
    name: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(createWGSLKernelNode(graph, {...kernel, id: `${id}-${name}`, operation: id}));
  };
  const inputCompleteBindings = inputComplete ? [read('inputComplete', inputComplete)] : [];
  const liveCountBindings = liveCount ? [read('liveCount', liveCount)] : [];
  const upstreamComplete = inputComplete ? 'inputComplete[inputCompleteOffset] == 1u' : 'true';
  const statusOutputs = [
    write('complete', status.complete),
    write('invalidCount', status.invalidCount),
    write('unresolvedCount', status.unresolvedCount)
  ];
  if (objectCount === 0) {
    addKernel('empty', {
      invocationCount: 1,
      bindings: [...liveCountBindings, ...inputCompleteBindings, ...statusOutputs],
      body: /* wgsl */ `
        complete[completeOffset] = select(0u, 1u, ${upstreamComplete} && ${liveCount ? 'liveCount[liveCountOffset] == 0u' : 'true'});
        invalidCount[invalidCountOffset] = 0u;
        unresolvedCount[unresolvedCountOffset] = 0u;
      `
    });
    return nodes;
  }

  const packedSettings = allocateScratchResource(`${internalId}-parameters`, scratchId =>
    createSpatialStatisticsParameterNodes(graph, scratchId, perFrameParameters)
  );
  nodes.push(...packedSettings.nodes);
  const pairScratch = (name: string) =>
    createContributorTransientView(graph, `${internalId}-${name}`, 'uint32', pairCount);
  // The final two words record runtime parameter validity and the length of the live prefix.
  const occluded = createContributorTransientView(
    graph,
    `${internalId}-occluded`,
    'uint32',
    objectCount + 2
  );
  const distanceKeys = pairScratch('distance-keys');
  const rows = pairScratch('rows');
  const sortedDistanceKeys = pairScratch('sorted-distance-keys');
  const classKeys = pairScratch('class-keys');
  const sortedClassKeys = pairScratch('sorted-class-keys');
  const sortedClassRows = pairScratch('sorted-class-rows');
  const parameters = read('parameters', packedSettings.parameters);
  const boxBinding = read('boxes', boxes);
  const objectCountDeclaration = `const OBJECT_COUNT: u32 = ${objectCount}u;`;
  const geometryDeclarations = `${objectCountDeclaration}
    ${OBJECT_RELATIONS_PARAMETERS_WGSL}
    ${OBJECT_RELATIONS_BOX_WGSL}`;
  const unpackPair = /* wgsl */ `
    let subjectRow = index / OBJECT_COUNT;
    let referenceRow = index % OBJECT_COUNT;
    let settingsUsableIndex = occludedOffset + OBJECT_COUNT;
    let liveCountIndex = settingsUsableIndex + 1u;
  `;

  addKernel('initialize', {
    invocationCount: objectCount,
    bindings: [
      parameters,
      ...liveCountBindings,
      ...inputCompleteBindings,
      ...statusOutputs,
      write('occluded', occluded)
    ],
    declarations: `${objectCountDeclaration}\n${OBJECT_RELATIONS_PARAMETERS_WGSL}`,
    body: /* wgsl */ `
      occluded[occludedOffset + index] = 0u;
      if (index == 0u) {
        let reportedCount = ${liveCount ? 'liveCount[liveCountOffset]' : 'OBJECT_COUNT'};
        let countUsable = reportedCount <= OBJECT_COUNT;
        let settingsUsable = haveUsableSettings() && countUsable;
        occluded[occludedOffset + OBJECT_COUNT + 1u] = select(0u, reportedCount, countUsable);
        occluded[occludedOffset + OBJECT_COUNT] = select(0u, 1u, settingsUsable);
        complete[completeOffset] = select(0u, 1u, settingsUsable && ${upstreamComplete});
        invalidCount[invalidCountOffset] = 0u;
        unresolvedCount[unresolvedCountOffset] = 0u;
      }
    `
  });
  addKernel('occlusion', {
    invocationCount: pairCount,
    bindings: [
      parameters,
      boxBinding,
      atomic('occluded', occluded),
      atomic('complete', status.complete),
      atomic('invalidCount', status.invalidCount),
      atomic('unresolvedCount', status.unresolvedCount)
    ],
    declarations: `${geometryDeclarations}\n${OBJECT_RELATIONS_RAY_WGSL}`,
    body: /* wgsl */ `
      ${unpackPair}
      let live = atomicLoad(&occluded[liveCountIndex]);
      if (subjectRow >= live || referenceRow >= live) { return; }
      let subject = getObjectBox(subjectRow);
      if (subjectRow == referenceRow) {
        if (!subject.usable) { atomicAdd(&invalidCount[invalidCountOffset], 1u); }
        if (!subject.usable || subject.partial) { atomicAnd(&complete[completeOffset], 0u); }
        return;
      }
      let reference = getObjectBox(referenceRow);
      if (!subject.usable || !reference.usable) { return; }
      if (!canResolveGravity(subject, reference)) {
        atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u);
        atomicAnd(&complete[completeOffset], 0u);
      }
      if (atomicLoad(&occluded[settingsUsableIndex]) != 0u && isRayBlocked(subject, reference)) {
        atomicOr(&occluded[occludedOffset + subjectRow], 1u);
      }
    `
  });

  addKernel('pair-geometry', {
    invocationCount: pairCount,
    bindings: [
      parameters,
      boxBinding,
      read('occluded', occluded),
      write('visibility', visibility),
      write('flags', flags),
      write('distance', distance),
      write('distanceKeys', distanceKeys),
      write('rows', rows)
    ],
    declarations: `${geometryDeclarations}\n${OBJECT_RELATIONS_GEOMETRY_WGSL}
      ${OBJECT_RELATIONS_MIXED_BOX_DISTANCE_WGSL}\n${GET_NAN_WGSL}`,
    body: /* wgsl */ `
      ${unpackPair}
      let live = occluded[liveCountIndex];
      var subject: ObjectBox;
      if (subjectRow < live) { subject = getObjectBox(subjectRow); }
      let settingsUsable = occluded[settingsUsableIndex] != 0u;
      let visible = settingsUsable && subject.usable && occluded[occludedOffset + subjectRow] == 0u;
      var relation = BoxRelation(0u, getNaN());
      var distanceKey = MISSING_ROW;
      var rankedRow = MISSING_ROW;
      if (subjectRow == referenceRow) {
        visibility[visibilityOffset + subjectRow] = select(0u, 1u, visible);
      } else if (settingsUsable && subject.usable && referenceRow < live) {
        let reference = getObjectBox(referenceRow);
        if (reference.usable) {
          if (haveIdenticalUpBasis(subject, reference)) {
            relation = getSharedUpRelation(subject, reference);
          } else {
            if (subjectRow < referenceRow) {
              relation = BoxRelation(0u, getMixedBoxDistance(subject, reference));
            } else {
              relation = BoxRelation(0u, getMixedBoxDistance(reference, subject));
            }
            if (canResolveGravity(subject, reference)) {
              relation.flags = getLeveledGravityFlags(subject, reference);
            }
          }
          relation.flags |= ${GPU_OBJECT_RELATION_FLAGS.valid}u | getCameraFlags(subject.center - reference.center);
          relation.flags |= select(0u, ${GPU_OBJECT_RELATION_FLAGS.visible}u, visible);
          distanceKey = select(0u, bitcast<u32>(relation.distance), relation.distance > 0.0);
          rankedRow = referenceRow;
        }
      }
      flags[flagsOffset + index] = relation.flags;
      distance[distanceOffset + index] = relation.distance;
      distanceKeys[distanceKeysOffset + index] = distanceKey;
      rows[rowsOffset + index] = rankedRow;
    `
  });

  const segments = Array.from({length: objectCount}, (_, subjectRow) => {
    const offset = subjectRow * objectCount;
    return {
      keysOffset: offset,
      valuesOffset: offset,
      outputKeysOffset: offset,
      outputValuesOffset: offset,
      length: objectCount
    };
  });
  nodes.push(
    ...new GPUSegmentedSort({
      id: `${id}-rank-distance`,
      keys: distanceKeys,
      values: rows,
      outputKeys: sortedDistanceKeys,
      outputValues: nearestRows,
      segments
    }).getCommandNodes(graph)
  );

  addKernel('class-keys', {
    invocationCount: pairCount,
    bindings: [boxBinding, read('nearestRows', nearestRows), write('classKeys', classKeys)],
    declarations: OBJECT_RELATIONS_CLASS_WGSL,
    body: /* wgsl */ `
      let row = nearestRows[nearestRowsOffset + index];
      var classId = MISSING_ROW;
      if (row != MISSING_ROW) { classId = getClassId(row); }
      classKeys[classKeysOffset + index] = classId;
    `
  });
  nodes.push(
    ...new GPUSegmentedSort({
      id: `${id}-rank-class`,
      keys: classKeys,
      values: nearestRows,
      outputKeys: sortedClassKeys,
      outputValues: sortedClassRows,
      segments
    }).getCommandNodes(graph)
  );

  addKernel('mark-nearest-of-class', {
    invocationCount: pairCount,
    bindings: [
      read('sortedClassKeys', sortedClassKeys),
      read('sortedClassRows', sortedClassRows),
      write('flags', flags)
    ],
    declarations: `${objectCountDeclaration}\nconst MISSING_ROW: u32 = ${GPU_OBJECT_RELATIONS_MISSING_ROW}u;`,
    body: /* wgsl */ `
      let classId = sortedClassKeys[sortedClassKeysOffset + index];
      if (classId == MISSING_ROW) { return; }
      let rank = index % OBJECT_COUNT;
      if (rank != 0u && sortedClassKeys[sortedClassKeysOffset + index - 1u] == classId) { return; }
      // A reference occurs only once within its subject's sorted segment. No two writers alias.
      let referenceRow = sortedClassRows[sortedClassRowsOffset + index];
      let pairIndex = flagsOffset + index - rank + referenceRow;
      flags[pairIndex] |= ${GPU_OBJECT_RELATION_FLAGS.nearestOfClass}u;
    `
  });
  return nodes;
}
