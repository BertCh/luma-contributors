// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DEPTH_GELU_WGSL} from '../../../src/raster-analysis/monocular-depth/monocular-depth-kernels';
import type {MultiviewDepthPlan} from '../../../src/raster-analysis/multiview-depth/multiview-depth-plan';

/**
 * Freeze the image-only WGSL affected by GN-NN-16 from 98487ab5c8. The other shader
 * bodies, bindings, storage layouts and shared neural primitives are unchanged.
 * The fixed legacy fixture has three views, seven tokens each, two eight-wide
 * heads, and saddle-balanced reference selection with nine-query global stripes.
 */
export function getImageOnlyBaselinePlan(plan: MultiviewDepthPlan): MultiviewDepthPlan {
  type KernelStep = Extract<MultiviewDepthPlan['steps'][number], {kind: 'kernel'}>;
  const read = (name: string, storage: string) => [name, storage] as const;
  const write = (name: string, storage: string) => [name, storage, 'read_write'] as const;
  const backbone = 'model.backbone.pretrained';
  function legacyKernel(
    name: string,
    invocationCount: number,
    bindings: KernelStep['bindings'],
    body: string,
    declarations?: string
  ): KernelStep {
    return {name, kind: 'kernel', invocationCount, bindings, kernel: {body, declarations}};
  }
  const steps = plan.steps.map((step, index) => {
    if (step.kind !== 'kernel') return step;
    if (step.name === 'camera-token-injection') {
      return legacyKernel(
        step.name,
        336,
        [
          read('source', 'block-3-output'),
          write('destination', step.name),
          read('cameraWeight', `${backbone}.camera_token`),
          read('referenceView', 'reference-index')
        ],
        `
let row = index / 16u;
let channel = index % 16u;
let viewIndex = row / 7u;
let reference = referenceView[referenceViewOffset];
if (row % 7u == 0u) {
  let token = select(1u, 0u, viewIndex == reference);
  destination[destinationOffset + index] = cameraWeight[cameraWeightOffset + token * 16u + channel];
} else {
  destination[destinationOffset + index] = source[sourceOffset + index];
}`
      );
    }
    const block = /^block-(\d+)-/.exec(step.name);
    if (!block) return step;
    const layer = Number(block[1]);
    const stage = `block-${layer}`;
    const sequence = layer >= 4 && layer % 2 === 1 ? 21 : 7;
    if (step.name.endsWith('-split-heads')) {
      return legacyKernel(
        step.name,
        336,
        [
          read('source', `${stage}-qkv`),
          write('query', `${stage}-query`),
          write('keys', `${stage}-key`),
          write('values', `${stage}-value`)
        ],
        `
let channel = index % 8u;
let token = (index / 8u) % ${sequence}u;
let head = (index / ${8 * sequence}u) % 2u;
let batch = index / ${16 * sequence}u;
let start = sourceOffset + (batch * ${sequence}u + token) * 48u + head * 8u + channel;
query[queryOffset + index] = source[start];
keys[keysOffset + index] = source[start + 16u];
values[valuesOffset + index] = source[start + 32u];`
      );
    }
    if (step.name.endsWith('-join') || step.name.endsWith('-attended')) {
      const attention = plan.steps[index - 1];
      if (attention.kind !== 'attention') throw new Error('Expected legacy attention before join');
      const first = Number(attention.name.split('-').at(-1));
      const queryCount = sequence === 7 ? 7 : Math.min(9, 21 - first);
      return legacyKernel(
        step.name,
        sequence === 7 ? 336 : 16 * queryCount,
        [read('source', `${stage}-attention-${first}`), write('destination', `${stage}-attended`)],
        `
let channel = index % 8u;
let token = (index / 8u) % ${queryCount}u + ${first}u;
let head = (index / ${8 * queryCount}u) % 2u;
let batch = index / ${16 * queryCount}u;
let row = batch * ${sequence}u + token;
destination[destinationOffset + row * 16u + head * 8u + channel] = source[sourceOffset + index];`
      );
    }
    if (step.name.endsWith('-attention-residual') || step.name.endsWith('-output')) {
      const attention = step.name.endsWith('-attention-residual');
      const blockInput =
        layer === 0
          ? 'input-tokens'
          : layer === 4
            ? 'camera-token-injection'
            : `block-${layer - 1}-output`;
      return legacyKernel(
        step.name,
        336,
        [
          read('source', attention ? `${stage}-attention-projection` : `${stage}-mlp-contract`),
          write('destination', step.name),
          read('residual', attention ? blockInput : `${stage}-attention-residual`),
          read('scale', `${backbone}.blocks.${layer}.ls${attention ? 1 : 2}.gamma`)
        ],
        `
destination[destinationOffset + index] = residual[residualOffset + index] +
  source[sourceOffset + index] * scale[scaleOffset + index % 16u];`
      );
    }
    if (step.name.endsWith('-gelu')) {
      return legacyKernel(
        step.name,
        1344,
        [read('source', `${stage}-mlp-expand`), write('destination', step.name)],
        'destination[destinationOffset + index] = gelu(source[sourceOffset + index]);',
        DEPTH_GELU_WGSL
      );
    }
    return step;
  });
  if (steps.filter((step, index) => step !== plan.steps[index]).length !== 69) {
    throw new Error('Expected 69 affected image-only kernels from 98487ab5c8');
  }
  return {...plan, steps};
}
