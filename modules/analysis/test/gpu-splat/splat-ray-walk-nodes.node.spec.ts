// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getSplatRayWalkNodes,
  prepareSplatRayWalk
} from '../../src/splat-analysis/operations/splat-ray-walk-nodes';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

it('declares a generated-ray product with typed inputs, per-frame parameters and exact node count', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = {
    id: 'generated-ray-product',
    scene: {
      positions: view('positions', 'float32x3', 1),
      scales: view('scales', 'float32x3', 1),
      rotations: view('rotations', 'float32x4', 1),
      opacities: view('alphas', 'float32', 1)
    },
    rayGrid: {
      dimensions: [1, 1, 1] as const,
      rowCount: 1,
      cellOffsets: view('offsets', 'uint32', 2),
      sceneRows: view('pairs', 'uint32', 1),
      parameters: view('grid-parameter', 'float32', 8),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('required', 'uint32', 1),
        overflow: view('overflow', 'uint32', 1)
      }
    },
    dispatch: {
      kind: 'generated' as const,
      rayCount: 4,
      generate:
        'origin = readStarts(index); direction = vec3f(0.0, 0.0, 1.0); tMax = readParameters(1u);'
    },
    walk: 'unordered' as const,
    parameters: view('product-settings', 'float32', 2),
    minimumAlpha: {parameterIndex: 0},
    inputs: {starts: view('starts', 'float32x3', 4)},
    outputs: {
      distances: view('distances', 'float32', 4),
      transmission: view('transmission', 'float32', 4)
    },
    candidateOverflow: view('aggregate-loss', 'uint32', 1),
    initialize: 'var nearest = tMax;',
    visit: 'nearest = min(nearest, t); stop = nearest == tMin;',
    finish: 'writeDistances(index, nearest); writeTransmission(index, segmentTransmittance);'
  };
  const certificate = view('one-shot-certificate', 'uint32', 1);
  let certificateReads = 0;
  const status = Object.defineProperty({...props.rayGrid.status}, 'complete', {
    get: () => (certificateReads++ === 0 ? certificate : undefined)
  });
  const plan = prepareSplatRayWalk({...props, rayGrid: {...props.rayGrid, status}});
  expect(certificateReads).toBe(1);
  expect(plan.rayGrid.status.complete).toBe(certificate);
  const unsupportedStatus = Object.setPrototypeOf(
    {...props.rayGrid.status},
    {
      get approximation() {
        return view('grid-approximation', 'uint32', 1);
      }
    }
  );
  expect(() =>
    prepareSplatRayWalk({
      ...props,
      rayGrid: {...props.rayGrid, status: unsupportedStatus}
    })
  ).toThrow('generated-ray-product rayGrid.status.approximation is unsupported');
  const deletingStatus: typeof props.rayGrid.status & {
    approximation?: typeof certificate;
  } = {...props.rayGrid.status, approximation: certificate};
  let overflowReads = 0;
  Object.defineProperty(deletingStatus, 'overflow', {
    get() {
      overflowReads++;
      delete deletingStatus.approximation;
      return props.rayGrid.status.overflow;
    }
  });
  expect(() =>
    prepareSplatRayWalk({...props, rayGrid: {...props.rayGrid, status: deletingStatus}})
  ).toThrow('generated-ray-product rayGrid.status.approximation is unsupported');
  expect(overflowReads).toBe(0);
  expect(Object.hasOwn(deletingStatus, 'approximation')).toBe(true);
  const mask = view('scene-mask', 'uint32', 1);
  expect(() =>
    prepareSplatRayWalk({
      ...props,
      scene: {...props.scene, mask},
      dispatch: {...props.dispatch, rayCount: 1},
      outputs: {candidateOverflow: mask},
      candidateOverflow: undefined,
      finish: 'writeCandidateOverflow(index, u32(truncated));'
    })
  ).toThrow(
    /^generated-ray-product outputs must not share buffers with inputs.*candidateOverflow.*scene\.mask/
  );
  const nodes = getSplatRayWalkNodes(graph, plan);
  expect(nodes).toHaveLength(plan.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('generated-ray-product-pack-grid')).toContain(
    'gridCompleteIn[gridCompleteInOffset] == 0u'
  );
  expect(certificateReads).toBe(1);
  expect(sources.has('generated-ray-product-pack-rays')).toBe(false);
  expect(sources.get('generated-ray-product-ray-walk')).toContain('tMax = readParameters(1u)');
  const defaults = prepareSplatRayWalk({
    ...props,
    id: 'generated-ray-defaults',
    dispatch: {
      ...props.dispatch,
      generate: 'origin = readStarts(index); direction.z = 1.0; tMax = 2.0;'
    },
    parameters: undefined,
    minimumAlpha: {value: 0.2}
  });
  const defaultNodes = getSplatRayWalkNodes(graph, defaults);
  expect(defaultNodes).toHaveLength(defaults.estimatedCommandNodeCount);
  expect(getParsedKernelSources(defaultNodes).get('generated-ray-defaults-ray-walk')).toContain(
    'let minimumAlpha = readRayDefaults(0u)'
  );
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});
