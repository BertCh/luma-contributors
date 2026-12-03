// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatMeasurement,
  GPU_SPLAT_MEASUREMENT_PARAMETER_LENGTH,
  type GPUSplatMeasurementProps,
  type GPUSplatMeasurementQueries
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const exportName = 'GPUSplatMeasurement';
const limits = GPUSplatMeasurement.limits;

function createSplatMeasurementAuditProps(
  {view}: KernelAuditContext,
  sceneRows = 2
): GPUSplatMeasurementProps {
  return {
    scene: {
      positions: view('float32x3', sceneRows),
      scales: view('float32x3', sceneRows),
      rotations: view('float32x4', sceneRows),
      opacities: view('float32', sceneRows),
      mask: view('uint32', sceneRows)
    },
    grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]},
    output: {
      surfaceArea: view('float32', 1),
      status: {
        invalidCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        approximation: view('uint32', 1),
        complete: view('uint32', 1),
        invalidParameters: view('uint32', 1)
      }
    }
  };
}

function distanceOutput({view}: KernelAuditContext, length: number) {
  return {distance: view('float32', length), validity: view('uint32', length)};
}

function buildGeometryCase(context: KernelAuditContext, kind: 'segment' | 'plane') {
  const {view, graph, construct} = context;
  const first = view('float32x3', 2);
  const second = view('float32x3', 2);
  const queries: GPUSplatMeasurementQueries =
    kind === 'segment'
      ? {kind, starts: first, ends: second}
      : {kind, origins: first, normals: second};
  const props = createSplatMeasurementAuditProps(context);
  graph.add(
    construct(GPUSplatMeasurement, {
      ...props,
      queries,
      output: {queries: distanceOutput(context, 2), status: props.output.status}
    })
  );
}

export const SPLAT_MEASUREMENT_CASES: KernelAuditCase[] = [
  {
    exportName,
    name: 'maximum scene, voxel and query rows with all measurement products',
    build(context) {
      const {view, graph, construct} = context;
      const props = createSplatMeasurementAuditProps(context, limits.maximumSceneRows);
      const comparisonScene = createSplatMeasurementAuditProps(context).scene;
      graph.add(
        construct(GPUSplatMeasurement, {
          ...props,
          comparisonScene,
          grid: {...props.grid, dimensions: [64, 64, 64]},
          queries: {kind: 'point', positions: view('float32x3', limits.maximumQueries)},
          parameters: view('float32', GPU_SPLAT_MEASUREMENT_PARAMETER_LENGTH),
          maximumVisitedNodes: limits.maximumVisitedNodes,
          output: {
            ...props.output,
            queries: distanceOutput(context, limits.maximumQueries),
            comparison: distanceOutput(context, 1),
            signedDistanceField: distanceOutput(context, limits.maximumCells)
          }
        })
      );
    }
  },
  {
    exportName,
    name: 'closed segment query with default parameters',
    build: context => buildGeometryCase(context, 'segment')
  },
  {
    exportName,
    name: 'infinite plane query with default parameters',
    build: context => buildGeometryCase(context, 'plane')
  },
  {
    exportName,
    name: 'grid cell count above maximum',
    build(context) {
      const props = createSplatMeasurementAuditProps(context);
      context.construct(GPUSplatMeasurement, {
        ...props,
        grid: {...props.grid, dimensions: [128, 64, 64]}
      });
    }
  },
  {
    exportName,
    name: 'triangle capacity one above maximum',
    build: context =>
      context.construct(GPUSplatMeasurement, {
        ...createSplatMeasurementAuditProps(context),
        maximumTriangles: limits.maximumTriangles + 1
      })
  },
  {
    exportName,
    name: 'visit budget one above maximum',
    build: context =>
      context.construct(GPUSplatMeasurement, {
        ...createSplatMeasurementAuditProps(context),
        maximumVisitedNodes: limits.maximumVisitedNodes + 1
      })
  },
  {
    exportName,
    name: 'voxel reach one above maximum',
    build: context =>
      context.construct(GPUSplatMeasurement, {
        ...createSplatMeasurementAuditProps(context),
        maximumReachCells: limits.maximumReachCells + 1
      })
  }
];
