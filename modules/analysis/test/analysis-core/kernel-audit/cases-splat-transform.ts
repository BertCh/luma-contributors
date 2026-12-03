// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatBlockedTransportMorph,
  GPU_SPLAT_BLOCKED_TRANSPORT_MORPH_MAXIMUM_BLOCK_ROWS,
  GPUSplatSelection,
  GPUSplatFromTriplet,
  GPUSplatToTriplet,
  GPUSplatTransform,
  GPUSplatTransportMorph,
  GPU_SPLAT_SELECTION_MAXIMUM_CLASSES,
  GPU_SPLAT_SELECTION_PARAMETER_LENGTH,
  GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH,
  GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS,
  GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS,
  GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH,
  GPU_SPLAT_TRIPLET_MAXIMUM_ROWS,
  type GPUSplatFromTripletProps,
  type GPUSplatToTripletProps,
  type GPUSplatScene,
  type GPUSplatSelectionProps,
  type GPUSplatTransformProps
} from '@luma-contributors/analysis/splat-analysis';
import {GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS} from '../../../src/splat-analysis/operations/gpu-splat-transform-validity';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function makeToTripletProps({view}: KernelAuditContext, rows: number): GPUSplatToTripletProps {
  return {
    scene: {
      positions: view('float32x3', rows, 'positions'),
      scales: view('float32x3', rows, 'scales'),
      rotations: view('float32x4', rows, 'rotations'),
      materialIds: view('uint32', rows, 'materials'),
      sourceIds: view('uint32', rows, 'sources'),
      mask: view('uint32', rows, 'mask')
    },
    output: {
      positions: view('float32x3', 3 * rows, 'triplet-positions'),
      validity: view('uint32', rows, 'triplet-validity'),
      materialIds: view('uint32', rows, 'triplet-materials'),
      sourceIds: view('uint32', rows, 'triplet-sources'),
      status: {invalidCount: view('uint32', 1, 'invalid-count')}
    }
  };
}

function makeFromTripletProps({view}: KernelAuditContext, rows: number): GPUSplatFromTripletProps {
  return {
    triplets: {
      positions: view('float32x3', 3 * rows, 'triplet-positions'),
      materialIds: view('uint32', rows, 'materials'),
      sourceIds: view('uint32', rows, 'sources'),
      mask: view('uint32', rows, 'mask')
    },
    output: {
      positions: view('float32x3', rows, 'reconstructed-positions'),
      covariance: view('float32x3', 2 * rows, 'reconstructed-covariance'),
      normals: view('float32x3', rows, 'reconstructed-normals'),
      validity: view('uint32', rows, 'reconstructed-validity'),
      degenerate: view('uint32', rows, 'degenerate'),
      materialIds: view('uint32', rows, 'reconstructed-materials'),
      sourceIds: view('uint32', rows, 'reconstructed-sources'),
      status: {
        invalidCount: view('uint32', 1, 'invalid-count'),
        unresolvedCount: view('uint32', 1, 'unresolved-count')
      }
    }
  };
}

function makeScene({view}: KernelAuditContext, rows: number): GPUSplatScene {
  return {
    positions: view('float32x3', rows, 'positions'),
    scales: view('float32x3', rows, 'scales'),
    rotations: view('float32x4', rows, 'rotations'),
    opacities: view('float32', rows, 'opacities'),
    semanticIds: view('uint32', rows, 'classes'),
    mask: view('uint32', rows, 'mask')
  };
}

function makeTransformProps(context: KernelAuditContext, rows: number): GPUSplatTransformProps {
  const {view} = context;
  return {
    scene: makeScene(context, rows),
    parameters: view('float32', GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH, 'parameters'),
    output: {
      positions: view('float32x3', rows, 'output-positions'),
      scales: view('float32x3', rows, 'output-scales'),
      rotations: view('float32x4', rows, 'output-rotations'),
      status: {invalidCount: view('uint32', 1, 'invalid-count')}
    }
  };
}

function makeSelectionProps(
  context: KernelAuditContext,
  rows: number,
  classCapacity: number
): GPUSplatSelectionProps {
  const {view} = context;
  return {
    scene: makeScene(context, rows),
    criteria: {
      box: true,
      sphere: true,
      opacityRange: true,
      largestScaleRange: true,
      classes: {mode: 'exclude', capacity: classCapacity}
    },
    regionMode: 'extent',
    parameters: view('uint32', GPU_SPLAT_SELECTION_PARAMETER_LENGTH, 'parameters'),
    output: {
      mask: view('uint32', rows, 'output-mask'),
      status: {
        keptCount: view('uint32', 1, 'kept-count'),
        invalidCount: view('uint32', 1, 'invalid-count')
      }
    }
  };
}

/** Maximum portable Transform and Selection shapes and one refusal per named cap. */
export const SPLAT_TRANSFORM_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatTransportMorph',
    name: 'maximum dense pair shape and sweep budget with both color formats and masks',
    build: ({graph, view}) => {
      const rowCount = GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS;
      const pairCount = rowCount * rowCount;
      const scene = (colorFormat: 'float32x4' | 'unorm8x4'): GPUSplatScene => ({
        positions: view('float32x3', rowCount),
        scales: view('float32x3', rowCount),
        rotations: view('float32x4', rowCount),
        opacities: view('float32', rowCount),
        colors:
          colorFormat === 'float32x4' ? view('float32x4', rowCount) : view('unorm8x4', rowCount),
        mask: view('uint32', rowCount)
      });
      graph.add(
        new GPUSplatTransportMorph({
          source: scene('float32x4'),
          destination: scene('unorm8x4'),
          search: 'exhaustive',
          parameters: view('float32', GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH),
          maximumIterations: GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS,
          output: {
            positions: view('float32x3', pairCount),
            scales: view('float32x3', pairCount),
            rotations: view('float32x4', pairCount),
            opacities: view('float32', pairCount),
            colors: view('float32x4', pairCount),
            validity: view('uint32', pairCount),
            transportMass: view('float32', pairCount),
            sourceRows: view('uint32', pairCount),
            destinationRows: view('uint32', pairCount),
            barycentricPositions: view('float32x3', rowCount),
            maximumMarginalError: view('float32', 1),
            status: {
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1),
              complete: view('uint32', 1),
              approximation: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUSplatBlockedTransportMorph',
    name: 'maximum tiled block shape and sweep budget with both color formats and masks',
    build: ({graph, view}) => {
      const rowCount = GPU_SPLAT_BLOCKED_TRANSPORT_MORPH_MAXIMUM_BLOCK_ROWS;
      const pairCount = rowCount * rowCount;
      const scene = (colorFormat: 'float32x4' | 'unorm8x4'): GPUSplatScene => ({
        positions: view('float32x3', rowCount),
        scales: view('float32x3', rowCount),
        rotations: view('float32x4', rowCount),
        opacities: view('float32', rowCount),
        colors:
          colorFormat === 'float32x4' ? view('float32x4', rowCount) : view('unorm8x4', rowCount),
        mask: view('uint32', rowCount)
      });
      graph.add(
        new GPUSplatBlockedTransportMorph({
          source: scene('float32x4'),
          destination: scene('unorm8x4'),
          blocks: [{sourceCount: rowCount, destinationCount: rowCount}],
          search: 'exhaustive',
          parameters: view('float32', GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH),
          maximumIterations: GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS,
          output: {
            positions: view('float32x3', pairCount),
            scales: view('float32x3', pairCount),
            rotations: view('float32x4', pairCount),
            opacities: view('float32', pairCount),
            colors: view('float32x4', pairCount),
            validity: view('uint32', pairCount),
            transportMass: view('float32', pairCount),
            sourceRows: view('uint32', pairCount),
            destinationRows: view('uint32', pairCount),
            barycentricPositions: view('float32x3', rowCount),
            blockDiagnostics: {
              sourceMass: view('float32', 1),
              destinationMass: view('float32', 1),
              matchedMass: view('float32', 1),
              sourceUnmatchedMass: view('float32', 1),
              destinationUnmatchedMass: view('float32', 1),
              maximumMarginalError: view('float32', 1),
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1),
              complete: view('uint32', 1),
              approximation: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUSplatTransform',
    name: 'masked similarity at the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatTransform,
          makeTransformProps(context, GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS)
        )
      );
    }
  },
  {
    exportName: 'GPUSplatTransform',
    name: 'one row above the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatTransform,
          makeTransformProps(context, GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS + 1)
        )
      );
    }
  },
  {
    exportName: 'GPUSplatToTriplet',
    name: 'masked triplet encoding at the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatToTriplet,
          makeToTripletProps(context, GPU_SPLAT_TRIPLET_MAXIMUM_ROWS)
        )
      );
    }
  },
  {
    exportName: 'GPUSplatToTriplet',
    name: 'one row above the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatToTriplet,
          makeToTripletProps(context, GPU_SPLAT_TRIPLET_MAXIMUM_ROWS + 1)
        )
      );
    }
  },
  {
    exportName: 'GPUSplatFromTriplet',
    name: 'masked triplet reconstruction at the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatFromTriplet,
          makeFromTripletProps(context, GPU_SPLAT_TRIPLET_MAXIMUM_ROWS)
        )
      );
    }
  },
  {
    exportName: 'GPUSplatFromTriplet',
    name: 'one row above the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatFromTriplet,
          makeFromTripletProps(context, GPU_SPLAT_TRIPLET_MAXIMUM_ROWS + 1)
        )
      );
    }
  },
  {
    exportName: 'GPUSplatSelection',
    name: 'all criteria in extent mode at the portable row and class caps',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatSelection,
          makeSelectionProps(
            context,
            GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS,
            GPU_SPLAT_SELECTION_MAXIMUM_CLASSES
          )
        )
      );
    }
  },
  {
    exportName: 'GPUSplatSelection',
    name: 'one row above the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatSelection,
          makeSelectionProps(
            context,
            GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS + 1,
            GPU_SPLAT_SELECTION_MAXIMUM_CLASSES
          )
        )
      );
    }
  },
  {
    exportName: 'GPUSplatSelection',
    name: 'one entry above the semantic class cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatSelection,
          makeSelectionProps(context, 1, GPU_SPLAT_SELECTION_MAXIMUM_CLASSES + 1)
        )
      );
    }
  }
];
