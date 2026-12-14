// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotPolygonTriangulationOperationProps} from '../../analysis-core/polygon-triangulation/gpu-polygon-triangulation-operation';
import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {resolveGPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {validateCapacity, validateOption} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {
  computePolygonTriangulationOnCPU,
  type CPUPolygonTriangulationInput,
  type CPUPolygonTriangulationOptions,
  type CPUPolygonTriangulationResult
} from '../../analysis-core/polygon-triangulation/cpu-polygon-triangulation-operation';
import {
  computeTriangulationIncircle,
  computeTriangulationOrientation
} from '../../analysis-core/polygon-triangulation/cpu-triangulation-predicates';
import {
  GPUConstrainedDelaunayTriangulationOperation,
  type ConstrainedDelaunayTriangulationOperationProps
} from './gpu-constrained-delaunay-triangulation-operation';
import {validateConstrainedDelaunayMaximumFlips} from './gpu-constrained-delaunay-triangulation';

export type CPUConstrainedDelaunayTriangulationInput = CPUPolygonTriangulationInput;
export type CPUConstrainedDelaunayTriangulationOptions = CPUPolygonTriangulationOptions & {
  /** Maximum Lawson flips per polygon, an integer from 1 to 4,294,967,294. Omit to flip to completion. */
  maximumFlips?: number;
};
export type CPUConstrainedDelaunayTriangulationResult = CPUPolygonTriangulationResult & {
  converged: Uint32Array;
};

/**
 * Triangulates polygon slices and flips strictly illegal interior edges. The first
 * illegal pair/side in slice order is flipped, as in the GPU kernel; cocircular edges stay put.
 * When maximumFlips is supplied, a polygon with illegal edges remaining after that many flips
 * keeps its valid mesh and reports converged=0. Omit the budget to flip to completion.
 *
 * What differs from the GPU contributor:
 * - The initial triangulation uses budgeted un-hashed Earcut and the selected monotone route,
 *   as documented by computePolygonTriangulationOnCPU. GPU hashing can change the initial slices.
 * - Arbitrary-precision predicates accept all finite float32 exponent spans, without the GPU
 *   incircle fallback above span 55. Midpoints/crossings in the initial Earcut use float64.
 * - Inconsistent arrays throw with the argument name. Nonfinite live rings fail; subnormals
 *   retain their exact values. Output slices, padding and allocation limits are retained.
 *
 * @throws Error naming the inconsistent geometry array or an invalid option.
 */
export function computeConstrainedDelaunayTriangulationOnCPU(
  input: CPUConstrainedDelaunayTriangulationInput,
  options: CPUConstrainedDelaunayTriangulationOptions
): CPUConstrainedDelaunayTriangulationResult {
  const {maximumFlips} = options;
  validateConstrainedDelaunayMaximumFlips('constrained-delaunay', maximumFlips);
  return triangulateConstrainedDelaunayOnCPU(input, options, maximumFlips);
}

/** Runs after the caller has validated the flip budget. */
function triangulateConstrainedDelaunayOnCPU(
  input: CPUConstrainedDelaunayTriangulationInput,
  options: CPUPolygonTriangulationOptions,
  maximumFlips: number | undefined
): CPUConstrainedDelaunayTriangulationResult {
  const initial = computePolygonTriangulationOnCPU(input, options);
  const result = {...initial, converged: new Uint32Array(initial.valid.length)};
  const {indices, triangleOffsets} = result;
  const readPoint = (vertex: number) => [
    input.positions[2 * vertex],
    input.positions[2 * vertex + 1]
  ];
  const readTriangle = (row: number) => [
    indices[3 * row],
    indices[3 * row + 1],
    indices[3 * row + 2]
  ];
  polygonLoop: for (let polygon = 0; polygon < result.valid.length; polygon++) {
    if (!result.valid[polygon]) continue;
    const start = triangleOffsets[polygon];
    const end = triangleOffsets[polygon + 1];
    let flipCount = 0;
    let changed: boolean;
    do {
      changed = false;
      for (let firstRow = start; firstRow < end && !changed; firstRow++) {
        const first = readTriangle(firstRow);
        if (new Set(first).size !== 3) continue;
        for (let secondRow = firstRow + 1; secondRow < end && !changed; secondRow++) {
          const second = readTriangle(secondRow);
          if (new Set(second).size !== 3) continue;
          for (let side = 0; side < 3 && !changed; side++) {
            const firstVertex = first[side];
            const secondVertex = first[(side + 1) % 3];
            const firstOpposite = first[(side + 2) % 3];
            for (let otherSide = 0; otherSide < 3; otherSide++) {
              if (second[otherSide] !== secondVertex || second[(otherSide + 1) % 3] !== firstVertex)
                continue;
              const secondOpposite = second[(otherSide + 2) % 3];
              if (
                computeTriangulationOrientation(
                  readPoint(firstOpposite),
                  readPoint(secondOpposite),
                  readPoint(secondVertex)
                ) !== 1 ||
                computeTriangulationOrientation(
                  readPoint(secondOpposite),
                  readPoint(firstOpposite),
                  readPoint(firstVertex)
                ) !== 1
              )
                continue;
              if (
                computeTriangulationIncircle(
                  readPoint(firstVertex),
                  readPoint(secondVertex),
                  readPoint(firstOpposite),
                  readPoint(secondOpposite)
                ) <= 0
              )
                continue;
              // The scan after the final flip only checks whether the polygon has converged.
              if (flipCount === maximumFlips) continue polygonLoop;
              indices.set([firstOpposite, secondOpposite, secondVertex], 3 * firstRow);
              indices.set([secondOpposite, firstOpposite, firstVertex], 3 * secondRow);
              flipCount++;
              changed = true;
              break;
            }
          }
        }
      }
    } while (changed);
    result.converged[polygon] = 1;
  }
  return result;
}

/** Host-only storage validation options for the named CPU constrained operation. */
export type CPUConstrainedDelaunayTriangulationOperationProps =
  ConstrainedDelaunayTriangulationOperationProps &
    Pick<CPUConstrainedDelaunayTriangulationOptions, 'storage'>;

/** CPU constrained triangulation twin with an optional per-polygon flip budget. */
export class CPUConstrainedDelaunayTriangulationOperation extends CPUAnalysisOperation {
  constructor(props: CPUConstrainedDelaunayTriangulationOperationProps) {
    props = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'positions',
      'featureOffsets',
      'polygonOffsets',
      'ringOffsets',
      'polygonCount',
      'indexCapacity',
      'maximumWork',
      'storage',
      'useZOrderHash',
      'largePolygonMethod',
      'monotoneMinimumVertices',
      'monotoneMaximumVertices',
      'maximumFlips',
      'flipMethod',
      'maximumVerticesPerPolygon',
      'output'
    ]);
    const polygon = snapshotPolygonTriangulationOperationProps(props);
    props = Object.freeze({
      ...props,
      ...polygon,
      output: Object.freeze({
        ...polygon.output,
        status: captureConstructionFields(props.output.status, ['converged'])
      })
    });
    const operation = new GPUConstrainedDelaunayTriangulationOperation(props);
    const {id} = operation;
    validateOption(
      id,
      'storage',
      props.storage === undefined ? 'resident-capacity' : props.storage,
      ['compact', 'resident-capacity']
    );
    validateCapacity(id, 'polygonCount', props.polygonCount);
    validateCapacity(id, 'indexCapacity', props.indexCapacity);
    validateConstrainedDelaunayMaximumFlips(id, props.maximumFlips);
    resolveGPUSpatialContext(id, props.spatialContext);
    super({
      id,
      inputs: operation.inputs,
      outputs: getContributorOutputDeclarations(operation.outputs),
      execute({inputs}) {
        const polygonOffsets = getCPUOperationUint32Rows(id, inputs, 'polygonOffsets');
        if (polygonOffsets.length !== props.polygonCount + 1)
          throw new Error(`${id} polygonOffsets must hold polygonCount + 1 rows`);
        const result = triangulateConstrainedDelaunayOnCPU(
          {
            positions: getCPUOperationFloat32Rows(id, inputs, 'positions', 'float32x2'),
            featureOffsets: getCPUOperationUint32Rows(id, inputs, 'featureOffsets'),
            polygonOffsets,
            ringOffsets: getCPUOperationUint32Rows(id, inputs, 'ringOffsets')
          },
          props,
          props.maximumFlips
        );
        return Object.fromEntries(
          Object.entries(operation.outputs).map(([port, output]) => [
            output.value,
            result[port as keyof CPUConstrainedDelaunayTriangulationResult]
          ])
        );
      }
    });
  }
}
