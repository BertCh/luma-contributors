// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureMeshFieldStatus,
  GPUMeshSignedDistanceField,
  resolveMeshFieldRobustNumerics,
  type GPUMeshSignedDistanceFieldProps,
  type GPUMeshSignedDistanceFieldStatus
} from './gpu-mesh-signed-distance-field';
import {
  captureMeshFieldGrid,
  getMeshFieldDistanceIterationLimit,
  type GPUMeshSignedDistanceFieldGrid
} from './mesh-signed-distance-field-parameters';

export type MeshSignedDistanceFieldOperationProps = Omit<
  GPUMeshSignedDistanceFieldProps,
  'grid' | 'positions' | 'triangles' | 'output'
> & {
  grid: Omit<GPUMeshSignedDistanceFieldGrid, 'parameters'> & {parameters: string};
  positions: string;
  triangles: string;
  output: {
    distances: string;
    unsignedDistances: string;
    windingNumber: string;
    validity: string;
    status: Readonly<Record<keyof GPUMeshSignedDistanceFieldStatus, string>>;
  };
};

/** Mesh signed distance field with graph value names in place of GPU views. */
export class GPUMeshSignedDistanceFieldOperation extends GPUContributorOperation {
  constructor(props: MeshSignedDistanceFieldOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'grid',
      'positions',
      'triangles',
      'maximumIterations',
      'distanceSearch',
      'robustNumerics',
      'output'
    ]);
    const id = captured.id ?? 'mesh-signed-distance-field';
    const distanceIterationLimit = getMeshFieldDistanceIterationLimit(id, captured.distanceSearch);
    const robustNumerics = resolveMeshFieldRobustNumerics(id, captured.robustNumerics);
    const {dimensions, sampleLocation, cellCount} = captureMeshFieldGrid(id, captured.grid);
    const {parameters} = captureConstructionFields(captured.grid, ['parameters']);
    const spatialContext =
      captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext);
    validateRequirement(id, captured.output != null, 'output must supply graph value names');
    const output = captureConstructionFields(captured.output, [
      'distances',
      'unsignedDistances',
      'windingNumber',
      'validity',
      'status'
    ]);
    const status = captureMeshFieldStatus(id, output.status);
    super({
      id,
      inputs: {parameters, positions: captured.positions, triangles: captured.triangles},
      outputs: {
        distances: {value: output.distances, format: 'float32', length: cellCount},
        unsignedDistances: {value: output.unsignedDistances, format: 'float32', length: cellCount},
        windingNumber: {value: output.windingNumber, format: 'float32', length: cellCount},
        validity: {value: output.validity, format: 'uint32', length: cellCount},
        complete: {value: status.complete, format: 'uint32', length: 1},
        unresolvedCount: {value: status.unresolvedCount, format: 'uint32', length: 1},
        iterationCount: {value: status.iterationCount, format: 'uint32', length: 1},
        converged: {value: status.converged, format: 'uint32', length: 1},
        iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1}
      },
      createContributor: getView =>
        new GPUMeshSignedDistanceField({
          id,
          spatialContext,
          maximumIterations: captured.maximumIterations,
          robustNumerics,
          distanceSearch:
            distanceIterationLimit === undefined
              ? undefined
              : {maximumIterations: distanceIterationLimit},
          grid: {dimensions, sampleLocation, parameters: getView('parameters', 'float32')},
          positions: getView('positions', 'float32x3'),
          triangles: getView('triangles', 'uint32x3'),
          output: {
            distances: getView<'float32'>('distances'),
            unsignedDistances: getView<'float32'>('unsignedDistances'),
            windingNumber: getView<'float32'>('windingNumber'),
            validity: getView<'uint32'>('validity'),
            status: {
              complete: getView<'uint32'>('complete'),
              unresolvedCount: getView<'uint32'>('unresolvedCount'),
              iterationCount: getView<'uint32'>('iterationCount'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached')
            }
          }
        })
    });
  }
}
