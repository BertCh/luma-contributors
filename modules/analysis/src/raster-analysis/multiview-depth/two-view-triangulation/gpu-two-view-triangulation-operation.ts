// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  captureTwoViewOutput,
  GPUTwoViewTriangulation,
  resolveTwoViewTriangulationShape,
  type GPUTwoViewTriangulationProps
} from './gpu-two-view-triangulation';
import {EXTRINSIC_WORDS, INTRINSIC_WORDS} from './two-view-triangulation-parameters';

export type TwoViewTriangulationOperationProps = Pick<
  GPUTwoViewTriangulationProps,
  | 'id'
  | 'spatialContext'
  | 'cameraCount'
  | 'pairCount'
  | 'matchCount'
  | 'capacity'
  | 'method'
  | 'maximumIterations'
> & {
  intrinsics: string;
  extrinsics: string;
  pairs: string;
  mask: string;
  observations: string;
  featureIds: string;
  parameters: string;
  output: {
    points: string;
    depths: string;
    parallax: string;
    reprojectionResiduals: string;
    validity: string;
    cameraPair: {pairRow: string; cameraRows: string; intrinsics: string; extrinsics: string};
    seed: {
      ids: string;
      points: string;
      sourceFeatureIds: string;
      status: {
        count: string;
        requiredCount: string;
        overflow: string;
        complete: string;
        converged?: string;
        iterationLimitReached?: string;
      };
    };
  };
};

/** Two-view triangulation and sparse initialization over named values in a published GPUGraph. */
export class GPUTwoViewTriangulationOperation extends GPUContributorOperation {
  constructor(props: TwoViewTriangulationOperationProps) {
    const shape = resolveTwoViewTriangulationShape(props);
    const {id, matchCount, capacity} = shape;
    const {
      intrinsics,
      extrinsics,
      pairs,
      mask,
      observations,
      featureIds,
      parameters,
      output: suppliedOutput
    } = captureConstructionFields(props, [
      'intrinsics',
      'extrinsics',
      'pairs',
      'mask',
      'observations',
      'featureIds',
      'parameters',
      'output'
    ]);
    const {seed, cameraPair, ...output} = captureTwoViewOutput(
      id,
      suppliedOutput,
      'resource-names'
    );
    const outputs: Record<string, GPUContributorOperationOutput> = {
      points: {value: output.points, format: 'float32x4', length: matchCount},
      depths: {value: output.depths, format: 'float32x2', length: matchCount},
      parallax: {value: output.parallax, format: 'float32', length: matchCount},
      reprojectionResiduals: {
        value: output.reprojectionResiduals,
        format: 'float32x2',
        length: matchCount
      },
      validity: {value: output.validity, format: 'uint32', length: matchCount},
      pairRow: {value: cameraPair.pairRow, format: 'uint32', length: 1},
      cameraRows: {value: cameraPair.cameraRows, format: 'uint32x2', length: 1},
      selectedIntrinsics: {
        value: cameraPair.intrinsics,
        format: 'float32',
        length: 2 * INTRINSIC_WORDS
      },
      selectedExtrinsics: {
        value: cameraPair.extrinsics,
        format: 'float32',
        length: 2 * EXTRINSIC_WORDS
      },
      ids: {value: seed.ids, format: 'uint32', length: capacity},
      seedPoints: {value: seed.points, format: 'float32x4', length: capacity},
      sourceFeatureIds: {value: seed.sourceFeatureIds, format: 'uint32x2', length: capacity},
      count: {value: seed.status.count, format: 'uint32', length: 1},
      requiredCount: {value: seed.status.requiredCount, format: 'uint32', length: 1},
      overflow: {value: seed.status.overflow, format: 'uint32', length: 1},
      complete: {value: seed.status.complete, format: 'uint32', length: 1},
      ...(seed.status.converged === undefined
        ? {}
        : {
            converged: {value: seed.status.converged, format: 'uint32', length: 1}
          }),
      ...(seed.status.iterationLimitReached === undefined
        ? {}
        : {
            iterationLimitReached: {
              value: seed.status.iterationLimitReached,
              format: 'uint32',
              length: 1
            }
          })
    };
    super({
      id,
      inputs: {intrinsics, extrinsics, pairs, mask, observations, featureIds, parameters},
      outputs,
      emptyOutputPorts: [
        'points',
        'depths',
        'parallax',
        'reprojectionResiduals',
        'validity',
        'ids',
        'seedPoints',
        'sourceFeatureIds'
      ],
      createContributor: getView =>
        new GPUTwoViewTriangulation({
          ...shape,
          intrinsics: getView('intrinsics', 'float32'),
          extrinsics: getView('extrinsics', 'float32'),
          pairs: getView('pairs', 'uint32x4'),
          mask: getView('mask', 'uint32'),
          observations: getView('observations', 'float32x4'),
          featureIds: getView('featureIds', 'uint32x2'),
          parameters: getView('parameters', 'float32'),
          output: {
            points: getView<'float32x4'>('points'),
            depths: getView<'float32x2'>('depths'),
            parallax: getView<'float32'>('parallax'),
            reprojectionResiduals: getView<'float32x2'>('reprojectionResiduals'),
            validity: getView<'uint32'>('validity'),
            cameraPair: {
              pairRow: getView<'uint32'>('pairRow'),
              cameraRows: getView<'uint32x2'>('cameraRows'),
              intrinsics: getView<'float32'>('selectedIntrinsics'),
              extrinsics: getView<'float32'>('selectedExtrinsics')
            },
            seed: {
              ids: getView<'uint32'>('ids'),
              points: getView<'float32x4'>('seedPoints'),
              sourceFeatureIds: getView<'uint32x2'>('sourceFeatureIds'),
              status: {
                count: getView<'uint32'>('count'),
                requiredCount: getView<'uint32'>('requiredCount'),
                overflow: getView<'uint32'>('overflow'),
                complete: getView<'uint32'>('complete'),
                ...(seed.status.converged === undefined
                  ? {}
                  : {
                      converged: getView<'uint32'>('converged')
                    }),
                ...(seed.status.iterationLimitReached === undefined
                  ? {}
                  : {
                      iterationLimitReached: getView<'uint32'>('iterationLimitReached')
                    })
              }
            }
          }
        })
    });
  }
}
