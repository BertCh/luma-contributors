// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateStatusFields
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {
  GPUVariationalHyperbolicLCS,
  VARIATIONAL_LCS_OPTIONAL_STATUS_FIELDS,
  VARIATIONAL_LCS_REQUIRED_STATUS_FIELDS,
  VARIATIONAL_LCS_STATUS_FIELDS,
  type GPUVariationalHyperbolicLCSProps,
  type GPUVariationalHyperbolicLCSStatus
} from './gpu-variational-hyperbolic-lcs';
import {
  captureVariationalLCSRanking,
  RANKING_STATUS_FIELDS,
  validateVariationalLCSRankingCapacity,
  type GPUVariationalLCSRankingStatus
} from './ranking/variational-lcs-ranking-parameters';
import {
  MAXIMUM_SEED_COUNT,
  MAXIMUM_TRACE_WORD_COUNT,
  resolveVariationalLCSSpatialContext,
  validateVariationalLCSGridShape,
  VARIATIONAL_LCS_ID
} from './variational-lcs-parameters';

/** Named graph values and capacities for {@link GPUVariationalHyperbolicLCSOperation}. */
export type GPUVariationalHyperbolicLCSOperationProps = Pick<
  GPUVariationalHyperbolicLCSProps,
  'id' | 'grid' | 'spatialContext' | 'cellSizeMode' | 'maximumIterations'
> & {
  positions: string;
  validity?: string;
  seeds: string;
  parameters: string;
  lineCapacity: number;
  vertexCapacity: number;
  output: {
    eigenvalues: string;
    eigenvectors: string;
    conditionMask: string;
    validity: string;
    lines: {positions: string; offsets: string; sourceFeatureRows: string};
    status: {[Name in keyof GPUVariationalHyperbolicLCSStatus]: string};
  };
  ranking?: {
    parameters: string;
    lineCapacity: number;
    vertexCapacity: number;
    output: {
      positions: string;
      offsets: string;
      sourceFeatureRows: string;
      scores: string;
      status: {[Name in keyof GPUVariationalLCSRankingStatus]: string};
    };
  };
};

/** Lowers named packed graph values to the same variational LCS contributor. */
export class GPUVariationalHyperbolicLCSOperation extends GPUContributorOperation {
  constructor(props: GPUVariationalHyperbolicLCSOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'maximumIterations',
      'positions',
      'validity',
      'seeds',
      'parameters',
      'lineCapacity',
      'vertexCapacity',
      'output',
      'ranking'
    ]);
    const id = captured.id ?? VARIATIONAL_LCS_ID;
    const spatialContext = resolveVariationalLCSSpatialContext(id, captured.spatialContext);
    const {cellSizeMode, lineCapacity, vertexCapacity} = captured;
    const maximumIterations = captured.maximumIterations ?? 64;
    validateRequirement(id, captured.grid != null, 'grid must supply dimensions and an affine');
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateVariationalLCSGridShape(id, grid, cellSizeMode, maximumIterations);
    validateCapacity(id, 'lineCapacity', lineCapacity, 0, MAXIMUM_SEED_COUNT);
    validateCapacity(id, 'vertexCapacity', vertexCapacity, 0, MAXIMUM_TRACE_WORD_COUNT / 2);
    validateRequirement(
      id,
      captured.output != null,
      'output must name raster diagnostics, lines and status'
    );
    const output = captureConstructionFields(captured.output, [
      'eigenvalues',
      'eigenvectors',
      'conditionMask',
      'validity',
      'lines',
      'status'
    ]);
    validateRequirement(
      id,
      output.lines != null,
      'output.lines must name positions, offsets and sourceFeatureRows'
    );
    const lines = captureConstructionFields(output.lines, [
      'positions',
      'offsets',
      'sourceFeatureRows'
    ]);
    validateRequirement(id, output.status != null, 'output.status must name the ten scalar views');
    validateStatusFields(
      id,
      output.status,
      VARIATIONAL_LCS_STATUS_FIELDS,
      name =>
        `output.status.${String(name)} is unsupported; accepted fields are ${VARIATIONAL_LCS_STATUS_FIELDS.join(', ')}`
    );
    const status = captureConstructionFields(output.status, VARIATIONAL_LCS_STATUS_FIELDS);
    const statusPorts = [
      ...VARIATIONAL_LCS_REQUIRED_STATUS_FIELDS.map(
        name => [name, `status.${name}`, status[name]] as const
      ),
      ...VARIATIONAL_LCS_OPTIONAL_STATUS_FIELDS.flatMap(name => {
        const value = status[name];
        return value === undefined ? [] : [[name, `status.${name}`, value] as const];
      })
    ];
    const rankingOptions =
      captured.ranking &&
      captureConstructionFields(captured.ranking, [
        'parameters',
        'lineCapacity',
        'vertexCapacity',
        'output'
      ]);
    const ranking = rankingOptions && captureVariationalLCSRanking(id, rankingOptions);
    if (rankingOptions) {
      validateVariationalLCSRankingCapacity(
        id,
        rankingOptions.lineCapacity,
        rankingOptions.vertexCapacity
      );
    }
    super({
      id,
      inputs: {
        positions: captured.positions,
        seeds: captured.seeds,
        parameters: captured.parameters,
        ...(captured.validity === undefined ? {} : {inputValidity: captured.validity}),
        ...(ranking ? {rankingParameters: ranking.parameters} : {})
      },
      outputs: {
        eigenvalues: {value: output.eigenvalues, format: 'float32x2', length: cellCount},
        eigenvectors: {value: output.eigenvectors, format: 'float32x4', length: cellCount},
        conditionMask: {value: output.conditionMask, format: 'uint32', length: cellCount},
        validity: {value: output.validity, format: 'uint32', length: cellCount},
        linePositions: {value: lines.positions, format: 'float32x2', length: vertexCapacity},
        lineOffsets: {value: lines.offsets, format: 'uint32', length: lineCapacity + 1},
        sourceFeatureRows: {value: lines.sourceFeatureRows, format: 'uint32', length: lineCapacity},
        ...Object.fromEntries(
          statusPorts.map(([, port, value]) => [
            port,
            {value, format: 'uint32' as const, length: 1}
          ])
        ),
        ...(ranking && rankingOptions
          ? {
              rankedPositions: {
                value: ranking.output.positions,
                format: 'float32x2' as const,
                length: rankingOptions.vertexCapacity
              },
              rankedOffsets: {
                value: ranking.output.offsets,
                format: 'uint32' as const,
                length: rankingOptions.lineCapacity + 1
              },
              rankedSourceFeatureRows: {
                value: ranking.output.sourceFeatureRows,
                format: 'uint32' as const,
                length: rankingOptions.lineCapacity
              },
              rankedScores: {
                value: ranking.output.scores,
                format: 'float32' as const,
                length: rankingOptions.lineCapacity
              },
              ...Object.fromEntries(
                RANKING_STATUS_FIELDS.map(name => [
                  `ranking.status.${name}`,
                  {value: ranking.output.status[name], format: 'uint32' as const, length: 1}
                ])
              )
            }
          : {})
      },
      emptyOutputPorts: [
        'linePositions',
        'sourceFeatureRows',
        ...(ranking ? ['rankedPositions', 'rankedSourceFeatureRows', 'rankedScores'] : [])
      ],
      createContributor: getView =>
        new GPUVariationalHyperbolicLCS({
          id,
          spatialContext,
          grid,
          cellSizeMode,
          maximumIterations,
          positions: getView('positions', 'float32x2'),
          validity:
            captured.validity === undefined ? undefined : getView('inputValidity', 'uint32'),
          seeds: getView('seeds', 'float32x2'),
          parameters: getView('parameters', 'float32'),
          ...(ranking
            ? {
                ranking: {
                  parameters: getView('rankingParameters', 'float32'),
                  output: {
                    positions: getView('rankedPositions', 'float32x2'),
                    offsets: getView('rankedOffsets', 'uint32'),
                    sourceFeatureRows: getView('rankedSourceFeatureRows', 'uint32'),
                    scores: getView('rankedScores', 'float32'),
                    status: Object.fromEntries(
                      RANKING_STATUS_FIELDS.map(name => [
                        name,
                        getView(`ranking.status.${name}`, 'uint32')
                      ])
                    ) as GPUVariationalLCSRankingStatus
                  }
                }
              }
            : {}),
          output: {
            eigenvalues: getView('eigenvalues', 'float32x2'),
            eigenvectors: getView('eigenvectors', 'float32x4'),
            conditionMask: getView('conditionMask', 'uint32'),
            validity: getView('validity', 'uint32'),
            lines: {
              positions: getView('linePositions', 'float32x2'),
              offsets: getView('lineOffsets', 'uint32'),
              sourceFeatureRows: getView('sourceFeatureRows', 'uint32')
            },
            status: Object.fromEntries(
              statusPorts.map(([name, port]) => [name, getView(port, 'uint32')])
            ) as GPUVariationalHyperbolicLCSStatus
          }
        })
    });
  }
}
