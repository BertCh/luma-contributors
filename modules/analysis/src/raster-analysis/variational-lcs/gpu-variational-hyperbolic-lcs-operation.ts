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
      'output'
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
    super({
      id,
      inputs: {
        positions: captured.positions,
        seeds: captured.seeds,
        parameters: captured.parameters,
        ...(captured.validity === undefined ? {} : {inputValidity: captured.validity})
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
        )
      },
      emptyOutputPorts: ['linePositions', 'sourceFeatureRows'],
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
