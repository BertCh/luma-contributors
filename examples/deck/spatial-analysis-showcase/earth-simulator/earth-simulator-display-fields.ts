// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {EarthSimulatorResult} from './earth-simulator';

type RasterField = {values: Float32Array | Float64Array; validity: Uint32Array};

export type EarthSimulatorDisplayPanel = RasterField & {
  label: string;
  unit: string;
  colors: readonly (readonly [number, number, number])[];
  minimum: number;
  maximum: number;
};

export type EarthSimulatorDisplayLedger = {
  label: string;
  rows: readonly (readonly [label: string, value: number])[];
};

function getScaleLimit(field: RasterField, minimumSpan: number): number {
  let limit = minimumSpan;
  for (let index = 0; index < field.values.length; index++) {
    const value = field.values[index];
    if (field.validity[index] && Number.isFinite(value)) {
      limit = Math.max(limit, Math.abs(value));
    }
  }
  return limit;
}

/** Pair display labels with the accepted fields and ledger words, in the input row order. */
export function getEarthSimulatorDisplay(result: EarthSimulatorResult) {
  const {water, sediment, tracer, initialElevation} = result;
  const waterDepth = {
    values: Float64Array.from(water.depth, (depth, index) => depth + water.depthRemainder[index]),
    validity: water.validity
  };
  const bedChange = {
    values: Float64Array.from(sediment.elevation, (bed, index) => bed - initialElevation[index]),
    validity: sediment.validity
  };
  const suspension = {values: sediment.sediment, validity: sediment.validity};
  const bedScaleLimit = getScaleLimit(bedChange, 1e-5);
  return {
    panels: [
      {
        label: 'Water depth',
        unit: 'm',
        ...waterDepth,
        colors: [
          [21, 44, 66],
          [90, 207, 224]
        ],
        minimum: 0,
        maximum: getScaleLimit(waterDepth, 0.001)
      },
      {
        label: 'Bed change',
        unit: 'm',
        ...bedChange,
        colors: [
          [224, 142, 65],
          [30, 45, 40],
          [150, 207, 162]
        ],
        minimum: -bedScaleLimit,
        maximum: bedScaleLimit
      },
      {
        label: 'Suspended thickness',
        unit: 'm',
        ...suspension,
        colors: [
          [39, 35, 32],
          [235, 195, 120]
        ],
        minimum: 0,
        maximum: getScaleLimit(suspension, 1e-5)
      },
      {
        label: 'Tracer concentration',
        unit: 'mass/m³',
        values: tracer.concentration,
        validity: tracer.validity,
        colors: [
          [45, 32, 64],
          [244, 160, 221]
        ],
        minimum: 0,
        maximum: 1
      }
    ] as const satisfies readonly EarthSimulatorDisplayPanel[],
    ledgers: [
      {
        label: 'Water (m³)',
        rows: [
          ['Initial storage', water.massBalance.initialStorage],
          ['Rain in', water.massBalance.rainIn],
          ['Infiltration loss', water.massBalance.infiltrationLoss],
          ['Outflow', water.massBalance.outflow],
          ['Accepted storage', water.massBalance.stored],
          ['Residual', water.massBalance.residual]
        ]
      },
      {
        label: 'Material (m³ equivalent bed)',
        rows: [
          ['Initial suspension', sediment.initialSuspension],
          ['Accepted suspension', sediment.storedSuspension],
          ['Initial bed + suspension', sediment.massBalance.initialMaterial],
          ['Accepted bed + suspension', sediment.massBalance.storedMaterial],
          ['Outflow', sediment.massBalance.outflow],
          ['Residual', sediment.massBalance.residual]
        ]
      },
      {
        label: 'Passive tracer (mass units)',
        rows: [
          ['Initial mass', tracer.massBalance.initialMass],
          ['Inflow', tracer.massBalance.inflow],
          ['Outflow', tracer.massBalance.outflow],
          ['Reaction loss', tracer.massBalance.reactionLoss],
          ['Accepted mass', tracer.massBalance.totalMass],
          ['Residual', tracer.massBalance.residual]
        ]
      }
    ] as const satisfies readonly EarthSimulatorDisplayLedger[]
  };
}
