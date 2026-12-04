// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Original generated returns. The rule inputs are fixed evidence rather than a real-site survey.
export type RuleFixtureRow = readonly [
  reference: number,
  mask: number,
  ground: number,
  groundStatus: number,
  planarity: number,
  featureStatus: number,
  height: number,
  heightStatus: number,
  returnNumber: number,
  inPlane: number,
  expected: number
];

const MISSING = 4294967295;

export const RULE_FIXTURE = [
  [2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 2],
  [6, 1, 0, 0, 0.5, 0, 2, 0, 1, 1, 6],
  [6, 1, 0, 0, 0.875, 0, 4, 0, 2, 1, 6],
  [3, 1, 0, 0, 0.5, 0, 1, 0, 2, 0, 5],
  [4, 1, 0, 0, 0.125, 0, 5, 0, 3, 1, 5],
  [6, 1, 0, 0, 0.875, 0, 3, 0, 1, 0, 1],
  [5, 1, 0, 0, 0.125, 0, 0.75, 0, 2, 0, 1],
  [1, 1, 0, 0, 0.125, 0, -0.5, 0, 2, 0, 1],
  [6, 1, 0, 0, 0.5, 0, 2, 0, 2, 1, 6],
  [2, 1, 0, 0, 0.875, 0, 3, 0, 1, 1, 6],
  [5, 0, 0, 0, 0.125, 0, 8, 0, 3, 0, MISSING],
  [6, 1, 0, 1, 0.875, 0, 4, 0, 1, 0, MISSING],
  [5, 1, 0, 0, 0.125, 2, 4, 0, 3, 0, MISSING],
  [6, 1, 0, 0, 0.875, 0, 4, 2, 1, 0, MISSING],
  [5, 1, 0, 0, 0.125, 0, 4, 0, 0, 0, MISSING],
  [5, 1, 0, 0, 1.25, 0, 3, 0, 2, 0, MISSING],
  [6, 1, 0, 0, 0.875, 0, 3, 0, 3, 1, 1],
  [5, 1, 0, 0, 0.125, 0, 3, 0, 1, 0, 1],
  [6, 1, 0, 0, 0.875, 0, 1.75, 0, 2, 1, 1]
] as const satisfies readonly RuleFixtureRow[];

export const RULE_SETTINGS = {
  minimumBuildingPlanarity: 0.5,
  minimumBuildingHeight: 2,
  maximumBuildingReturnNumber: 2,
  minimumPlaneSupport: 7,
  maximumVegetationPlanarity: 0.5,
  minimumVegetationHeight: 1,
  minimumVegetationReturnNumber: 2
};

export const RULE_CLASS_ORDER = [1, 2, 5, 6] as const;
export const PDAL_RULE_LABELS = RULE_FIXTURE.map(row => row[10]);
export const HAND_COUNTED_CONFUSION_MATRIX = [
  1,
  0,
  0,
  0, // Reference 1: row 7.
  0,
  1,
  0,
  1, // Reference 2: rows 0 and 9.
  2,
  0,
  2,
  0, // Reference 5: rows 6 and 17 unknown; rows 3 and 4 vegetation.
  3,
  0,
  0,
  3 // Reference 6: rows 5, 16 and 18 unknown; rows 1, 2 and 8 buildings.
];

export const RULE_PLANE_ROWS = RULE_FIXTURE.flatMap((row, index) => (row[9] ? [index] : []));
export const CLIPPED_PLANE_ROWS = [0, 1, 2, 3, 4, 6, 8];

/** Write this payload to returns.csv to run PDAL_RULE_PIPELINE. */
export const PDAL_RULE_RETURNS_CSV =
  [
    'X,Y,Z,FixtureRow,Classification,Selected,Ground,GroundStatus,Planarity,FeatureStatus,HeightAboveGround,HeightStatus,ReturnNumber,PlaneSupport',
    ...RULE_FIXTURE.map(
      (
        [
          reference,
          mask,
          ground,
          groundStatus,
          planarity,
          featureStatus,
          height,
          heightStatus,
          returnNumber,
          inPlane
        ],
        index
      ) =>
        [
          index,
          0,
          100 + height,
          index,
          reference,
          mask,
          ground,
          groundStatus,
          planarity,
          featureStatus,
          height,
          heightStatus,
          returnNumber,
          inPlane ? 7 : 0
        ].join(',')
    )
  ].join('\n') + '\n';

// PDAL filters.assign stages for the fixed settings above. The expected labels were evaluated
// by hand from these expressions. No PDAL run was performed during this fan-out.
const CLEAN_GROUND = 'Selected != 0 && GroundStatus == 0';
const CLEAN_NON_GROUND =
  CLEAN_GROUND +
  ' && Ground == 0 && FeatureStatus == 0 && HeightStatus == 0' +
  ' && ReturnNumber >= 1 && ReturnNumber <= 15 && Planarity >= 0 && Planarity <= 1';

export const PDAL_RULE_PIPELINE = {
  pipeline: [
    {type: 'readers.text', filename: 'returns.csv'},
    {type: 'filters.ferry', dimensions: '=>Prediction'},
    {
      type: 'filters.assign',
      value: [
        'Prediction = 4294967295',
        `Prediction = 1 WHERE ${CLEAN_NON_GROUND}`,
        `Prediction = 5 WHERE ${CLEAN_NON_GROUND} && Planarity <= 0.5 && HeightAboveGround >= 1 && ReturnNumber >= 2`,
        `Prediction = 6 WHERE ${CLEAN_NON_GROUND} && Planarity >= 0.5 && HeightAboveGround >= 2 && ReturnNumber <= 2 && PlaneSupport >= 7`,
        `Prediction = 2 WHERE ${CLEAN_GROUND} && Ground != 0`
      ]
    },
    {
      type: 'writers.text',
      filename: 'labels.csv',
      order: 'FixtureRow,Classification,Prediction',
      keep_unspecified: false,
      precision: 0
    }
  ]
} as const;

/** CPU rule oracle for the fixture and threshold or completeness changes on replay. */
export function evaluateRuleFixture({
  settings = RULE_SETTINGS,
  planeRows = RULE_PLANE_ROWS,
  planeSupport = planeRows.length,
  planeEvidence = 'complete',
  groundComplete = true,
  zeroHeightRow = -1
}: {
  settings?: typeof RULE_SETTINGS;
  planeRows?: readonly number[];
  planeSupport?: number;
  planeEvidence?: 'complete' | 'clipped' | 'malformed';
  groundComplete?: boolean;
  zeroHeightRow?: number;
} = {}): number[] {
  const usableFloat32 = (value: number) => {
    const magnitude = Math.abs(Math.fround(value));
    return Number.isFinite(magnitude) && (magnitude === 0 || magnitude >= 2 ** -126);
  };
  const parametersValid = Object.values(settings).every(usableFloat32);
  const supported = planeSupport >= settings.minimumPlaneSupport;
  const members = new Set(planeRows);
  const tailBegin = (planeRows.at(-1) ?? -1) + 1;
  return RULE_FIXTURE.map((row, index) => {
    const [
      ,
      selected,
      ground,
      groundStatus,
      planarity,
      featureStatus,
      originalHeight,
      heightStatus,
      returnNumber
    ] = row;
    if (!selected || groundStatus || !groundComplete) return MISSING;
    if (ground) return 2;
    const height = index === zeroHeightRow ? 0 : originalHeight;
    const usable =
      parametersValid &&
      !featureStatus &&
      !heightStatus &&
      usableFloat32(height) &&
      usableFloat32(planarity) &&
      planarity >= 0 &&
      planarity <= 1 &&
      returnNumber >= 1 &&
      returnNumber <= 15;
    if (!usable) return MISSING;
    const eligibleBuilding =
      returnNumber <= settings.maximumBuildingReturnNumber &&
      height >= Math.fround(settings.minimumBuildingHeight) &&
      planarity >= Math.fround(settings.minimumBuildingPlanarity);
    if (eligibleBuilding) {
      if (planeEvidence === 'malformed') return MISSING;
      if (supported && members.has(index)) return 6;
      if (supported && planeEvidence === 'clipped' && index >= tailBegin) {
        return RULE_FIXTURE.length - tailBegin === planeSupport - planeRows.length ? 6 : MISSING;
      }
    }
    const eligibleVegetation =
      returnNumber >= settings.minimumVegetationReturnNumber &&
      height >= Math.fround(settings.minimumVegetationHeight) &&
      planarity <= Math.fround(settings.maximumVegetationPlanarity);
    return eligibleVegetation ? 5 : 1;
  });
}

export function countFixtureAgreement(predictions: readonly number[]): number[] {
  return RULE_CLASS_ORDER.flatMap(reference =>
    RULE_CLASS_ORDER.map(
      prediction =>
        predictions.filter((label, index) => {
          const rawReference = RULE_FIXTURE[index][0];
          const normalized = rawReference >= 3 && rawReference <= 5 ? 5 : rawReference;
          return label === prediction && normalized === reference;
        }).length
    )
  );
}

/** Only the numeric, comma-delimited fixture format and PDAL's quoted column headers. */
export function readFixtureColumns(csv: string): Readonly<Record<string, number>>[] {
  const [header, ...rows] = csv.trim().split(/\r?\n/);
  const columns = header.split(',').map(column => column.trim().replace(/^"|"$/g, ''));
  return rows.map(row => {
    const fields = row.split(',');
    if (
      fields.length !== columns.length ||
      fields.some(field => field.trim() === '' || !Number.isFinite(Number(field)))
    ) {
      throw new Error(`Expected numeric fixture fields for ${header}: ${row}`);
    }
    return Object.fromEntries(columns.map((column, index) => [column, Number(fields[index])]));
  });
}

/** Ordered labels from the real PDAL writers.text capture, with source-row identity verified. */
export function readPDALFixtureLabels(csv: string): number[] {
  const rows = readFixtureColumns(csv).sort(
    (left, right) => left['FixtureRow'] - right['FixtureRow']
  );
  if (
    rows.length !== RULE_FIXTURE.length ||
    rows.some(
      (row, index) =>
        row['FixtureRow'] !== index ||
        row['Classification'] !== RULE_FIXTURE[index][0] ||
        !Number.isInteger(row['Prediction'])
    )
  ) {
    throw new Error(
      'PDAL capture must contain each FixtureRow once with its original classification'
    );
  }
  return rows.map(row => row['Prediction']);
}
