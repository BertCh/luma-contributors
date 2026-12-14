// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {acquireSharedDevice} from './gpu/device';
import type {Device} from '@luma.gl/core/api';
import {destroyResources, rollbackResources, type OwnedResource} from '../../core/resources';
import {readTerrainBands, submitSurface, surfaceLink} from './gpu/surface';
import type {RasterStep} from '../../raster/recipe';
import {getNoDataValue, packRasterBand} from './cpu/cp-1-raster';
import {readFloat32Buffer} from './gpu/pack';
import {checkGrid, getGrid, rasterResult, type RasterGrid} from './raster-grid';
import type {ProcessingTool, ToolField, ToolRun} from './types';

async function useRasterResources<Result>(
  name: string,
  resources: OwnedResource[],
  execute: () => Promise<Result>
) {
  let result: Result;
  try {
    result = await execute();
  } catch (cause) {
    rollbackResources(name, resources, cause, 'execution');
  }
  destroyResources(name, resources);
  return result;
}

async function withDevice<Result>(
  input: ToolRun,
  execute: (device: Device, grid: RasterGrid) => Promise<Result>
) {
  input.signal.throwIfAborted();
  const grid = getGrid(input);
  if (input.device) return execute(input.device, grid);
  const {device, release} = await acquireSharedDevice(input.signal);
  return useRasterResources('Raster device lease', [{destroy: release}], async () => {
    input.signal.throwIfAborted();
    return await execute(device, grid);
  });
}

const noDataField: ToolField = {
  type: 'number',
  key: 'noDataValue',
  label: 'No-data value',
  optional: true,
  hint: 'An optional source marker for missing samples, compared at float32 precision.'
};

export const terrainTool: ProcessingTool = {
  id: 'terrain-derivatives',
  group: 'Terrain',
  name: 'Slope, aspect and hillshade',
  question: 'Which slopes are steep, and where does the sun reach?',
  description:
    'Use a regular geographic elevation grid. Horizontal spacing varies with latitude. WebGPU uses one-sided differences at grid edges. Missing neighbors can invalidate derivatives. Reads three float32 values per cell.',
  output:
    'Slope in degrees, downslope aspect clockwise from north (−1 on flats) and hillshade from 0 to 1.',
  engine: 'WebGPU',
  contributors: ['GPUTerrainDerivatives'],
  kinds: ['polygon', 'point'],
  check(input) {
    const issue = checkGrid(input);
    if (issue) return issue;
    const grid = getGrid(input);
    return grid.width < 3 || grid.height < 3
      ? 'Include at least three rows and columns of elevation cells.'
      : undefined;
  },
  fields: [
    {type: 'numeric', key: 'field', label: 'Elevation'},
    noDataField,
    {
      type: 'select',
      key: 'display',
      label: 'Map result',
      default: 'Hillshade',
      options: ['Slope', 'Aspect', 'Hillshade'].map(value => ({
        value,
        label: value
      }))
    },
    {
      type: 'number',
      key: 'azimuth',
      label: 'Sun azimuth (° clockwise from north)',
      min: 0,
      max: 360,
      default: 315
    },
    {
      type: 'number',
      key: 'altitude',
      label: 'Sun altitude (°)',
      min: 0,
      max: 90,
      default: 45
    },
    {
      type: 'number',
      key: 'zFactor',
      label: 'Meters per elevation unit',
      min: 0.000001,
      default: 1,
      hint: 'Use 1 for meters or 0.3048 for feet.'
    }
  ],
  run(input) {
    return withDevice(input, async (device, grid) => {
      const {values, signal} = input;
      const link = input[surfaceLink];
      const linked = link?.field === values['field'] ? link?.bands : undefined;
      let bands = linked;
      if (!bands) {
        const [{createTerrainSession}, {gridMetadata}] = await Promise.all([
          import('../../terrain/terrain'),
          import('./gpu/raster-graph')
        ]);
        const elevation = packRasterBand(input, grid, 'field', getNoDataValue(input));
        const session = await createTerrainSession(device, {
          grid: gridMetadata(grid),
          cellSizeMode: 'geographic'
        });
        bands = await useRasterResources('Terrain derivatives', [session], async () => {
          signal.throwIfAborted();
          const result = session.run({
            elevation,
            zFactor: Number(values['zFactor']),
            azimuthDegrees: Number(values['azimuth']),
            altitudeDegrees: Number(values['altitude'])
          });
          return readTerrainBands(result, signal);
        });
      }
      const dataset = rasterResult(
        input,
        grid,
        'Relief',
        String(values['display']),
        bands,
        String(values['field']) +
          ' · ' +
          values['zFactor'] +
          ' m/unit · sun ' +
          values['azimuth'] +
          '° / ' +
          values['altitude'] +
          '°',
        'Ocean'
      );
      if (linked)
        dataset.summary = [
          ...(dataset.summary ?? []),
          {label: 'Elevation input', value: 'GPU buffer shared with the preceding step'}
        ];
      return dataset;
    });
  }
};

const bandOperations = [
  {
    value: 'normalizedDifference',
    label: 'Normalized difference · (A − B) / (A + B)'
  },
  {value: 'subtract', label: 'Subtract · A − B'},
  {value: 'divide', label: 'Ratio · A / B'},
  {value: 'multiply', label: 'Multiply · A × B'},
  {value: 'add', label: 'Sum · A + B'},
  {value: 'absoluteDifference', label: 'Absolute difference'},
  {value: 'minimum', label: 'Minimum'},
  {value: 'maximum', label: 'Maximum'}
] as const;

export const bandTool: ProcessingTool = {
  id: 'band-math',
  name: 'Spectral indices and band math',
  group: 'Remote sensing',
  question: 'Where is vegetation vigorous, or open water likely?',
  description:
    'Use two co-registered numeric bands in one grid. For NDVI use near infrared and red. For NDWI use green and near infrared. The optional 3 × 3 WebGPU median repeats edge cells and selects the upper middle value for an even count. Focal statistics clips the window and averages the middle two values. Optionally apply a threshold before reading one float32 per cell.',
  output: 'A derived band or a binary mask. Missing samples stay null.',
  engine: 'WebGPU',
  contributors: ['GPURasterArithmetic', 'GPURasterRankFilter', 'GPURasterConditional'],
  kinds: ['polygon', 'point'],
  check(input) {
    const issue = checkGrid(input);
    if (issue) return issue;
    return input.layer.columns.length < 2
      ? 'Add a grid with at least two co-registered numeric bands.'
      : undefined;
  },
  fields: [
    {
      type: 'select',
      key: 'operation',
      label: 'Operation',
      options: bandOperations,
      default: 'normalizedDifference'
    },
    {
      type: 'numeric',
      key: 'field',
      label: 'Band A',
      default: 'Near infrared'
    },
    {type: 'numeric', key: 'second', label: 'Band B', default: 'Red'},
    noDataField,
    {
      type: 'boolean',
      key: 'median',
      label: 'Smooth with a median filter',
      default: false
    },
    {
      type: 'boolean',
      key: 'classify',
      label: 'Classify values above a threshold',
      default: false
    },
    {
      type: 'number',
      key: 'threshold',
      label: 'Threshold',
      default: 0.3,
      when: {key: 'classify', value: true}
    }
  ],
  validate: (_, values) =>
    values['field'] === values['second'] ? 'Choose two different bands.' : undefined,
  run(input) {
    return withDevice(input, async (device, grid) => {
      const [{createRasterAnalysisSession}, {Buffer}, {gridMetadata}] = await Promise.all([
        import('../../raster/pipeline'),
        import('@luma.gl/core/api'),
        import('./gpu/raster-graph')
      ]);
      const {values} = input;
      const operation = bandOperations.find(item => item.value === values['operation'])?.value;
      if (!operation) throw new Error('Choose a valid raster operation.');
      const noDataValue = getNoDataValue(input);
      const first = packRasterBand(input, grid, 'field', noDataValue);
      const second = packRasterBand(input, grid, 'second', noDataValue);
      const source = device.createBuffer({
        usage: Buffer.STORAGE,
        data: first
      });
      const resources: OwnedResource[] = [source];
      return useRasterResources('Spectral indices and band math', resources, async () => {
        const operand = device.createBuffer({usage: Buffer.STORAGE, data: second});
        resources.push(operand);
        const steps: RasterStep[] = [{kind: 'arithmetic', operation, operand}];
        if (values['median']) steps.push({kind: 'rank', radius: 1, noDataPolicy: 'ignore'});
        if (values['classify'])
          steps.push({
            kind: 'conditional',
            comparison: '>',
            threshold: Math.fround(Number(values['threshold']))
          });
        const session = await createRasterAnalysisSession(device, {
          grid: gridMetadata(grid),
          steps
        });
        resources.push(session);
        input.signal.throwIfAborted();
        const frame = {values: source, steps};
        // A masked gap could acquire a value during median filtering. The host map omits it.
        const link = input[surfaceLink];
        const result =
          link && grid.width >= 3 && grid.height >= 3 && grid.rows.every(row => row >= 0)
            ? await submitSurface(link, device, input.signal, encoder =>
                session.encode(encoder, frame)
              )
            : session.run(frame);
        const data = await readFloat32Buffer(result.values, input.signal, grid.rows.length);
        const field = values['classify']
          ? 'Mask'
          : operation === 'normalizedDifference'
            ? 'Normalized difference'
            : 'Band result';
        const detail =
          operation +
          ' · ' +
          values['field'] +
          ' and ' +
          values['second'] +
          (values['median'] ? ' · median 3 × 3' : '') +
          (values['classify'] ? ' · above ' + values['threshold'] : '');
        return rasterResult(
          input,
          grid,
          field,
          field,
          {[field]: data},
          detail,
          values['classify'] ? 'Ocean' : 'Viridis'
        );
      });
    });
  }
};
