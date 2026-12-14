// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import type {GPUSQLQuery} from '@luma.gl/graph/gpu-sql';
import {selectionParameterKey, type ResidentSelection} from '../dataframe/selection';
import type {CommandEncoder, Device} from '@luma.gl/core/api';
import {DataType, Precision, type Table} from 'apache-arrow';
import {usePipeline, type PipelineOptions} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {destroyResources, rollbackResources, type OwnedResource} from '../core/resources';
import type {
  IDWInput,
  IDWResult,
  InterpolationSetup,
  KrigingInput,
  KrigingResult
} from '../interpolation/session';
import type {TerrainInput, TerrainResult} from '../terrain/terrain';
import {createMapRangeSession, type MapRangeSettings} from './gpu-filter';
import {
  createResidentPoints,
  type ResidentPointOptions,
  type ResidentPoints
} from './resident-points';

export type ResidentInterpolationSetup = ResidentPointOptions &
  Omit<InterpolationSetup, 'sampleCount' | 'masked'> & {
    /** Immutable input. Replace the table on edits. All extents use the stored XY frame. */
    table: Table;
    /** IDW by default. Kriging requires a variogram in the frame settings. */
    method?: 'idw' | 'kriging';
    /** Borrowed SQL projection over the same input rows in original Arrow order. */
    selectionQuery?: GPUSQLQuery;
    /** Require non-null observations in this SQL projection alongside GeoArrow validity. */
    selectionField?: string;
    /** Numeric or timestamp field for GPU brushing. Nulls and nonfinite entries are excluded. */
    rangeColumn?: string;
    /** Optional second range. It filters rows only when range.secondary is supplied. */
    secondaryRangeColumn?: string;
    /** Compile slope, aspect and hillshade with the same grid as the predictions. */
    terrain?: boolean;
  };

export type ResidentInterpolationInput = {
  settings: IDWInput['settings'] | KrigingInput['settings'];
  range?: MapRangeSettings;
  terrain?: Pick<TerrainInput, 'azimuthDegrees' | 'altitudeDegrees' | 'zFactor'>;
};

export type ResidentInterpolationResult = (IDWResult | KrigingResult) &
  Pick<ResidentPoints, 'frame' | 'precision' | 'producerStatus'> & {
    /** Row-aligned flags and a compact prefix of original Arrow row IDs. */
    selection?: ResidentSelection;
    terrain?: TerrainResult;
  };

const NAME = 'Resident interpolation';

function getRangeColumn(table: Table, name: string) {
  const column = table.getChild(name);
  if (
    !column ||
    table.schema.fields.filter(field => field.name === name).length !== 1 ||
    !(
      DataType.isFloat(column.type) ||
      (DataType.isInt(column.type) && column.type.bitWidth <= 32) ||
      DataType.isTimestamp(column.type) ||
      DataType.isDate(column.type)
    )
  )
    throw new Error('Choose a unique numeric or timestamp range column.');
  const Values =
    DataType.isFloat(column.type) && column.type.precision === Precision.SINGLE
      ? Float32Array
      : Float64Array;
  const values = new Values(table.numRows);
  for (let row = 0; row < values.length; row++) values[row] = column.get(row) ?? NaN;
  return {
    values,
    exact: DataType.isTimestamp(column.type) || DataType.isDate(column.type)
  };
}

async function createTerrain(device: Device, setup: InterpolationSetup) {
  const [{createTerrainSession}, {makeGPURasterMetadata}] = await Promise.all([
    import('../terrain/terrain'),
    import('@luma-contributors/analysis/raster-analysis')
  ]);
  const {
    width,
    height,
    bounds: [west, south, east, north]
  } = setup;
  return createTerrainSession(device, {
    grid: makeGPURasterMetadata({
      width,
      height,
      cellSize: [(east - west) / width, (north - south) / height],
      origin: [west, north],
      rowDirection: 'south'
    }),
    cellSizeMode: setup.geographic ? 'geographic' : 'uniform'
  });
}

/** Bind one immutable Arrow table to a reusable range, prediction and optional terrain graph. */
export async function createResidentInterpolationSession(
  device: Device,
  setup: ResidentInterpolationSetup
) {
  const {
    table,
    rangeColumn,
    secondaryRangeColumn,
    selectionQuery,
    selectionField,
    terrain,
    method = 'idw',
    ...options
  } = setup;
  const resources: OwnedResource[] = [];
  function own<Resource extends OwnedResource>(resource: Resource) {
    resources.push(resource);
    return resource;
  }
  try {
    if (method !== 'idw' && method !== 'kriging') throw new Error('Choose IDW or kriging.');
    if (selectionField !== undefined && !selectionQuery)
      throw new Error('A selectionField requires a selectionQuery.');
    if (secondaryRangeColumn !== undefined && rangeColumn === undefined)
      throw new Error('Specify a primary rangeColumn before adding a secondary range.');
    options.bounds = [...options.bounds];
    if (options.indexBounds) options.indexBounds = [...options.indexBounds];
    if (options.indexGridSize) options.indexGridSize = [...options.indexGridSize];
    const points = own(await createResidentPoints(device, table, options));
    if (options.geographic && points.frame.localOrigin.some(value => value !== 0))
      throw new Error('Geographic interpolation requires unshifted longitude and latitude.');
    let range: Awaited<ReturnType<typeof createMapRangeSession>> | undefined;
    const primary = rangeColumn === undefined ? undefined : getRangeColumn(table, rangeColumn);
    const secondary =
      secondaryRangeColumn === undefined
        ? undefined
        : secondaryRangeColumn === rangeColumn
          ? primary
          : getRangeColumn(table, secondaryRangeColumn);
    if (primary) {
      range = own(
        await createMapRangeSession(device, {
          values: primary.values,
          selectionQuery,
          selectionField,
          secondaryValues: secondary?.values,
          mask: points.mask
        })
      );
    } else if (selectionQuery) {
      range = own(
        await createMapRangeSession(device, {
          rowCount: points.sampleCount,
          selectionQuery,
          selectionField,
          mask: points.mask
        })
      );
    }
    const {createIDWSession, createKrigingSession} = await import('../interpolation/session');
    const grid = {
      ...options,
      sampleCount: points.sampleCount,
      masked: points.masked || Boolean(range)
    };
    const kriging =
      method === 'kriging' ? own(await createKrigingSession(device, grid)) : undefined;
    const idw = method === 'idw' ? own(await createIDWSession(device, grid)) : undefined;
    const derivatives = terrain ? own(await createTerrain(device, grid)) : undefined;
    let destroyed = false;
    let encoding = false;
    let generation = 0;

    /** Submit before reusing the session, releasing its inputs or reading its outputs. */
    function encode(
      encoder: CommandEncoder,
      input: ResidentInterpolationInput
    ): ResidentInterpolationResult {
      if (destroyed || device.isLost || encoder.device !== device)
        throw new Error(NAME + ' requires a live session and encoder on the same device.');
      if (encoding) throw new Error(NAME + ' is already encoding.');
      encoding = true;
      const current = ++generation;
      try {
        if (!range && input.range) throw new Error('Specify a rangeColumn to brush points.');
        if (!derivatives && input.terrain) throw new Error('Enable terrain in the session setup.');
        const {settings} = input;
        const rangeSettings = input.range ?? {};
        const selected = range?.encode(encoder, {
          ...rangeSettings,
          ...(primary?.exact && {exact: true}),
          ...(secondary?.exact &&
            rangeSettings.secondary && {
              secondary: {...rangeSettings.secondary, exact: true}
            })
        });
        const columns = {
          positions: points.positions,
          values: points.values,
          mask: selected?.mask ?? points.mask
        };
        let prediction: IDWResult | KrigingResult;
        if ('variogram' in settings) {
          if (!kriging) throw new Error('Choose kriging to use a variogram.');
          prediction = kriging.encode(encoder, {...columns, settings});
        } else {
          if (!idw) throw new Error('Kriging requires a variogram.');
          prediction = idw.encode(encoder, {...columns, settings});
        }
        const relief = derivatives?.encode(encoder, {
          ...input.terrain,
          elevation: prediction.values,
          retainElevation: prediction.retain
        });
        function isCurrent() {
          return !destroyed && !device.isLost && generation === current;
        }
        // Terrain already pins the prediction. A range result also owns the row IDs and count.
        function retain() {
          const leases: OwnedResource[] = [];
          try {
            leases.push({destroy: (relief ?? prediction).retain()});
            if (selected) leases.push({destroy: selected.retain()});
          } catch (error) {
            rollbackResources(NAME, leases, error, 'retain');
          }
          return () => destroyResources(NAME, leases.splice(0));
        }
        return {
          ...prediction,
          frame: points.frame,
          precision: points.precision,
          producerStatus: points.producerStatus,
          terrain: relief && {...relief, isCurrent},
          selection: selected,
          retain,
          isCurrent
        };
      } finally {
        encoding = false;
      }
    }

    return {
      encode,
      run(input: ResidentInterpolationInput) {
        const encoder = device.createCommandEncoder();
        try {
          const result = encode(encoder, input);
          device.submit(encoder.finish());
          return result;
        } catch (error) {
          encoder.destroy();
          throw error;
        }
      },
      destroy() {
        if (destroyed) return;
        if (encoding) throw new Error(NAME + ' cannot retire during encoding.');
        destroyed = true;
        destroyResources(NAME, resources.splice(0));
      }
    };
  } catch (error) {
    rollbackResources(NAME, resources, error);
  }
}

export const residentInterpolationPipeline = definePipeline<
  ResidentInterpolationSetup,
  ResidentInterpolationInput,
  ResidentInterpolationResult
>({
  create: createResidentInterpolationSession,
  setupKey: setup => [
    setup.table,
    setup.geometryColumn,
    setup.valueColumn,
    setup.maskColumn,
    setup.rangeColumn,
    setup.selectionQuery,
    setup.selectionField,
    setup.secondaryRangeColumn,
    setup.localOrigin?.[0],
    setup.localOrigin?.[1],
    setup.frame,
    setup.precision,
    setup.maximumAbsoluteError,
    setup.width,
    setup.height,
    ...setup.bounds,
    ...(setup.indexBounds ?? setup.bounds),
    setup.indexGridSize?.[0],
    setup.indexGridSize?.[1],
    setup.maximumNeighborCount,
    Boolean(setup.geographic),
    setup.method ?? 'idw',
    Boolean(setup.crossValidation),
    Boolean(setup.diagnostics),
    Boolean(setup.terrain)
  ],
  inputKey({settings, range, terrain}) {
    const model =
      'variogram' in settings
        ? [
            'kriging',
            settings.variogram.model,
            settings.variogram.nugget,
            settings.variogram.sill,
            settings.variogram.range
          ]
        : ['idw', settings.power, settings.taper];
    return [
      settings.searchRadius,
      settings.neighborCount,
      settings.minimumNeighborCount,
      ...model,
      Boolean(range),
      ...selectionParameterKey(range?.parameters),
      range?.minimum,
      range?.maximum,
      range?.excludeMinimum,
      range?.excludeMaximum,
      Boolean(range?.exact),
      Boolean(range?.secondary),
      range?.secondary?.minimum,
      range?.secondary?.maximum,
      range?.secondary?.excludeMinimum,
      range?.secondary?.excludeMaximum,
      Boolean(range?.secondary?.exact),
      Boolean(terrain),
      terrain?.zFactor,
      terrain?.altitudeDegrees,
      terrain?.azimuthDegrees
    ];
  }
});

/** Subscribe inside Analysis or AnalysisDeckGL. The result can feed RasterMap directly. */
export function useResidentInterpolation(
  setup: ResidentInterpolationSetup,
  input: ResidentInterpolationInput,
  options?: PipelineOptions
) {
  return usePipeline(residentInterpolationPipeline, setup, input, options);
}
