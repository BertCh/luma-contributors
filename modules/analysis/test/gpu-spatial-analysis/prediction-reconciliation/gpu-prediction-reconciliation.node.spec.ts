// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {
  addGPUPredictionReconciliationPolygonInput,
  GPUPredictionReconciliation,
  getGPUPredictionReconciliationParameterValues,
  getGPUPredictionReconciliationRasterParameterValues,
  type GPUPredictionReconciliationProps
} from '../../../src/gpu-spatial-analysis/prediction-reconciliation/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {getReservedWGSLWords} from '../spatial-join/wgsl-reserved-words';
import {
  createReconciliationProps,
  type ReconciliationTestFormat,
  type TestZoneMode
} from './prediction-reconciliation-fixture';
import {
  NO_ROW,
  POLYGON_ZONES,
  RASTER_GRID,
  RECONCILIATION_SCENE,
  polygonZone,
  rasterZone,
  referenceReconciliation
} from './prediction-reconciliation-reference';

function createFixture(zoneMode?: TestZoneMode) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends ReconciliationTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = createReconciliationProps(RECONCILIATION_SCENE, view, view, zoneMode);
  return {device, graph, view, props};
}

describe('GPUPredictionReconciliation', () => {
  it('distinguishes displacement, shape, asymmetric area coverage, omission and commission', () => {
    const result = referenceReconciliation(RECONCILIATION_SCENE);
    expect(result.summary).toEqual({
      counts: [4, 1, 2],
      changeCounts: [2, 2],
      metrics: [4 / 5, 4 / 6, 4 / 7]
    });
    expect(result.reference.map(row => row.flags)).toEqual([4, 8, 12, 1, 0]);
    expect(result.reference[0].metrics).toEqual([0.75, 0.75, 0.6]);
    expect(result.reference[1].metrics).toEqual([0.5, 1, 0.5]);
    expect(result.reference[2].metrics).toEqual([1, 4 / 9, 4 / 9]);
    expect(result.reference[2].distances).toEqual([1, Math.SQRT2]);
    expect(result.reference[3].metrics).toEqual([0, NaN, 0]);
    expect(result.prediction[0].metrics).toEqual([NaN, 0, 0]);
    const strict = referenceReconciliation(RECONCILIATION_SCENE, {
      shiftDistance: 1,
      shapeDistance: 1
    });
    expect(strict.reference.map(row => row.flags)).toEqual([0, 0, 8, 1, 0]);
  });

  it('assigns matches using the reference zone, breaking polygon ties by row', () => {
    const result = referenceReconciliation(RECONCILIATION_SCENE, {
      getZone: polygonZone,
      zoneCount: POLYGON_ZONES.length
    });
    expect(result.prediction.map(row => row.zone)).toEqual([3, 1, 0, 2, NO_ROW, NO_ROW]);
    expect(result.zones.map(zone => zone.counts)).toEqual([
      [1, 0, 0],
      [1, 0, 0],
      [1, 1, 0],
      [0, 0, 1],
      [0, 0, 0]
    ]);
    const raster = referenceReconciliation(RECONCILIATION_SCENE, {
      getZone: rasterZone,
      zoneCount: 5
    });
    expect(raster.prediction.map(row => row.zone)).toEqual([NO_ROW, 1, 0, 2, NO_ROW, NO_ROW]);
    expect(raster.zones[2].metrics).toEqual([0.5, 1, 0.5]);
    expect(raster.zones[3].metrics).toEqual([NaN, NaN, NaN]);
    expect(rasterZone([2, 1], 'area')).toBe(0);
    expect(rasterZone([2, 1], 'point')).toBe(1);
  });

  it('checks both parameter packs and preserves the signed, sheared forward affine', () => {
    expect(() =>
      getGPUPredictionReconciliationParameterValues({maximumUnshiftedDistance: -1})
    ).toThrow(/GPUPredictionReconciliation maximumUnshiftedDistance.*\[0, 4000000000000\]/);
    expect(() =>
      getGPUPredictionReconciliationParameterValues({maximumUnreshapedDistance: NaN})
    ).toThrow(/GPUPredictionReconciliation maximumUnreshapedDistance.*\[0, 4000000000000\]/);
    expect(() =>
      getGPUPredictionReconciliationParameterValues({conflation: {minimumMatchScore: 2}})
    ).toThrow(
      'GPUPredictionReconciliation conflation.minimumMatchScore must be a finite number in [0, 1]; received 2'
    );
    expect(Array.from(getGPUPredictionReconciliationRasterParameterValues(RASTER_GRID))).toEqual([
      -3.5,
      5,
      4,
      1,
      0,
      -2,
      ...Array(12).fill(0)
    ]);
    // A float64 coefficient with bits beyond two float32 words needs a third word.
    const axis = 1 + 2 ** -25 + 2 ** -52;
    const words = getGPUPredictionReconciliationRasterParameterValues({
      affine: [axis, 0, 0, 0, 1, 0]
    });
    expect(words[2]).toBe(1);
    expect(words[8]).toBe(2 ** -25);
    expect(words[14]).toBe(2 ** -52);
    expect(() =>
      getGPUPredictionReconciliationRasterParameterValues({affine: [1, 1, 0, 1, 1, 0]})
    ).toThrow(/GPUPredictionReconciliation grid.affine must have a nonzero determinant/);
    expect(() =>
      getGPUPredictionReconciliationRasterParameterValues({affine: [1, 0, 2 ** 61, 0, 1, 0]})
    ).toThrow(/GPUPredictionReconciliation grid.affine origin x.*finite/);
    expect(() =>
      getGPUPredictionReconciliationRasterParameterValues({affine: [1, 0, 0, 0, 2 ** 42, 0]})
    ).toThrow(/GPUPredictionReconciliation grid.affine forward axes.*magnitude/);
  });

  it('refuses invalid capacities, view layouts, aliases and unsupported status destinations', () => {
    const {device, props, view} = createFixture();
    try {
      const refuse = (overrides: Partial<GPUPredictionReconciliationProps>, message: RegExp) =>
        expect(() => new GPUPredictionReconciliation({...props, ...overrides})).toThrow(message);
      refuse(
        {candidateCapacity: 0},
        /GPUPredictionReconciliation candidateCapacity.*\[1, 262144\]/
      );
      refuse({maximumIterations: 257}, /GPUPredictionReconciliation maximumIterations.*\[0, 256\]/);
      refuse(
        {maximumVerticesPerFeature: 2},
        /GPUPredictionReconciliation maximumVerticesPerFeature.*\[3, 64\]/
      );
      refuse(
        {
          prediction: {...props.prediction, featureOffsets: view('large', 'uint32', 16386)}
        },
        /GPUPredictionReconciliation prediction feature count.*16384/
      );
      refuse(
        {
          parameters: view('short-parameters', 'float32', 1)
        },
        /GPUPredictionReconciliation parameters must have 11 rows/
      );
      refuse(
        {
          predictionStatus: {complete: view('long-complete', 'uint32', 2)}
        },
        /GPUPredictionReconciliation predictionStatus.complete must have 1 rows/
      );
      refuse(
        {
          output: {
            ...props.output,
            summary: {...props.output.summary, validity: view('long-summary', 'uint32', 2)}
          }
        },
        /GPUPredictionReconciliation output.summary.validity must have 1 rows/
      );
      refuse(
        {
          output: {
            ...props.output,
            reference: {
              ...props.output.reference,
              metrics: view(
                'wrong-metrics',
                'uint32x3',
                5
              ) as unknown as typeof props.output.reference.metrics
            }
          }
        },
        /GPUPredictionReconciliation output.reference.metrics.*float32x3/
      );
      refuse(
        {
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              overflow: view('unwritten', 'uint32', 1)
            } as typeof props.output.status
          }
        },
        /GPUPredictionReconciliation output.status.overflow has no writer/
      );
      refuse(
        {
          output: {
            ...props.output,
            summary: {...props.output.summary, validity: props.output.status.complete}
          }
        },
        /GPUPredictionReconciliation .*aligned binding byte ranges must not overlap/
      );
      refuse(
        {
          output: {
            ...props.output,
            summary: {...props.output.summary, validity: props.predictionStatus!.complete!}
          }
        },
        /GPUPredictionReconciliation outputs must not share buffers with inputs/
      );
      refuse(
        {output: {...props.output, zones: props.output.summary}},
        /GPUPredictionReconciliation output.zones must be supplied exactly when zones is supplied/
      );
      refuse(
        {
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
        },
        /GPUPredictionReconciliation does not support longitude-latitude coordinates/
      );
    } finally {
      device.destroy();
    }
  });

  it('adds a feature-level identity offset view and preserves the live polygon-to-ring prefix', () => {
    const {device, graph, view} = createFixture();
    try {
      const positions = view('polygonizer-positions', 'float32x2', 10);
      const polygonOffsets = view('polygonizer-polygon-offsets', 'uint32', 4);
      const ringOffsets = view('polygonizer-ring-offsets', 'uint32', 3);
      const status = {complete: view('polygonizer-complete', 'uint32', 1)};
      const polygonizer = {positions, polygonOffsets, ringOffsets, status};
      expect(() =>
        addGPUPredictionReconciliationPolygonInput(graph, 'polygonizer', 4, polygonizer)
      ).toThrow(/GPUPredictionReconciliation polygonCount.*\[0, 3\]/);
      const adapted = addGPUPredictionReconciliationPolygonInput(
        graph,
        'polygonizer',
        1,
        polygonizer
      );
      expect(adapted.prediction.featureOffsets.length).toBe(2);
      expect(adapted.prediction.polygonOffsets.length).toBe(2);
      expect(adapted.prediction.polygonOffsets.buffer).toBe(polygonOffsets.buffer);
      expect(adapted.prediction.ringOffsets).toBe(ringOffsets);
      expect(adapted.predictionStatus).toBe(status);
    } finally {
      device.destroy();
    }
  });

  it('validates raster shapes and polygon candidate capacity', () => {
    const raster = createFixture('area');
    const polygons = createFixture('polygons');
    try {
      const zones = raster.props.zones!;
      if (zones.kind !== 'raster') throw new Error('Expected raster fixture');
      const construct = (overrides: Partial<typeof zones>) => () =>
        new GPUPredictionReconciliation({...raster.props, zones: {...zones, ...overrides}});
      expect(construct({grid: {...zones.grid, width: 0}})).toThrow(
        /GPUPredictionReconciliation zones.grid.width.*\[1, 16777216\]/
      );
      expect(construct({grid: {...zones.grid, width: 2 ** 24}})).toThrow(
        /GPUPredictionReconciliation zones.grid cell count.*16777216/
      );
      expect(construct({zoneCount: 0})).toThrow(
        /GPUPredictionReconciliation zones.zoneCount.*16384/
      );
      expect(
        construct({
          grid: {...zones.grid, pixelInterpretation: 'edge' as never}
        })
      ).toThrow(/GPUPredictionReconciliation zones.grid.pixelInterpretation must be area or point/);
      expect(construct({band: {...zones.band, id: ''}})).toThrow(
        /GPUPredictionReconciliation zones.band.id must be a nonempty string/
      );
      expect(construct({band: {...zones.band, format: 'sint32' as never}})).toThrow(
        /GPUPredictionReconciliation zones.band must use a uint32 storage buffer/
      );
      expect(construct({band: {...zones.band, noDataValue: -1}})).toThrow(
        /GPUPredictionReconciliation zones.band.noDataValue.*4294967295/
      );
      expect(construct({band: {...zones.band, scale: 2}})).toThrow(
        /GPUPredictionReconciliation zones.band scale and offset must be 1 and 0/
      );
      expect(
        construct({band: {...zones.band, validity: raster.view('short-validity', 'uint32', 1)}})
      ).toThrow(/GPUPredictionReconciliation zones.band.validity must have 54 rows/);
      expect(construct({parameters: raster.view('short-affine', 'float32', 1)})).toThrow(
        /GPUPredictionReconciliation zones.parameters must have 18 rows/
      );
      const polygonZones = polygons.props.zones!;
      if (polygonZones.kind !== 'polygons') throw new Error('Expected polygon fixture');
      expect(
        () =>
          new GPUPredictionReconciliation({
            ...polygons.props,
            zones: {...polygonZones, candidateCapacity: 0}
          })
      ).toThrow(/GPUPredictionReconciliation zones.candidateCapacity.*\[1, 262144\]/);
      expect(
        () =>
          new GPUPredictionReconciliation({
            ...polygons.props,
            zones: {
              ...polygonZones,
              geometry: {
                ...polygonZones.geometry,
                featureOffsets: polygons.view('oversized-zones', 'uint32', 16386)
              }
            }
          })
      ).toThrow(/GPUPredictionReconciliation zones.geometry feature count.*16384/);
      expect(
        () =>
          new GPUPredictionReconciliation({
            ...raster.props,
            output: {...raster.props.output, zones: undefined}
          })
      ).toThrow(
        /GPUPredictionReconciliation output.zones must be supplied exactly when zones is supplied/
      );
    } finally {
      raster.device.destroy();
      polygons.device.destroy();
    }
  });

  it.each([
    'area',
    'polygons'
  ] as const)('snapshots bindings and declares bounded %s kernels', zoneMode => {
    const {device, graph, props, view} = createFixture(zoneMode);
    try {
      const contributor = new GPUPredictionReconciliation(props);
      // No overflow view is supplied by the fixture.
      expect(contributor.props.predictionStatus?.complete).toBe(props.predictionStatus?.complete);
      const originalOutput = props.output.reference.zoneRows;
      const originalStorage = contributor.props.zones;
      props.output.reference.zoneRows = view('replacement-zone-rows', 'uint32', 5);
      props.maximumVerticesPerFeature = 3;
      props.maximumIterations = 0;
      if (props.zones?.kind === 'raster') props.zones.grid.width = 1;
      if (props.zones?.kind === 'polygons') props.zones.candidateCapacity = 1;
      expect(contributor.props.output.reference.zoneRows).toBe(originalOutput);
      expect(contributor.maximumIterations).toBe(8);
      if (originalStorage?.kind === 'raster') expect(originalStorage.grid.width).toBe(18);
      if (originalStorage?.kind === 'polygons') expect(originalStorage.candidateCapacity).toBe(24);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      expect(
        nodes.some(node => node.id.startsWith('GPUPredictionReconciliation-count-events-'))
      ).toBe(true);
      if (zoneMode === 'polygons') {
        expect(
          nodes.some(node => node.id.startsWith('GPUPredictionReconciliation-polygon-zones-'))
        ).toBe(true);
      }
      const sources = getParsedKernelSources(nodes);
      expect(sources.get('GPUPredictionReconciliation-publish-summary')).toContain(
        'control[controlOffset + GLOBAL_VALID]'
      );
      expect(sources.get('GPUPredictionReconciliation-publish-zones')).toContain(
        'control[controlOffset + ZONES_VALID]'
      );
      expect(sources.get('GPUPredictionReconciliation-measure-reference')).toContain(
        'MAXIMUM_VERTICES: u32 = 8u'
      );
      expect(sources.get('GPUPredictionReconciliation-classify')).toContain(
        'zoneForRow(referenceRow)'
      );
      expect(sources.get('GPUPredictionReconciliation-make-summary-keys')).toContain(
        'opposite != NO_ROW && index < PREDICTION_COUNT'
      );
      for (const {id, operation, source} of sources.configurations) {
        if (operation !== 'GPUPredictionReconciliation') continue;
        expect(getReservedWGSLWords(source), id).toEqual([]);
        expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
      }
    } finally {
      device.destroy();
    }
  });
});
