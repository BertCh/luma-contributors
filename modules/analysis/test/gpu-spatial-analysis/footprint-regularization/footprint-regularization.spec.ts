// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUFootprintRegularizationParameterValues,
  GPUFootprintRegularization
} from '../../../src/gpu-spatial-analysis/footprint-regularization/index';
import {FOOTPRINT_STATUS_FIELDS} from '../../../src/gpu-spatial-analysis/footprint-regularization/footprint-regularization-parameters';
import {getGPULineSimplificationParameterValues} from '../../../src/gpu-spatial-analysis/line-simplification/index';
import {
  addGPUPredictionReconciliationPolygonInput,
  getGPUPredictionReconciliationParameterValues,
  GPUPredictionReconciliation
} from '../../../src/gpu-spatial-analysis/prediction-reconciliation/index';
import {GPURasterMaskPolygonSimplification} from '../../../src/gpu-spatial-analysis/raster-mask-polygon-simplification/index';
import {MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS} from '../../../src/gpu-spatial-analysis/raster-mask-polygon-simplification/mask-polygon-simplification-nodes';
import {GPURasterMaskPolygons} from '../../../src/raster-analysis/mask-polygons/gpu-raster-mask-polygons';
import {MASK_POLYGON_STATUS_FIELDS} from '../../../src/raster-analysis/mask-polygons/mask-polygons-kernels';
import {getGPURasterMaskPolygonsParameterValues} from '../../../src/raster-analysis/mask-polygons/mask-polygons-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  ALREADY_ORTHOGONAL,
  COLLAPSED_HOLE,
  CROSSING_HOLES,
  CROSSED,
  NONORTHOGONAL,
  NOISY_HOLE,
  NOISY_SHELL,
  OUTSIDE_AFTER_SNAP,
  RECTANGLE,
  SETTINGS,
  TIGHT_AREA,
  UNEQUAL_SIDES,
  footprintChanged,
  maximumBearingChange,
  packFootprints,
  rotate,
  signedArea,
  squareQuadrilateralsOnCPU,
  subdivideBottom,
  tiltedTrapezoid,
  type Footprint,
  type Point
} from './footprint-reference';

const SENTINEL = 0x42424242;
const GPU_POSITION_TOLERANCE = 0.0001;

type TestFormat = 'uint32' | 'uint32x2' | 'uint32x3' | 'float32' | 'float32x2' | 'float32x3';
const ELEMENTS_PER_ROW: Record<TestFormat, number> = {
  uint32: 1,
  uint32x2: 2,
  uint32x3: 3,
  float32: 1,
  float32x2: 2,
  float32x3: 3
};

function createTestGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function allocate<Format extends TestFormat>(
    name: string,
    format: Format,
    rows: number,
    prefix = 0
  ) {
    const buffer = createOutputBuffer(device, ELEMENTS_PER_ROW[format] * (rows + prefix));
    buffers.push(buffer);
    const imported = importGraphBuffer(graph, name, buffer, format);
    const view = graph.createDataView(imported.buffer, {
      format,
      length: rows,
      byteOffset: 4 * prefix * ELEMENTS_PER_ROW[format]
    });
    return {buffer, view};
  }
  function packedParameters(name: string, values: Float32Array) {
    const allocation = allocate(name, 'float32', values.length, 1);
    allocation.buffer.write(values, 4);
    return allocation;
  }
  function allocateStatus<Name extends string>(name: string, fields: readonly Name[]) {
    const {buffer, view} = allocate(name, 'uint32', fields.length);
    const views = Object.fromEntries(
      fields.map((field, index) => [
        field,
        graph.createDataView(view.buffer, {format: 'uint32', length: 1, byteOffset: 4 * index})
      ])
    ) as Record<Name, GraphDataView<'uint32'>>;
    return {buffer, views};
  }
  function allocateSeparateStatus<Name extends string>(name: string, fields: readonly Name[]) {
    return Object.fromEntries(
      fields.map(field => [field, allocate(`${name}-${field}`, 'uint32', 1).view])
    ) as Record<Name, GraphDataView<'uint32'>>;
  }
  return {
    graph,
    allocate,
    packedParameters,
    allocateStatus,
    allocateSeparateStatus,
    destroy: () => buffers.forEach(buffer => buffer.destroy())
  };
}

function allocatePolygonData(
  {allocate}: ReturnType<typeof createTestGraph>,
  prefix: string,
  capacities: {polygons: number; rings: number; vertices: number}
) {
  const positions = allocate(`${prefix}-positions`, 'float32x2', capacities.vertices);
  return {
    positions,
    views: {
      positions: positions.view,
      polygonOffsets: allocate(`${prefix}-polygons`, 'uint32', capacities.polygons + 1).view,
      ringOffsets: allocate(`${prefix}-rings`, 'uint32', capacities.rings + 1).view,
      polygonClassValue: allocate(`${prefix}-classes`, 'uint32', capacities.polygons).view,
      sourceFeatureRows: allocate(`${prefix}-rows`, 'uint32', capacities.polygons).view
    }
  };
}

it('squares live footprints against binary64 and copies rejected geometry word for word across replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = createTestGraph(device);
  let compiled: ReturnType<(typeof test.graph)['compile']> | undefined;
  try {
    const {graph, allocate, packedParameters, allocateStatus} = test;
    const polygonCapacity = 8;
    const ringCapacity = 12;
    const vertexCapacity = 96;
    const inputPositions = allocate('input-positions', 'float32x2', vertexCapacity, 1);
    const inputRings = allocate('input-rings', 'uint32', ringCapacity + 1, 1);
    const inputPolygons = allocate('input-polygons', 'uint32', polygonCapacity + 1, 1);
    const classes = allocate('classes', 'uint32', polygonCapacity);
    const rows = allocate('source-rows', 'uint32', polygonCapacity);
    const ids = allocate('source-ids', 'uint32', polygonCapacity);
    const inputStatus = allocateStatus('input-status', [
      'count',
      'ringCount',
      'vertexCount',
      'complete',
      'overflow',
      'inputIncomplete',
      'candidateOverflow',
      'converged',
      'iterationLimitReached'
    ]);
    const outputStatus = allocateStatus('output-status', FOOTPRINT_STATUS_FIELDS);
    const positions = allocate('output-positions', 'float32x2', vertexCapacity, 1);
    const regularized = allocate('regularized', 'uint32', polygonCapacity);
    const output = {
      positions: positions.view,
      regularized: regularized.view,
      status: outputStatus.views
    };
    const parameters = packedParameters(
      'square-parameters',
      getGPUFootprintRegularizationParameterValues(SETTINGS)
    );
    const producer = new GPUFootprintRegularization({
      input: {
        positions: inputPositions.view,
        ringOffsets: inputRings.view,
        polygonOffsets: inputPolygons.view,
        sourceFeatureRows: rows.view,
        sourceFeatureIds: ids.view,
        polygonClassValue: classes.view,
        status: inputStatus.views
      },
      parameters: parameters.view,
      output
    });
    graph.add(producer);

    const single: Footprint = [NOISY_SHELL.map(rotate)];
    const courtyard: Footprint = [NOISY_SHELL.map(rotate), NOISY_HOLE.map(rotate)];
    // The closing edge and first edge belong to the same fitted wall.
    const splitWall: Footprint = [
      [[4, 0] as Point, ...NOISY_SHELL.slice(1), NOISY_SHELL[0]].map(rotate)
    ];
    const splitWallReference: Footprint = [
      [[4, 0] as Point, ...RECTANGLE.slice(1), RECTANGLE[0]].map(rotate)
    ];
    const combined = [
      single,
      courtyard,
      NONORTHOGONAL,
      OUTSIDE_AFTER_SNAP,
      CROSSED,
      UNEQUAL_SIDES,
      COLLAPSED_HOLE
    ];
    const atVertexLimit = subdivideBottom(TIGHT_AREA[0], 59);
    const fittedAtVertexLimit = subdivideBottom(RECTANGLE, 59);
    const overVertexLimit = subdivideBottom(TIGHT_AREA[0], 60);
    const angleInside = tiltedTrapezoid(0.1798);
    const angleOutside = tiltedTrapezoid(0.1802);
    compiled = graph.compile();
    const sourceIds = Uint32Array.of(100, 500, 39, 825, 2, 91, 0xffffffff, 0xffffffff);
    ids.buffer.write(sourceIds);
    expect(producer.polygons.sourceFeatureIds).toBe(ids.view);
    expect(producer.polygons.sourceFeatureRows).toBe(rows.view);
    expect(producer.polygons.ringOffsets).toBe(inputRings.view);
    expect(producer.polygons.polygonOffsets).toBe(inputPolygons.view);
    expect(await readUint32(ids.buffer)).toEqual([...sourceIds]);

    for (const [frame, footprints, options] of [
      ['ordinary', combined, {}],
      ['already orthogonal', [ALREADY_ORTHOGONAL], {}],
      ['angle threshold', [angleInside, angleOutside], {maximumDisplacement: 0.75}],
      ['tight area tolerance', [TIGHT_AREA], {areaTolerance: 1e-5}],
      ['crossed source holes', [CROSSING_HOLES], {}],
      ['displacement fallback', [single], {maximumDisplacement: 0.1}],
      ['zero tolerance', [single], {maximumDisplacement: 0}],
      [
        'certified simplification fallback',
        [courtyard],
        {
          candidateOverflow: 1,
          converged: 0,
          iterationLimitReached: 1
        }
      ],
      ['uncertified input', [courtyard], {complete: 0}],
      ['upstream input loss', [courtyard], {inputIncomplete: 1}],
      ['upstream final overflow', [courtyard], {overflow: 1}],
      ['invalid parameters', [single], {invalidParameters: true}],
      ['invalid layout', [single, courtyard], {invalidLayout: true}],
      ['64 stored vertices', [atVertexLimit], {}],
      ['65 stored vertices', [overVertexLimit, single], {}],
      ['cyclic collinear run', [splitWall], {}],
      ['empty replay', [], {}],
      ['recovery', [courtyard, UNEQUAL_SIDES], {}]
    ] as const) {
      const {
        candidateOverflow = 0,
        converged = 1,
        iterationLimitReached = 0,
        complete = 1,
        inputIncomplete = 0,
        overflow = 0,
        invalidLayout = false,
        invalidParameters = false,
        ...settingChanges
      } = options as {
        candidateOverflow?: number;
        converged?: number;
        iterationLimitReached?: number;
        complete?: number;
        inputIncomplete?: number;
        overflow?: number;
        invalidLayout?: boolean;
        invalidParameters?: boolean;
        maximumDisplacement?: number;
        areaTolerance?: number;
      };
      const settings = {...SETTINGS, ...settingChanges};
      const packed = packFootprints(footprints, polygonCapacity, ringCapacity, vertexCapacity);
      if (invalidLayout) {
        // Two polygons claim the same first ring while all live counts still fit.
        packed.polygonOffsets[1] = 0;
      }
      inputPositions.buffer.write(packed.positions, 8);
      inputRings.buffer.write(packed.ringOffsets, 4);
      inputPolygons.buffer.write(packed.polygonOffsets, 4);
      inputStatus.buffer.write(
        Uint32Array.of(
          packed.count,
          packed.ringCount,
          packed.vertexCount,
          complete,
          overflow,
          inputIncomplete,
          candidateOverflow,
          converged,
          iterationLimitReached
        )
      );
      parameters.buffer.write(
        invalidParameters
          ? Float32Array.of(NaN, settings.maximumDisplacement, settings.areaTolerance)
          : getGPUFootprintRegularizationParameterValues(settings),
        4
      );
      positions.buffer.write(new Uint32Array(2 * (vertexCapacity + 1)).fill(SENTINEL));
      regularized.buffer.write(new Uint32Array(polygonCapacity).fill(SENTINEL));

      const incomplete = Number(
        complete !== 1 || overflow !== 0 || inputIncomplete !== 0 || invalidLayout
      );
      const expected = invalidLayout
        ? []
        : footprints.map(footprint => {
            if (incomplete || invalidParameters || settings.maximumDisplacement === 0) {
              return footprint;
            }
            if (footprint === splitWall) {
              return splitWallReference;
            }
            if (footprint === atVertexLimit) {
              return fittedAtVertexLimit;
            }
            return squareQuadrilateralsOnCPU(footprint, settings);
          });
      const expectedFlags = expected.map((result, index) =>
        Number(footprintChanged(footprints[index], result))
      );
      if (frame === 'angle threshold') {
        expect(expectedFlags).toEqual([1, 0]);
      }
      if (frame === 'certified simplification fallback') {
        expect(expectedFlags).toEqual([1]);
      }
      submitGraph(device, compiled);
      const [status, flags, words] = await Promise.all([
        readUint32(outputStatus.buffer),
        readUint32(regularized.buffer),
        readUint32(positions.buffer)
      ]);
      const liveVertexCount = invalidLayout ? 0 : packed.vertexCount;
      expect(status, frame).toEqual([
        expected.length,
        invalidLayout ? 0 : packed.ringCount,
        liveVertexCount,
        1 - incomplete,
        0,
        incomplete,
        Number(expectedFlags.includes(1))
      ]);
      expect(flags, frame).toEqual([
        ...expectedFlags,
        ...Array(polygonCapacity - expected.length).fill(SENTINEL)
      ]);
      expect(words.slice(0, 2), frame).toEqual([SENTINEL, SENTINEL]);
      expect(words.slice(2 + 2 * liveVertexCount), frame).toEqual(
        Array(2 * (vertexCapacity - liveVertexCount)).fill(SENTINEL)
      );
      const outputFloats = new Float32Array(Uint32Array.from(words.slice(2)).buffer);
      const sourceWords = new Uint32Array(packed.positions.buffer);
      let vertex = 0;
      for (const [polygon, rings] of expected.entries()) {
        const areas: {actual: number; source: number}[] = [];
        for (const ring of rings) {
          const actualRing: Point[] = [];
          const sourceRing: Point[] = [];
          for (const reference of [...ring, ring[0]]) {
            const [horizontal, vertical] = outputFloats.subarray(vertex * 2, vertex * 2 + 2);
            if (expectedFlags[polygon] === 0) {
              expect(words.slice(2 + vertex * 2, 4 + vertex * 2), frame).toEqual([
                ...sourceWords.subarray(vertex * 2, vertex * 2 + 2)
              ]);
            } else {
              expect(
                Math.hypot(horizontal - reference[0], vertical - reference[1]),
                frame
              ).toBeLessThan(GPU_POSITION_TOLERANCE);
            }
            actualRing.push([horizontal, vertical]);
            sourceRing.push([packed.positions[vertex * 2], packed.positions[vertex * 2 + 1]]);
            vertex++;
          }
          expect(actualRing[0], frame).toEqual(actualRing.pop());
          sourceRing.pop();
          const actualArea = signedArea(actualRing);
          const sourceArea = signedArea(sourceRing);
          expect(Math.sign(actualArea), frame).toBe(Math.sign(sourceArea));
          expect(Math.abs(actualArea - sourceArea), frame).toBeLessThanOrEqual(
            Math.abs(sourceArea) * Math.fround(settings.areaTolerance)
          );
          if (expectedFlags[polygon] === 1) {
            const angle = maximumBearingChange(sourceRing, actualRing);
            expect(angle, frame).toBeLessThanOrEqual(Math.fround(settings.angleTolerance));
            if (frame === 'angle threshold') {
              expect(angle, frame).toBeGreaterThan(0.1797);
            }
          }
          areas.push({actual: Math.abs(actualArea), source: Math.abs(sourceArea)});
        }
        const filledArea =
          areas[0].actual - areas.slice(1).reduce((sum, area) => sum + area.actual, 0);
        const originalArea =
          areas[0].source - areas.slice(1).reduce((sum, area) => sum + area.source, 0);
        expect(Math.abs(filledArea - originalArea), frame).toBeLessThanOrEqual(
          Math.abs(originalArea) * Math.fround(settings.areaTolerance)
        );
      }
    }
  } finally {
    compiled?.destroy();
    test.destroy();
  }
}, 60_000);

it('keeps a certified mask simplification fallback complete and propagates final truncation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = createTestGraph(device);
  let compiled: ReturnType<(typeof test.graph)['compile']> | undefined;
  try {
    const {graph, allocate, packedParameters, allocateStatus} = test;
    const grid = {
      width: 4,
      height: 4,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    } as const;
    const mask = allocate('fallback-mask', 'uint32', 16);
    // Both classes meet along a stepped shared boundary. Tolerance 0.8 proposes
    // a shortcut and a one-pair topology list overflows on this known mask.
    mask.buffer.write(Uint32Array.of(1, 1, 2, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2));
    const capacities = {polygons: 8, rings: 10, vertices: 80};
    const raw = allocatePolygonData(test, 'fallback-raw', capacities);
    const rawStatus = allocateStatus('fallback-raw-status', MASK_POLYGON_STATUS_FIELDS);
    const polygonized = {
      ...raw.views,
      polygonArea: allocate('fallback-raw-area', 'float32', capacities.polygons).view,
      status: rawStatus.views
    };
    graph.add(
      new GPURasterMaskPolygons({
        grid,
        input: {
          id: 'fallback-mask',
          format: 'uint32',
          storage: {kind: 'buffer', values: mask.view}
        },
        parameters: packedParameters(
          'fallback-polygonizer-settings',
          getGPURasterMaskPolygonsParameterValues({}, grid)
        ).view,
        output: polygonized
      })
    );
    const simplificationParameters = packedParameters(
      'fallback-simplifier-settings',
      getGPULineSimplificationParameterValues({tolerance: 0.8})
    ).view;
    const regularizationParameters = packedParameters(
      'fallback-regularizer-settings',
      getGPUFootprintRegularizationParameterValues(SETTINGS)
    ).view;
    const cases = [
      {name: 'certified', polygonCapacity: capacities.polygons, count: 2, complete: 1, overflow: 0},
      {name: 'truncated', polygonCapacity: 1, count: 1, complete: 0, overflow: 1}
    ].map(({name, polygonCapacity, count, complete, overflow}) => {
      const geometry = allocatePolygonData(test, name, {...capacities, polygons: polygonCapacity});
      const simplifiedStatus = allocateStatus(
        `${name}-simplified-status`,
        MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS
      );
      const simplified = {
        ...geometry.views,
        sourcePolygonArea: allocate(`${name}-source-area`, 'float32', polygonCapacity).view,
        status: simplifiedStatus.views
      };
      graph.add(
        new GPURasterMaskPolygonSimplification({
          id: `${name}-simplifier`,
          input: polygonized,
          parameters: simplificationParameters,
          topologyPairCapacity: 1,
          maximumIterations: 8,
          output: simplified
        })
      );
      const regularizedPositions = allocate(
        `${name}-output-positions`,
        'float32x2',
        capacities.vertices
      );
      const regularizedStatus = allocateStatus(
        `${name}-regularized-status`,
        FOOTPRINT_STATUS_FIELDS
      );
      graph.add(
        new GPUFootprintRegularization({
          id: `${name}-regularizer`,
          input: simplified,
          parameters: regularizationParameters,
          output: {
            positions: regularizedPositions.view,
            regularized: allocate(`${name}-change-flags`, 'uint32', polygonCapacity).view,
            status: regularizedStatus.views
          }
        })
      );
      return {
        count,
        complete,
        overflow,
        geometry,
        simplifiedStatus,
        regularizedPositions,
        regularizedStatus
      };
    });

    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(rawStatus.buffer)).toEqual([2, 2, 2, 2, 14, 14, 0, 1]);
    const originalWords = await readUint32(raw.positions.buffer, 28);
    for (const {
      count,
      complete,
      overflow,
      geometry,
      simplifiedStatus,
      regularizedPositions,
      regularizedStatus
    } of cases) {
      const vertexCount = 7 * count;
      expect(await readUint32(simplifiedStatus.buffer, 11)).toEqual([
        count,
        2,
        count,
        2,
        vertexCount,
        14,
        overflow,
        complete,
        0,
        1,
        0 // upstream input intact, topology pair overflow, original rings selected
      ]);
      expect(await readUint32(regularizedStatus.buffer)).toEqual([
        count,
        count,
        vertexCount,
        complete,
        0,
        overflow,
        0
      ]);
      const originalPrefix = originalWords.slice(0, 2 * vertexCount);
      expect(await readUint32(geometry.positions.buffer, 2 * vertexCount)).toEqual(originalPrefix);
      expect(await readUint32(regularizedPositions.buffer, 2 * vertexCount)).toEqual(
        originalPrefix
      );
    }
  } finally {
    compiled?.destroy();
    test.destroy();
  }
}, 60_000);

it('connects mask simplification, footprint regularization and live reconciliation on one graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const test = createTestGraph(device);
  let compiled: ReturnType<(typeof test.graph)['compile']> | undefined;
  try {
    const {graph, allocate, packedParameters, allocateStatus, allocateSeparateStatus} = test;
    const grid = {
      width: 1,
      height: 1,
      affine: [2, 0.1, 3, 0, 1, 4],
      pixelInterpretation: 'area'
    } as const;
    const classes = allocate('mask', 'uint32', 1);
    const capacity = 2;
    const vertexCapacity = 10;
    const capacities = {polygons: capacity, rings: capacity, vertices: vertexCapacity};
    const polygonized = {
      ...allocatePolygonData(test, 'polygonized', capacities).views,
      polygonArea: allocate('polygonized-area', 'float32', capacity).view,
      status: allocateStatus('polygonized-status', MASK_POLYGON_STATUS_FIELDS).views
    };
    graph.add(
      new GPURasterMaskPolygons({
        grid,
        input: {id: 'mask', format: 'uint32', storage: {kind: 'buffer', values: classes.view}},
        parameters: packedParameters(
          'polygonizer-settings',
          getGPURasterMaskPolygonsParameterValues({noDataValue: 0}, grid)
        ).view,
        output: polygonized
      })
    );
    const simplified = {
      ...allocatePolygonData(test, 'simplified', capacities).views,
      sourcePolygonArea: allocate('simplified-area', 'float32', capacity).view,
      status: allocateStatus('simplified-status', MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS).views
    };
    graph.add(
      new GPURasterMaskPolygonSimplification({
        input: polygonized,
        parameters: packedParameters(
          'simplifier-settings',
          getGPULineSimplificationParameterValues({tolerance: 0})
        ).view,
        maximumIterations: 1,
        output: simplified
      })
    );
    const result = allocate('squared-positions', 'float32x2', vertexCapacity);
    const status = allocateStatus('squared-status', FOOTPRINT_STATUS_FIELDS);
    const squareSettings = packedParameters(
      'squared-settings',
      getGPUFootprintRegularizationParameterValues(SETTINGS)
    );
    const square = new GPUFootprintRegularization({
      input: simplified,
      parameters: squareSettings.view,
      output: {
        positions: result.view,
        regularized: allocate('regularized', 'uint32', capacity).view,
        status: status.views
      }
    });
    graph.add(square);
    expect(square.polygons.sourcePolygonArea).toBe(simplified.sourcePolygonArea);
    const prediction = addGPUPredictionReconciliationPolygonInput(
      graph,
      'square-input',
      square.polygons.status.count,
      square.polygons
    );
    expect(prediction.prediction.positions).toBe(result.view);

    const footprint: Footprint = [
      [
        [3, 4],
        [5, 4],
        [5.1, 5],
        [3.1, 5]
      ]
    ];
    const reference = squareQuadrilateralsOnCPU(footprint);
    expect(reference).not.toBe(footprint);
    const referencePositions = allocate('reference-positions', 'float32x2', 5);
    referencePositions.buffer.write(packFootprints([reference], 1, 1, 5).positions);
    const referenceFeatureOffsets = allocate('reference-features', 'uint32', 2);
    const referencePolygonOffsets = allocate('reference-polygons', 'uint32', 2);
    const referenceRingOffsets = allocate('reference-rings', 'uint32', 2);
    referenceFeatureOffsets.buffer.write(Uint32Array.of(0, 1));
    referencePolygonOffsets.buffer.write(Uint32Array.of(0, 1));
    referenceRingOffsets.buffer.write(Uint32Array.of(0, 5));

    const predictionDistances = allocate('prediction-distances', 'float32x2', capacity);
    const referenceDistances = allocate('reference-distances', 'float32x2', 1);
    function reconciliationColumns(
      prefix: string,
      rows: number,
      distances: GraphDataView<'float32x2'>
    ) {
      return {
        matchRows: allocate(`${prefix}-matches`, 'uint32', rows).view,
        changeFlags: allocate(`${prefix}-changes`, 'uint32', rows).view,
        metrics: allocate(`${prefix}-metrics`, 'float32x3', rows).view,
        distances,
        zoneRows: allocate(`${prefix}-zones`, 'uint32', rows).view,
        validity: allocate(`${prefix}-validity`, 'uint32', rows).view
      };
    }
    const summaryCounts = allocate('reconciliation-counts', 'uint32x3', 1);
    graph.add(
      new GPUPredictionReconciliation({
        ...prediction,
        reference: {
          kind: 'polygons',
          positions: referencePositions.view,
          featureOffsets: referenceFeatureOffsets.view,
          polygonOffsets: referencePolygonOffsets.view,
          ringOffsets: referenceRingOffsets.view
        },
        parameters: packedParameters(
          'reconciliation-settings',
          getGPUPredictionReconciliationParameterValues()
        ).view,
        candidateCapacity: 8,
        output: {
          prediction: reconciliationColumns('prediction', capacity, predictionDistances.view),
          reference: reconciliationColumns('reference', 1, referenceDistances.view),
          summary: {
            counts: summaryCounts.view,
            changeCounts: allocate('summary-changes', 'uint32x2', 1).view,
            metrics: allocate('summary-metrics', 'float32x3', 1).view,
            validity: allocate('summary-validity', 'uint32', 1).view
          },
          status: allocateSeparateStatus('reconciliation-status', [
            'complete',
            'candidateOverflow',
            'invalidCount',
            'unresolvedCount',
            'approximation',
            'iterationCount',
            'converged',
            'iterationLimitReached',
            'inputIncomplete'
          ] as const)
        }
      })
    );
    expect(prediction.predictionCount).toBe(status.views.count);
    compiled = graph.compile();
    for (const [foreground, enableFit] of [
      [1, true],
      [0, true],
      [1, false],
      [1, true]
    ] as const) {
      classes.buffer.write(Uint32Array.of(foreground));
      squareSettings.buffer.write(
        getGPUFootprintRegularizationParameterValues({
          ...SETTINGS,
          maximumDisplacement: enableFit ? SETTINGS.maximumDisplacement : 0
        }),
        4
      );
      submitGraph(device, compiled);
      expect(await readUint32(status.buffer)).toEqual([
        foreground,
        foreground,
        5 * foreground,
        1,
        0,
        0,
        enableFit ? foreground : 0
      ]);
      expect(await readUint32(summaryCounts.buffer)).toEqual([foreground, 1 - foreground, 0]);
      const [, alignedBoundaryDistance] = await readFloat32(predictionDistances.buffer, 2);
      if (!foreground) {
        expect(alignedBoundaryDistance).toBeNaN();
      } else if (enableFit) {
        expect(alignedBoundaryDistance).toBeLessThan(0.001);
      } else {
        expect(alignedBoundaryDistance).toBeGreaterThan(0.01);
      }
    }
  } finally {
    compiled?.destroy();
    test.destroy();
  }
}, 60_000);
