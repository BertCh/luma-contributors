// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPURasterFractionalCoverageParameterValues,
  GPURasterFractionalCategoricalStatistics,
  GPURasterFractionalCoverage,
  GPURasterZonalStatistics,
  makeGPURasterBand
} from '@luma-contributors/analysis/raster-analysis';
import {
  getRasterGridAffineFromSplatGrid,
  getSplatNadirCamera,
  GPU_SPLAT_ATTRIBUTE_RASTER_NO_USABLE_ATTRIBUTE,
  GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE,
  GPU_SPLAT_ATTRIBUTE_RASTER_VALID,
  GPUSplatAttributeRaster
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  addBridgeFrame,
  bridgeFloat,
  bridgeUint,
  expectBridgeNear,
  makeBridgeScene
} from './gpu-splat-bridges-fixture';

it.each([
  'two rows',
  'partial last tile'
] as const)('measures class areas for %s without repacking the raster', async scenario => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const multiTile = scenario === 'partial last tile';
    const width = multiTile ? 17 : 4;
    const height = multiTile ? 1 : 2;
    const cells = width * height;
    const cellSize = multiTile ? 1 : 0.5;
    const categoryCapacity = 3;
    const noClass = 0xffffffff;
    const splatGrid = {
      width,
      height,
      cellSize,
      westEdge: multiTile ? 0 : -1,
      northEdge: multiTile ? 1 : 2
    };
    const {westEdge, northEdge} = splatGrid;
    const grid = getRasterGridAffineFromSplatGrid(splatGrid);
    const camera = getSplatNadirCamera(splatGrid, {topElevation: 5, bottomElevation: 0});
    const classes = multiTile ? [0, ...Array(15).fill(noClass), 1] : [0, 1, 1, 0, 1, 2, 2, noClass];
    const positions = multiTile
      ? [0.5, 0.5, 3, 16.5, 0.5, 3]
      : classes.flatMap((_, cell) => [
          westEdge + ((cell % width) + 0.5) * cellSize,
          northEdge - (Math.floor(cell / width) + 0.5) * cellSize,
          3
        ]);
    if (!multiTile) positions.push(positions[0], positions[1], 1);
    const rowCount = positions.length / 3;
    const {scene, mask} = makeBridgeScene(fixture, {
      positions,
      scales: Array(3 * rowCount).fill(multiTile ? 0.1 : 0.13),
      rotations: Array.from({length: rowCount}, () => [1, 0, 0, 0]).flat(),
      opacities: multiTile ? [0.8, 0.8] : [...Array(cells).fill(0.8), 0.9],
      semanticIds: multiTile ? [0, 1] : [...classes, 2]
    });
    const {frame} = addBridgeFrame(fixture, scene, camera, width, height);
    const dominantIds = bridgeUint(fixture, cells);
    const attributeValidity = bridgeUint(fixture, cells);
    const candidateOverflow = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatAttributeRaster({
        frame: frame.port,
        scene,
        output: {
          dominantSemanticIds: dominantIds.view,
          validity: attributeValidity.view,
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    const eastEdge = westEdge + width * cellSize;
    const rectangle = (south: number) =>
      Float32Array.of(westEdge, south, eastEdge, south, eastEdge, northEdge, westEdge, northEdge);
    const polygonWords = fixture.view('float32', rectangle(northEdge - height * cellSize));
    const polygon = fixture.graph.createDataView(polygonWords.view.buffer, {
      format: 'float32x2',
      length: 4
    });
    const coverage = {
      zoneIds: bridgeUint(fixture, cells).view,
      cellIds: bridgeUint(fixture, cells).view,
      fractions: bridgeFloat(fixture, cells).view,
      zoneValidity: bridgeUint(fixture).view,
      status: {
        count: bridgeUint(fixture).view,
        requiredCount: bridgeUint(fixture).view,
        overflow: bridgeUint(fixture).view
      }
    };
    const coverageParameters = fixture.view(
      'float32',
      getGPURasterFractionalCoverageParameterValues(grid)
    ).view;
    fixture.graph.add(
      new GPURasterFractionalCoverage({
        grid,
        parameters: coverageParameters,
        output: coverage,
        zones: {
          positions: polygon,
          featureOffsets: fixture.view('uint32', Uint32Array.of(0, 1)).view,
          polygonOffsets: fixture.view('uint32', Uint32Array.of(0, 1)).view,
          ringOffsets: fixture.view('uint32', Uint32Array.of(0, 4)).view
        }
      })
    );
    const classAreas = bridgeFloat(fixture, categoryCapacity);
    const proportions = bridgeFloat(fixture, categoryCapacity);
    const validArea = bridgeFloat(fixture, 1);
    const coveredArea = bridgeFloat(fixture, 1);
    const missingArea = bridgeFloat(fixture, 1);
    const majority = bridgeUint(fixture);
    const minority = bridgeUint(fixture);
    const validity = bridgeUint(fixture);
    fixture.graph.add(
      new GPURasterFractionalCategoricalStatistics({
        grid,
        zoneCount: 1,
        categoryCapacity,
        coverage,
        parameters: coverageParameters,
        input: {
          id: 'dominant-classes',
          format: 'uint32',
          storage: {kind: 'buffer', values: dominantIds.view},
          validity: attributeValidity.view,
          noDataValue: noClass
        },
        output: {
          coverageSums: bridgeFloat(fixture, categoryCapacity).view,
          classAreas: classAreas.view,
          proportions: proportions.view,
          coveredArea: coveredArea.view,
          validArea: validArea.view,
          missingArea: missingArea.view,
          majority: majority.view,
          minority: minority.view,
          validity: validity.view
        }
      })
    );
    await fixture.run();
    // At the first cell the class-2 rear splat has opacity 0.90 but blending weight 0.18.
    // A raw-opacity winner changes the class areas. The covered no-class cell remains missing.
    // In the 17-column case the last column must use tile 2's CSR range; tile 0 contains only class 0.
    expect(
      await readIntegers(dominantIds.buffer),
      'front-weighted classes in raster row order'
    ).toEqual(classes);
    expect(await readIntegers(candidateOverflow.buffer), 'no dropped class candidates').toEqual([
      0
    ]);
    expect(await readFloats(classAreas.buffer), 'class areas in the full footprint').toEqual(
      multiTile ? [1, 1, 0] : [0.5, 0.75, 0.5]
    );
    const fullArea = cells * cellSize ** 2;
    expect(await readFloats(coveredArea.buffer), 'covered footprint').toEqual([fullArea]);
    expect(await readFloats(validArea.buffer), 'classified area').toEqual([multiTile ? 2 : 1.75]);
    expect(await readFloats(missingArea.buffer), 'missing area').toEqual([multiTile ? 15 : 0.25]);
    expect(await readIntegers(majority.buffer), 'majority class').toEqual([1]);
    expect(await readIntegers(minority.buffer), 'lowest present class wins minority tie').toEqual([
      0
    ]);
    expect(await readIntegers(validity.buffer), 'zone validity').toEqual([1]);
    const expectedProportions = multiTile ? [0.5, 0.5, 0] : [2 / 7, 3 / 7, 2 / 7];
    for (const [index, value] of (await readFloats(proportions.buffer)).entries()) {
      expectBridgeNear(value, expectedProportions[index], 2e-7, `class ${index} proportion`);
    }
    if (!multiTile) {
      polygonWords.buffer.write(rectangle(northEdge - cellSize));
      await fixture.run();
      // The south row would give [0, 0.25, 0.5] if the zone and category row orders were opposed.
      expect(await readFloats(classAreas.buffer), 'only the northern row contributes').toEqual([
        0.5, 0.5, 0
      ]);
      expect(await readFloats(missingArea.buffer), 'all four northern cells have classes').toEqual([
        0
      ]);
      polygonWords.buffer.write(rectangle(northEdge - height * cellSize));
    }

    mask.buffer.write(new Uint32Array(rowCount));
    await fixture.run();
    expect(await readIntegers(dominantIds.buffer), 'masked replay classes').toEqual(
      Array(cells).fill(noClass)
    );
    expect(await readFloats(classAreas.buffer), 'masked replay class areas').toEqual([0, 0, 0]);
    expect(await readFloats(missingArea.buffer), 'masked replay missing area').toEqual([fullArea]);
    expect(await readIntegers(validity.buffer), 'masked replay zone validity').toEqual([0]);
    expect(await readIntegers(majority.buffer), 'masked replay majority').toEqual([noClass]);
  } finally {
    fixture.destroy();
  }
});

it('uses numeric attribute validity for zonal means while preserving dominance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const splatGrid = {width: 1, height: 1, cellSize: 1, westEdge: 0, northEdge: 1};
    const grid = getRasterGridAffineFromSplatGrid(splatGrid);
    const camera = getSplatNadirCamera(splatGrid, {topElevation: 5, bottomElevation: 0});
    const {scene, mask} = makeBridgeScene(fixture, {
      positions: [0.5, 0.5, 4, 0.5, 0.5, 2],
      scales: [1, 1, 1, 1, 1, 1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.75, 0.5],
      mask: [1, 0]
    });
    const {frame} = addBridgeFrame(fixture, scene, camera, 1, 1);
    const attributes = fixture.view('float32', Float32Array.of(NaN, 8));
    const values = bridgeFloat(fixture, 1);
    const valueValidity = bridgeUint(fixture);
    const validity = bridgeUint(fixture);
    const dominantRows = bridgeUint(fixture);
    const candidateOverflow = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatAttributeRaster({
        frame: frame.port,
        attribute: attributes.view,
        output: {
          values: values.view,
          valueValidity: valueValidity.view,
          validity: validity.view,
          dominantRows: dominantRows.view,
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    const mean = bridgeFloat(fixture, 1);
    const valueCount = bridgeUint(fixture);
    const incomplete = bridgeUint(fixture);
    fixture.graph.add(
      new GPURasterZonalStatistics({
        grid,
        values: makeGPURasterBand(values.view, grid, {validity: valueValidity.view}),
        zones: fixture.view('uint32', Uint32Array.of(0)).view,
        zoneCapacity: 1,
        producerOverflow: candidateOverflow.view,
        output: {
          means: mean.view,
          valueCounts: valueCount.view,
          status: {incomplete: incomplete.view}
        }
      })
    );

    async function check(expectedValue: number) {
      await fixture.run();
      const usable = Number.isFinite(expectedValue);
      const diagnostic =
        GPU_SPLAT_ATTRIBUTE_RASTER_VALID |
        GPU_SPLAT_ATTRIBUTE_RASTER_SKIPPED_ATTRIBUTE |
        (usable ? 0 : GPU_SPLAT_ATTRIBUTE_RASTER_NO_USABLE_ATTRIBUTE);
      expect(await readFloats(values.buffer), 'stored numeric value').toEqual([
        usable ? expectedValue : 0
      ]);
      expect(await readIntegers(valueValidity.buffer), 'binary value validity').toEqual([
        Number(usable)
      ]);
      expect(await readIntegers(validity.buffer), 'independent compositing diagnostics').toEqual([
        diagnostic
      ]);
      expect(await readIntegers(dominantRows.buffer), 'missing attribute still occludes').toEqual([
        0
      ]);
      expect(await readIntegers(valueCount.buffer), 'usable zonal measurements').toEqual([
        Number(usable)
      ]);
      expect(
        await readFloats(mean.buffer),
        'missing value and measured zero remain distinct'
      ).toEqual([expectedValue]);
      expect(await readIntegers(incomplete.buffer), 'complete attribute input').toEqual([0]);
    }

    await check(NaN);
    mask.buffer.write(Uint32Array.of(1, 1));
    // The rear row has weight 0.125 and is the only usable observation: (0.125 * 8) / 0.125.
    await check(8);
    attributes.buffer.write(Float32Array.of(NaN, 0));
    await check(0);
    mask.buffer.write(Uint32Array.of(1, 0));
    await check(NaN);
  } finally {
    fixture.destroy();
  }
});
