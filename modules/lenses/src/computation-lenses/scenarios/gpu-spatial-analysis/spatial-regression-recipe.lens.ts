// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EMBEDDED_DATASET_LOADERS} from '../../embedded-dataset-loaders.js';
import type {GPUComputationKeySpace} from '@luma-contributors/analysis/computation-record';
import {defineLensScenario} from '../../define-lens-scenarios';
import {S2_DATASETS} from './s2-datasets';
import type {S2CaptureSpec} from './s2-lens-run';

defineLensScenario({
  id: 'gpu-spatial-analysis.spatial-regression-recipe',
  element: 'addSpatialRegressionRecipe',
  title: 'Observations per tract against income and car-free households, Chicago North Side',
  rungs: ['result', 'kernel', 'graph'],
  dataset: S2_DATASETS.tracts,
  load: async () => {
    const [{runS2Lens, createS2ChicagoFrame, uploadS2JoinPolygons}, {runExample}, tracts] =
      await Promise.all([
        import('./s2-lens-run'),
        import('./spatial-regression-recipe.example'),
        EMBEDDED_DATASET_LOADERS['s2-chicago-north-tracts.json']().then(module => module.default)
      ]);
    return {
      run: device => {
        const frame = createS2ChicagoFrame();
        const keySpaces: GPUComputationKeySpace[] = [
          {id: 'coefficient', label: 'intercept and slopes', size: 3, indexSpace: '1d'},
          {
            id: 'test',
            label: 'diagnostic value (statistic, df, p per test)',
            size: 18,
            indexSpace: '1d'
          },
          {id: 'status', label: 'run status', size: 1, indexSpace: '1d'}
        ];
        return runS2Lens(device, {
          scenarioId: 'gpu-spatial-analysis.spatial-regression-recipe',
          element: 'addSpatialRegressionRecipe',
          datasets: ['s2-chicago-north-tracts'],
          keySpaces,
          choices: {criterion: 'queen', transform: 'row', significanceLevel: 0.05},
          async build(graph, uploads) {
            const tractGeometry = uploadS2JoinPolygons(uploads, frame, 'tracts', tracts.polygons);
            keySpaces.unshift(...tractGeometry.keySpaces);
            const count = tracts.natureObs2023.length;
            // Predictors are rescaled to $10,000 and hundreds of households for a well-conditioned fit.
            const predictorValues = new Float32Array(count * 2);
            for (let tract = 0; tract < count; tract++) {
              predictorValues[2 * tract] = tracts.medianHouseholdIncome[tract] / 10000;
              predictorValues[2 * tract + 1] = tracts.noVehicle[tract] / 100;
            }
            const observations = uploads.view(
              'observations',
              Float32Array.from(tracts.natureObs2023),
              'float32'
            );
            const predictors = uploads.view('predictors', predictorValues, 'float32');
            const result = await runExample(graph, {
              tracts: tractGeometry.geometry,
              observations,
              predictors
            });
            uploads.own(result.parameters);
            const polygonGeometry = (valuesCapture: string) => ({
              kind: 'single-ring-polygons' as const,
              featureKeySpace: 'tracts',
              offsetsCapture: 'tractsDisplayOffsets',
              valuesCapture,
              coordinateModel: 'projected' as const,
              unit: 'm'
            });
            const captures: Record<string, S2CaptureSpec> = {
              ...tractGeometry.captures,
              observations: {view: observations, role: 'input', keySpace: 'tracts'},
              predictors: {view: predictors, role: 'input', keySpace: 'tracts', components: 2},
              resultTracts: {
                view: tractGeometry.display,
                role: 'output',
                keySpace: 'tracts-display-vertex',
                geometry: polygonGeometry('residuals')
              },
              residuals: {view: result.residuals, role: 'output', keySpace: 'tracts'},
              fitted: {view: result.fitted, role: 'output', keySpace: 'tracts'},
              moranZScores: {view: result.moranZScores, role: 'output', keySpace: 'tracts'},
              coefficients: {view: result.coefficients, role: 'output', keySpace: 'coefficient'},
              tests: {view: result.tests, role: 'output', keySpace: 'test'},
              decision: {view: result.decision, role: 'output', keySpace: 'status'}
            };
            captures['tracts'].geometry = polygonGeometry('observations');
            return captures;
          }
        });
      }
    };
  }
});
