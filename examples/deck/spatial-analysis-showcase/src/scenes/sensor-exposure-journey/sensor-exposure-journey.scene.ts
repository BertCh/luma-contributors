// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';
import {SENSOR_EXPOSURE_ID, type SensorExposureLayer} from './sensor-exposure-data';
import {
  SENSOR_EXPOSURE_COLOR_EXTENT,
  SENSOR_EXPOSURE_HIGH_COLOR,
  SENSOR_EXPOSURE_LOW_COLOR,
  SENSOR_EXPOSURE_MISSING_COLOR,
  SENSOR_EXPOSURE_STATION_COLOR
} from './sensor-exposure-style';

export default defineScene<{layer: SensorExposureLayer}>({
  id: SENSOR_EXPOSURE_ID,
  title: 'From fixed sensors to population exposure',
  chapter: 'interpolation',
  order: 11,
  summary:
    'Use the exact times of four station measurements to predict concentration, then compare population-weighted exposure across zones.',
  contributors: [
    'addStationStackRecipe',
    'GPUTimeWordsRelative',
    'GPUSpaceTimeKriging',
    'GPUZonalStatistics',
    'GPUInequality'
  ],
  datasets: [],
  initialView: {longitude: 0.0036, latitude: 0.0009, zoom: 15.5},
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {
    credit: 'Original synthetic station readings and population cells',
    caveat:
      'The covariance and 250 m search radius are illustrative. Mobile-sensor sampling bias remains open.'
  },
  options: [
    {
      kind: 'select',
      id: 'layer',
      label: 'Map shows',
      apply: 'param',
      default: 'prediction',
      options: [
        {value: 'prediction', label: 'Cell predictions'},
        {value: 'zone-mean', label: 'Population-weighted zone means'}
      ]
    }
  ],
  readouts: [
    {id: 'predictionTime', label: 'Prediction time'},
    {id: 'coverage', label: 'Residents with predictions'},
    {id: 'gini', label: 'Between-zone exposure Gini'}
  ],
  legends: ({layer}) => [
    {
      kind: 'ramp',
      title: layer === 'prediction' ? 'Predicted concentration' : 'Zone mean concentration',
      unit: 'µg/m³',
      ramp: 'viridis',
      colors: [SENSOR_EXPOSURE_LOW_COLOR, SENSOR_EXPOSURE_HIGH_COLOR],
      extent: SENSOR_EXPOSURE_COLOR_EXTENT
    },
    {
      kind: 'categories',
      title: 'Map features',
      entries: [
        {value: 0, label: 'Cell outside prediction support', color: SENSOR_EXPOSURE_MISSING_COLOR},
        {value: 1, label: 'Fixed station', color: SENSOR_EXPOSURE_STATION_COLOR}
      ]
    }
  ],
  story: [
    {
      id: 'stations',
      title: 'Keep the original observation times',
      textAlternative: 'Two fixed sensor sites sit among sixteen population cells.',
      body: 'The station stack assigns the readings to four-second periods. Two readings at the western station land in the same period. Kriging uses both original readings at their exact times.',
      options: {layer: 'prediction'},
      controls: [],
      readouts: ['predictionTime']
    },
    {
      id: 'prediction',
      title: 'Estimate concentration at cell centres',
      textAlternative:
        'Predictions cover fourteen cells. Two eastern cells sit beyond the search radius.',
      body: 'A separable covariance models how similarity falls with distance and elapsed time. Kriging uses stations within 250 metres of each cell centre. Hover a coloured cell to see its prediction and latent variance.',
      options: {layer: 'prediction'},
      controls: ['layer'],
      readouts: ['coverage']
    },
    {
      id: 'population',
      title: 'Weight the zone mean by covered residents',
      textAlternative:
        'Covered cells in a zone share a colour. The grey cells still count towards the total population.',
      body: 'Multiply each valid cell prediction by its population and divide the zone total by the number of residents covered. Hover the Fringe zone to compare its covered and total population. The Outer zone has residents and no estimate.',
      options: {layer: 'zone-mean'},
      controls: ['layer'],
      readouts: ['coverage']
    },
    {
      id: 'inequality',
      title: 'Compare exposure between zones',
      textAlternative: 'The readout gives the population-weighted Gini of the zone means.',
      body: 'Each covered resident is represented by their zone’s mean. The Gini measures differences between those means, weighted by the residents each mean represents.',
      options: {layer: 'zone-mean'},
      controls: ['layer'],
      readouts: ['coverage', 'gini']
    }
  ],
  create: async context => {
    const {createSensorExposureJourney} = await import('./sensor-exposure-journey.display');
    return createSensorExposureJourney(context);
  }
});
