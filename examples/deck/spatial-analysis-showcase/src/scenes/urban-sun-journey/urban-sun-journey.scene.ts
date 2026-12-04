// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';
import {URBAN_SUN_JOURNEY_ID} from './urban-sun-data';
import {
  getUrbanSunRamp,
  projectUrbanSunPosition,
  URBAN_SUN_COLORS,
  URBAN_SUN_DISPLAY,
  type UrbanSunDisplayOptions
} from './urban-sun-style';

const [longitude, latitude] = projectUrbanSunPosition([90, 60]);

export default defineScene<UrbanSunDisplayOptions>({
  id: URBAN_SUN_JOURNEY_ID,
  title: 'Where does an urban block get sun?',
  chapter: 'terrain',
  order: 7.5,
  summary:
    'Compare building and canopy shadows, sky view, and accumulated irradiation along roofs and streets.',
  contributors: [
    'addUrbanSurfaceRecipe',
    'GPUTerrainCastShadow',
    'GPUTerrainHorizon',
    'GPUSolarIrradiance'
  ],
  datasets: [],
  initialView: {longitude, latitude, zoom: 18.7},
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {
    credit: 'Original synthetic block, canopy and street network',
    caveat: 'Idealized sun and atmosphere over five sampled intervals. Receivers are horizontal.'
  },
  options: [
    {
      kind: 'select',
      id: 'view',
      label: 'Map shows',
      apply: 'param',
      default: 'shadowHours',
      options: [
        {value: 'shadowHours', label: 'Shadow hours'},
        {value: 'insolation', label: 'Solar irradiation'},
        {value: 'skyViewFactor', label: 'Visible sky'},
        {value: 'firstSunVisibility', label: '08:00 direct sun'}
      ]
    }
  ],
  legends: ({view}) => {
    const {title, unit, maximum} = URBAN_SUN_DISPLAY[view];
    return [
      view === 'firstSunVisibility'
        ? {
            kind: 'categories',
            title,
            entries: [
              {label: 'Shadow', color: URBAN_SUN_COLORS.low},
              {label: 'Direct sun', color: URBAN_SUN_COLORS.high}
            ]
          }
        : {
            kind: 'ramp',
            title,
            ramp: 'cividis',
            colors: getUrbanSunRamp(view),
            extent: [0, maximum],
            unit
          },
      {
        kind: 'categories',
        title: 'Block features',
        entries: [
          {label: 'Roof outline', color: URBAN_SUN_COLORS.roof, shape: 'line'},
          {label: 'Street segment outline', color: URBAN_SUN_COLORS.street, shape: 'line'},
          {label: 'Canopy outline', color: URBAN_SUN_COLORS.canopy, shape: 'line'}
        ]
      }
    ];
  },
  readouts: [{id: 'daylight', label: 'Sampled daylight'}],
  story: [
    {
      id: 'cast',
      title: 'Follow the morning shadow',
      body: 'At 08:00 solar time the sun is 30° above the east horizon. The 36 m East Hall casts a shadow about 62 m west of the nearest roof-cell centre. The raster records shadows at 10 m cell centres.',
      textAlternative:
        'A band of shadow stretches west of East Hall and a shorter band reaches west of the canopy.',
      options: {view: 'firstSunVisibility'},
      controls: ['view']
    },
    {
      id: 'street',
      title: 'Compare shade along a street',
      body: 'The sampled intervals cover 2.75 daylight hours, with more time represented by the 10:00 position than the 08:00 position. Hall Walk crosses both longer- and shorter-lived shadows. Its average weights each cell by the length of street inside it.',
      textAlternative: 'The east end of Hall Walk lies in shadow longer than its west end.',
      options: {view: 'shadowHours'},
      controls: ['view'],
      readouts: ['daylight']
    },
    {
      id: 'energy',
      title: 'Compare energy on the two roofs',
      body: 'Direct irradiation depends on sun height and shadow. Diffuse irradiation depends on how much sky is visible above the receiver and gives more weight to sky overhead. Hover over a roof to see both its average irradiation and the energy received over its area.',
      textAlternative: 'East Hall receives more irradiation per square metre than West Workshop.',
      options: {view: 'insolation'},
      controls: ['view']
    }
  ],
  create: async context => {
    const {createUrbanSunJourneyScene} = await import('./urban-sun-journey.display');
    return createUrbanSunJourneyScene(context);
  }
});
