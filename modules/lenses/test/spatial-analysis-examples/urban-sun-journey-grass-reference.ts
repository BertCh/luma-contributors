// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {urbanSunGrassFixture} from './urban-sun-journey-grass-fixture';

type UrbanSunGrassWitness = {column: number; row: number; beamIrradiance: number[]};
type UrbanSunGrassFixture = Omit<typeof urbanSunGrassFixture, 'measurements'> & {
  measurements: null | {grassVersion: string; witnesses: UrbanSunGrassWitness[]};
};

export const grassFixture: UrbanSunGrassFixture = urbanSunGrassFixture;

/** Integrate the recorded r.sun snapshots in Wh/m², using the declared interval weights. */
export function integrateGrassBeam({beamIrradiance}: UrbanSunGrassWitness) {
  return grassFixture.settings.daylightIntervals.reduce(
    (energy, {durationHours}, index) => energy + durationHours * beamIrradiance[index],
    0
  );
}
