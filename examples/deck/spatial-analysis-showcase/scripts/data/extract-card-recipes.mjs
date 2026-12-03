// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Extract display-sized fixtures from the checked-in, versioned showcase archives.
import {readFileSync, writeFileSync} from 'node:fs';
import earcut from 'earcut';
import {resolveShowcaseDataPath} from '../../../../../test/utils/showcase-fixtures.mjs';

const output = new URL('../../../../../website/src/gpu/data/recipes/', import.meta.url);
const read = (dataset, name) => readFileSync(resolveShowcaseDataPath(dataset, name));
const write = (name, value) =>
  writeFileSync(new URL(name + '.json', output), JSON.stringify(value) + '\n');
const round = (value, digits) => Number(value.toFixed(digits));
function floats(dataset, file) {
  const buffer = read(dataset, file);
  return Array.from({length: buffer.length / 4}, (_, index) => buffer.readFloatLE(index * 4));
}
function integers(dataset, file) {
  const buffer = read(dataset, file);
  return Array.from({length: buffer.length / 4}, (_, index) => buffer.readUInt32LE(index * 4));
}

const support = 'chicago-population-support';
const population = floats(support, 'population.bin');
const focal = floats(support, 'nhBlack.bin');
const tracts = JSON.parse(read(support, 'tracts.geojson')).features.map((feature, index) => {
  const ring = feature.geometry.coordinates[0].slice(0, -1);
  return {
    geoid: feature.properties.GEOID,
    ring,
    triangles: earcut(ring.flat()),
    population: population[index],
    focal: focal[index]
  };
});
write('hyde-park-tracts', tracts);

const earthquakes = 'poopdeck-earthquakes';
const positions = floats(earthquakes, 'position.bin');
const times = integers(earthquakes, 'time.bin');
const magnitudes = floats(earthquakes, 'magnitude.bin');
const events = [];
for (let index = 0; index < times.length; index++) {
  const longitude = positions[index * 2],
    latitude = positions[index * 2 + 1];
  const time = 1577838500 + times[index];
  if (
    time >= Date.UTC(2023, 0, 1) / 1000 &&
    time < Date.UTC(2024, 0, 1) / 1000 &&
    longitude >= 34 &&
    longitude < 44 &&
    latitude >= 35 &&
    latitude < 41
  ) {
    events.push([round(longitude, 3), round(latitude, 3), time, round(magnitudes[index], 1)]);
  }
}
write('turkiye-quakes', events);
