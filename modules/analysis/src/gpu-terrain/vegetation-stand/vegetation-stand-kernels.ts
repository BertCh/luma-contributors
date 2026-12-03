// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/counter-random-stream-kernels';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT,
  GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH,
  VEGETATION_STAND_MAXIMUM_BIOMASS,
  VEGETATION_STAND_MAXIMUM_NICHE_MAGNITUDE,
  VEGETATION_STAND_MINIMUM_BIOMASS,
  VEGETATION_STAND_MINIMUM_COVER,
  VEGETATION_STAND_MINIMUM_NICHE_INTERVAL,
  VEGETATION_STAND_SPECIES_WORDS
} from './vegetation-stand-parameters';

const SPECIES_WORDS = VEGETATION_STAND_SPECIES_WORDS;

export const STAND_CONTROL_WGSL = /* wgsl */ `
const SPECIES_PARAMETERS_VALID: u32 = 0u;
const EXECUTED_YEARS: u32 = 1u;
const HORIZON_REACHED: u32 = 2u;
const YEAR_LIMIT_REACHED: u32 = 3u;
`;

export const STAND_SPECIES_WGSL = /* wgsl */ `
const ELEVATION_NICHE: u32 = ${SPECIES_WORDS.elevation}u;
const INSOLATION_NICHE: u32 = ${SPECIES_WORDS.insolation}u;
const MOISTURE_NICHE: u32 = ${SPECIES_WORDS.moisture}u;
const RECRUITMENT_COVER: u32 = ${SPECIES_WORDS.recruitmentCover}u;
const ANNUAL_GROWTH_RATE: u32 = ${SPECIES_WORDS.annualGrowthRate}u;
const ANNUAL_MORTALITY_RATE: u32 = ${SPECIES_WORDS.annualMortalityRate}u;
const SHADE_SENSITIVITY: u32 = ${SPECIES_WORDS.shadeSensitivity}u;
const MAXIMUM_BIOMASS: u32 = ${SPECIES_WORDS.maximumBiomass}u;
const CROWDING_MORTALITY_RATE: u32 = ${SPECIES_WORDS.crowdingMortalityRate}u;

fn getSpeciesParameter(speciesIndex: u32, wordIndex: u32) -> f32 {
  return speciesParameters[speciesParametersOffset +
    speciesIndex * ${GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH}u + wordIndex];
}
`;

export const STAND_CHECK_PARAMETERS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${STAND_CONTROL_WGSL}
${STAND_SPECIES_WGSL}

override SPECIES_COUNT: u32;
override MAXIMUM_ITERATIONS: u32;

fn isParameterInRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

fn isNicheValid(speciesIndex: u32, wordIndex: u32) -> bool {
  let minimum = getSpeciesParameter(speciesIndex, wordIndex);
  let optimum = getSpeciesParameter(speciesIndex, wordIndex + 1u);
  let maximum = getSpeciesParameter(speciesIndex, wordIndex + 2u);
  let bound = ${VEGETATION_STAND_MAXIMUM_NICHE_MAGNITUDE}f;
  let interval = ${VEGETATION_STAND_MINIMUM_NICHE_INTERVAL}f;
  return isParameterInRange(minimum, -bound, bound) &&
    isParameterInRange(optimum, -bound, bound) &&
    isParameterInRange(maximum, -bound, bound) &&
    optimum - minimum >= interval && maximum - optimum >= interval;
}
`;

export const STAND_CHECK_PARAMETERS_BODY = /* wgsl */ `
  var parametersValid = true;
  for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
    parametersValid = parametersValid &&
      isNicheValid(speciesIndex, ELEVATION_NICHE) &&
      isNicheValid(speciesIndex, INSOLATION_NICHE) &&
      isNicheValid(speciesIndex, MOISTURE_NICHE) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, RECRUITMENT_COVER), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, ANNUAL_GROWTH_RATE), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, ANNUAL_MORTALITY_RATE), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, CROWDING_MORTALITY_RATE), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, SHADE_SENSITIVITY), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, MAXIMUM_BIOMASS),
        ${VEGETATION_STAND_MINIMUM_BIOMASS}f, ${VEGETATION_STAND_MAXIMUM_BIOMASS.toFixed(1)}f);
  }
  let yearCount = settings[settingsOffset];
  control[controlOffset + SPECIES_PARAMETERS_VALID] = u32(parametersValid);
  control[controlOffset + EXECUTED_YEARS] = select(0u, min(yearCount, MAXIMUM_ITERATIONS), parametersValid);
  control[controlOffset + HORIZON_REACHED] = u32(parametersValid && yearCount <= MAXIMUM_ITERATIONS);
  control[controlOffset + YEAR_LIMIT_REACHED] = u32(parametersValid && yearCount > MAXIMUM_ITERATIONS);
`;

export const STAND_LAYOUT_WGSL = /* wgsl */ `
override CELL_COUNT: u32;
const MISSING_INDEX: u32 = 0xffffffffu;

fn getCoverIndex(cell: u32, speciesIndex: u32) -> u32 {
  return speciesIndex * CELL_COUNT + cell;
}
`;

export const STAND_INITIALIZE_WGSL = /* wgsl */ `
${STAND_CONTROL_WGSL}
${STAND_SPECIES_WGSL}
${STAND_LAYOUT_WGSL}

override SPECIES_COUNT: u32;

fn getNicheSuitability(value: f32, speciesIndex: u32, wordIndex: u32) -> f32 {
  let minimum = getSpeciesParameter(speciesIndex, wordIndex);
  let optimum = getSpeciesParameter(speciesIndex, wordIndex + 1u);
  let maximum = getSpeciesParameter(speciesIndex, wordIndex + 2u);
  if (value <= minimum || value >= maximum) {
    return 0.0;
  }
  return select((maximum - value) / (maximum - optimum),
    (value - minimum) / (optimum - minimum), value <= optimum);
}
`;

export const STAND_INITIALIZE_BODY = /* wgsl */ `
  let environmentStart = environmentOffset + 4u * index;
  let usable = environment[environmentStart + 3u] != 0.0 &&
    control[controlOffset + SPECIES_PARAMETERS_VALID] != 0u;
  cellValidity[cellValidityOffset + index] = u32(usable);
  standCover[standCoverOffset + getCoverIndex(index, SPECIES_COUNT)] = 0.0;
  for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
    let coverIndex = getCoverIndex(index, speciesIndex);
    standCover[standCoverOffset + coverIndex] = 0.0;
    var suitability = 0.0;
    if (usable) {
      suitability =
        getNicheSuitability(environment[environmentStart], speciesIndex, ELEVATION_NICHE) *
        getNicheSuitability(environment[environmentStart + 1u], speciesIndex, INSOLATION_NICHE) *
        getNicheSuitability(environment[environmentStart + 2u], speciesIndex, MOISTURE_NICHE);
    }
    suitabilityValues[suitabilityValuesOffset + coverIndex] = suitability;
  }
`;

const STAND_NEIGHBORHOOD_WGSL = /* wgsl */ `
override SPECIES_COUNT: u32;
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
const MINIMUM_COVER: f32 = ${VEGETATION_STAND_MINIMUM_COVER}f;

fn getNeighbors(cell: u32) -> vec4<u32> {
  let column = cell % GRID_WIDTH;
  let row = cell / GRID_WIDTH;
  return vec4<u32>(
    select(MISSING_INDEX, cell - GRID_WIDTH, row > 0u),
    select(MISSING_INDEX, cell - 1u, column > 0u),
    select(MISSING_INDEX, cell + 1u, column + 1u < GRID_WIDTH),
    select(MISSING_INDEX, cell + GRID_WIDTH, row + 1u < GRID_HEIGHT)
  );
}

fn getNeighborCover(neighbors: vec4<u32>) -> f32 {
  var total = 0.0;
  var count = 0u;
  for (var direction = 0u; direction < 4u; direction++) {
    let neighbor = neighbors[direction];
    if (neighbor != MISSING_INDEX && cellValidity[cellValidityOffset + neighbor] != 0u) {
      total += previousCover[previousCoverOffset + getCoverIndex(neighbor, SPECIES_COUNT)];
      count += 1u;
    }
  }
  return total / f32(max(1u, count));
}

fn getGrowthEnvironment(cell: u32, speciesIndex: u32, neighborCover: f32) -> f32 {
  let suitability = suitabilityValues[suitabilityValuesOffset + getCoverIndex(cell, speciesIndex)];
  let light = 1.0 - getSpeciesParameter(speciesIndex, SHADE_SENSITIVITY) * neighborCover;
  return suitability * light;
}
`;

export const STAND_ANNUAL_WGSL = STAND_SPECIES_WGSL + STAND_LAYOUT_WGSL + STAND_NEIGHBORHOOD_WGSL;

export const STAND_PROPOSE_WGSL = /* wgsl */ `
${STAND_ANNUAL_WGSL}
${COUNTER_RANDOM_STREAM_WGSL}
override YEAR_INDEX: u32;
`;

export const STAND_PROPOSE_BODY = /* wgsl */ `
  var candidate = MISSING_INDEX;
  var priority = 0u;
  if (cellValidity[cellValidityOffset + index] != 0u) {
    let neighborCover = getNeighborCover(getNeighbors(index));
    for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
      let cover = previousCover[previousCoverOffset + getCoverIndex(index, speciesIndex)];
      let seedCover = getSpeciesParameter(speciesIndex, RECRUITMENT_COVER) *
        getGrowthEnvironment(index, speciesIndex, neighborCover);
      if (cover == 0.0 && seedCover >= MINIMUM_COVER) {
        let randomPriority = counterRandomUint32(CounterRandomKey(
          settings[settingsOffset + 1u], settings[settingsOffset + 2u], index, YEAR_INDEX,
          speciesIndex
        ));
        if (candidate == MISSING_INDEX || randomPriority > priority) {
          priority = randomPriority;
          candidate = speciesIndex;
        }
      }
    }
  }
  let proposalIndex = proposalsOffset + 2u * index;
  proposals[proposalIndex] = candidate;
  proposals[proposalIndex + 1u] = priority;
`;

export const STAND_ADVANCE_WGSL = /* wgsl */ `
${STAND_ANNUAL_WGSL}

fn getRecruitingSpecies(cell: u32, neighbors: vec4<u32>) -> u32 {
  let proposalIndex = proposalsOffset + 2u * cell;
  let candidate = proposals[proposalIndex];
  if (candidate == MISSING_INDEX) {
    return MISSING_INDEX;
  }
  let priority = proposals[proposalIndex + 1u];
  for (var direction = 0u; direction < 4u; direction++) {
    let neighbor = neighbors[direction];
    if (neighbor != MISSING_INDEX) {
      let neighborProposal = proposalsOffset + 2u * neighbor;
      let neighborPriority = proposals[neighborProposal + 1u];
      if (proposals[neighborProposal] != MISSING_INDEX &&
        (neighborPriority > priority || (neighborPriority == priority && neighbor < cell))) {
        return MISSING_INDEX;
      }
    }
  }
  return candidate;
}
`;

export const STAND_ADVANCE_BODY = /* wgsl */ `
  let neighbors = getNeighbors(index);
  let neighborCover = getNeighborCover(neighbors);
  let localCover = previousCover[previousCoverOffset + getCoverIndex(index, SPECIES_COUNT)];
  let recruitingSpecies = getRecruitingSpecies(index, neighbors);
  var provisional: array<f32, ${GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT}>;
  var provisionalTotal = 0.0;
  for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
    let oldCover = previousCover[previousCoverOffset + getCoverIndex(index, speciesIndex)];
    let growthEnvironment = getGrowthEnvironment(index, speciesIndex, neighborCover);
    let backgroundSurvival = 1.0 - getSpeciesParameter(speciesIndex, ANNUAL_MORTALITY_RATE);
    let crowdingSurvival = 1.0 - getSpeciesParameter(speciesIndex, CROWDING_MORTALITY_RATE) * localCover;
    let survival = oldCover * backgroundSurvival * crowdingSurvival;
    let growth = getSpeciesParameter(speciesIndex, ANNUAL_GROWTH_RATE) * growthEnvironment *
      oldCover * (1.0 - oldCover);
    let recruitment = select(0.0,
      getSpeciesParameter(speciesIndex, RECRUITMENT_COVER) * growthEnvironment,
      speciesIndex == recruitingSpecies);
    let cover = survival + growth + recruitment;
    provisional[speciesIndex] = cover;
    provisionalTotal += cover;
  }
  let divisor = max(1.0, provisionalTotal);
  var retainedTotal = 0.0;
  for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
    let normalized = provisional[speciesIndex] / divisor;
    let retained = select(0.0, normalized, normalized >= MINIMUM_COVER);
    nextCover[nextCoverOffset + getCoverIndex(index, speciesIndex)] = retained;
    retainedTotal += retained;
  }
  nextCover[nextCoverOffset + getCoverIndex(index, SPECIES_COUNT)] = min(1.0, retainedTotal);
`;
