// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/index';
import {
  PERSON_ALLOCATION_FIRST_SCENARIO,
  PERSON_ALLOCATION_MAXIMUM_RANDOM_ATTEMPTS
} from '../../../src/gpu-spatial-analysis/segregation-change/person-allocation-parameters';

/** Different unit and group margins in the two periods. */
export const BASELINE_POPULATION = [1, 0, 1, 1];
export const FINAL_POPULATION = [2, 0, 0, 2];

function getSlotsAndPeople(population: readonly number[], groupCount: number) {
  const slots: number[] = [];
  const people: number[] = [];
  for (const [tableIndex, count] of population.entries()) {
    for (let person = 0; person < count; person++) {
      slots.push(Math.floor(tableIndex / groupCount));
      people.push(tableIndex % groupCount);
    }
  }
  return {slots, people: people.sort((first, second) => first - second)};
}

/** Enumerates permutations of labelled people. Repeated count tables keep their multiplicity. */
export function enumerateAllocations(population: readonly number[], groupCount: number) {
  const {slots, people} = getSlotsAndPeople(population, groupCount);
  const table = population.map(() => 0);
  const allocations: number[][] = [];
  const place = (remainingPeople: readonly number[]) => {
    const slot = slots.length - remainingPeople.length;
    if (!remainingPeople.length) {
      allocations.push(table.slice());
      return;
    }
    for (const [personIndex, group] of remainingPeople.entries()) {
      const tableIndex = slots[slot] * groupCount + group;
      table[tableIndex]++;
      place(remainingPeople.filter((_, index) => index !== personIndex));
      table[tableIndex]--;
    }
  };
  place(people);
  return allocations;
}

/** Replays Philox addresses by removing an explicit labelled person from the CPU pool per slot. */
export function replayPersonAllocation(
  population: readonly number[],
  groupCount: number,
  seed: number,
  replicate: number,
  endpoint: number
): number[] {
  const {slots, people} = getSlotsAndPeople(population, groupCount);
  const table = population.map(() => 0);
  for (const [slot, unit] of slots.entries()) {
    const bound = people.length;
    let ticket = 0;
    if (bound > 1) {
      ticket = -1;
      const rejectBelow = 2 ** 32 % bound;
      for (let attempt = 0; attempt < PERSON_ALLOCATION_MAXIMUM_RANDOM_ATTEMPTS; attempt++) {
        const {uint32} = getCounterRandomSample({
          seed,
          scenario: PERSON_ALLOCATION_FIRST_SCENARIO + endpoint,
          cell: slot,
          step: replicate,
          draw: attempt
        });
        if (uint32 >= rejectBelow) {
          ticket = uint32 % bound;
          break;
        }
      }
      if (ticket < 0) throw new Error('Fixed CPU fixture exhausted integer sampling attempts');
    }
    const [group] = people.splice(ticket, 1);
    table[unit * groupCount + group]++;
  }
  return table;
}

/** Binary dissimilarity, half the L1 distance between the groups' spatial distributions. */
export function computeBinaryDissimilarity(population: readonly number[]): number {
  const firstTotal = population.reduce((sum, count, index) => sum + (index % 2 ? 0 : count), 0);
  const secondTotal = population.reduce((sum, count, index) => sum + (index % 2 ? count : 0), 0);
  let distance = 0;
  for (let index = 0; index < population.length; index += 2) {
    distance += Math.abs(population[index] / firstTotal - population[index + 1] / secondTotal);
  }
  return distance / 2;
}

/** First group's isolation, the group-weighted mean of its unit shares. */
export function computeFirstGroupIsolation(population: readonly number[]): number {
  let weightedShares = 0;
  let groupTotal = 0;
  for (let index = 0; index < population.length; index += 2) {
    const count = population[index];
    const unitSize = count + population[index + 1];
    if (unitSize > 0) weightedShares += (count * count) / unitSize;
    groupTotal += count;
  }
  return weightedShares / groupTotal;
}

export function computeLocalShares(population: readonly number[], groupCount: number): number[] {
  return population.map((count, index) => {
    const start = index - (index % groupCount);
    const total = population
      .slice(start, start + groupCount)
      .reduce((sum, value) => sum + value, 0);
    return count / total;
  });
}
