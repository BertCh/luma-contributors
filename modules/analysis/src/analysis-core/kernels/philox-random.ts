// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Private Philox 4x32-10 counter-based random number generator (Salmon et al. 2011, Random123).
 *
 * Why not the upstream `random` module: it is `fract(sin(dot))`, low quality and not reproducible
 * across drivers, and it would change the pinned draw sequences.
 *
 * Not exported from the public barrel. The WGSL and CPU versions produce bit-identical words, so
 * every random decision is a pure function of `(key, counter)` and replays exactly. WGSL has no
 * 32x32->64 multiply, so the high word is assembled from 16-bit partial products; the CPU mirror
 * uses the same decomposition.
 */

/**
 * The one registry of Philox purpose IDs. Every random stream of the analysis contributors names
 * its purpose here, so one user seed never gives two features the same stream (B-22).
 *
 * A Philox block is a pure function of `(key, counter)`, so two streams can only share a block when
 * both their keys and their counters are equal. Each purpose sits in one word:
 * - `word: 'key'`: streams with a 32-bit seed use the key `(seed, id)`. Counter word 3 is 0, or
 *   another ID registered to the same feature.
 * - `word: 'counter'`: streams with two key words use both words and put `id` in counter word 3.
 *
 * IDs are unique and nonzero, so key streams differ from each other in key word 1, counter streams
 * differ from each other in counter word 3, and a key stream differs from every counter stream in
 * counter word 3. Shared WGSL helpers count as one feature: every caller of the permutation
 * shuffle or the Feistel round keys draws the same permutations for the same seed.
 *
 * New IDs must be unique; `test/utils/philox-random.node.spec.ts` checks the table and that no
 * source file defines a purpose literal of its own.
 * @internal
 */
export const PHILOX_PURPOSES = {
  /** Incident nearshore wave phases, counter (component, 0, 0, 0). */
  nearshoreWavePhase: {id: 0x4e535750, word: 'key'},
  /** Counter-addressed simulation draws with key `(seed, scenario)`. */
  counterRandomStream: {id: 0x43525331, word: 'counter'},
  /** Point-cloud plane proposals, key `(seed, pointCount)`, counter `(proposal, 1, 0, purpose)`. */
  pointCloudPlaneProposal: {id: 0x504c4e45, word: 'counter'},
  /** Forest bootstrap rows, counter `(drawIndex, treeIndex, retryBlock, 'FBST')`. */
  forestBootstrap: {id: 0x46425354, word: 'counter'},
  /** Ensemble reliability rank ties, counter `(cell, 0, 0, 0)`, key `(seed, purpose)`. */
  ensembleReliabilityRankTie: {id: 0x45524c54, word: 'key'},
  /**
   * Two-word seed shared by model fitting and permutation importance. Minibatch row order
   * uses `(row, epoch, 0, purpose)`. Dense initialization uses `(parameter, layer, 1, purpose)`
   * and the raster neural field’s Fourier basis uses `(index, 0, 2, purpose)`.
   * Raster spectral fitting uses key `(seed, 0x52533130)` and counter `(entry, 0, phase, purpose)`.
   * Phases 705, 706 and 707 address the simplex anchor, NMF abundances and NMF endmembers.
   * Permutation importance uses `(row, repeatIndex, featureIndex + 1, purpose)`, disjoint
   * from minibatch row order. Independent draws across consumers use separate seeds.
   * Ensemble search reserves counter word 2 tags 32768 for CMA sampling, 32769 for swarm
   * initialization, 32770 for swarm motion and 32771 for the common forward seed.
   * Volume splat fitting uses `(retry block, draw row, 8 * iteration + phase, purpose)`,
   * with phase 3 for density-weighted initialization and phase 4 for minibatches.
   */
  fittingMinibatchOrder: {id: 0x4649544d, word: 'counter'},
  /** Gaussian fields, counter (mode or row, realization, phase tag, 0). */
  gaussianRandomField: {id: 0x47524631, word: 'key'},
  /** Paired segregation label exchanges, counter `(unit, replicate, 0, 0)`. */
  segregationPairedExchange: {id: 604, word: 'key'},
  /** `GPULineIntegralConvolution` white noise, counter `(column, row, 0, 0)`. */
  lineIntegralConvolutionNoise: {id: 1, word: 'key'},
  /** `GPUStreamlines` lattice jitter and line priorities, counter `(lattice point, 0, 0, 0)`. */
  streamlinesJitter: {id: 2, word: 'key'},
  /** `GPURandomPointsOnLine` positions, counter `(line, rank, 0, 0)`. */
  randomPointsOnLine: {id: 3, word: 'key'},
  /** `GPUParticleAdvection` respawn positions and ages, counter `(particle, generation, 0, 0)`. */
  particleAdvectionSpawn: {id: 4, word: 'key'},
  /** `GPUParticleAdvection` per-frame drop test, counter `(particle, frame, 0, 0)`. */
  particleAdvectionDrop: {id: 5, word: 'key'},
  /** `GPURasterCellularAutomaton` transitions, counter `(cell, generation, 0, 0)`. */
  cellularAutomaton: {id: 0x43454c4c, word: 'key'},
  /** Growing NCA update mask, counter `(cell, generation, 0, 0)`. */
  neuralCellularAutomatonUpdate: {id: 0x4e434131, word: 'key'},
  /** XFeat affine hypothesis draws, counter `(hypothesis, 0, 0, 0)`. */
  imageFeatureMatchAffineHypothesis: {id: 0x58464152, word: 'key'},
  /** View-factor rays, counter `(element, sample, 0, 0)`, key `(seed, purpose)`. */
  viewFactorRays: {id: 0x52415933, word: 'key'},
  /** `GPUPhysarumNetwork` steering, counter `(agent, absolute step, 0, 0)`. */
  physarumSteering: {id: 0x50485953, word: 'key'},
  /** `GPUDotDensity` per-slot Bernoulli remainder, counter `(slot, 0, 0, 0)`. */
  dotDensityRemainder: {id: 6, word: 'key'},
  /** `GPUDotDensity` candidate positions, counter `(slot, rank, attempt, 0)`. */
  dotDensityCandidate: {id: 7, word: 'key'},
  /** `GPUMaxPRegions` seed-row order, counter `(row, start, 0, 0)`. */
  maxPRegionsSeedOrder: {id: 8, word: 'key'},
  /** `GPUMinimumBounds` Welzl shuffle of hull vertices (`'WELZ'`), counter `(group, slot, 0, 0)`. */
  minimumBoundsCircleShuffle: {id: 0x57454c5a, word: 'key'},
  /** `GPURipleyEnvelope` CSR simulations (`'RIPF'`), counter `(row, simulation, 0, 0)`. */
  ripleyEnvelopeSimulation: {id: 0x52495046, word: 'key'},
  /** Conditional Gaussian simulation, counter `(replicate, latentIndex, 0, 0)`. */
  conditionalGaussianSimulation: {id: 0x43475349, word: 'key'},
  /** `GPUSplatToPointCloud` samples, counter `(row, sample, attempt, 0)`. */
  splatToPointCloud: {id: 0x53504c53, word: 'key'},
  /**
   * LiDAR range errors and dropout. The counter is `(beamIndex, 0, 0, 0)` for
   * `GPUSplatSimulateLiDAR` and `(pulseId, rangeGroup, 1, 0)` for `GPULidarNoiseModel`.
   * The counter is `(pixelIndex, 0, 2, 0)` for `GPUVirtualDepthCamera`.
   * The counter is `(pixelIndex, 0, 3, 0)` for `GPUSplatDepthCamera`.
   */
  splatSimulateLiDAR: {id: 0x534c4944, word: 'key'},
  /** Spatially balanced sampling, counter defined by the finite-frame sampling design. */
  spatialBalancedSampling: {id: 0x53425350, word: 'key'},
  /** Poisson-disk darts, fallback starts and phase permutations use distinct counters. */
  poissonDiskSampling: {id: 0x5044534b, word: 'key'},
  /** Continuous spatial sampling, counter defined by the lattice sampling design. */
  continuousSpatialSampling: {id: 0x43535350, word: 'key'},
  /** `GPUSpatialWeightsTraces` probes (`'TRAC'`), counter `(probe, row / 4, 0, 'PROB')`. */
  spatialWeightsTracesProbeKey: {id: 0x54524143, word: 'key'},
  /** Counter word 3 of the `GPUSpatialWeightsTraces` probe stream (`'PROB'`). */
  spatialWeightsTracesProbeCounter: {id: 0x50524f42, word: 'counter'},
  /** Swap-or-not permutation shuffle of `GPUGlobalPermutationTest`. */
  permutationShuffle: {id: 0x5a0b5a0b, word: 'counter'},
  /** `GPUKnoxTest` swap-or-not time permutations (`'KNOX'`). */
  knoxTestShuffle: {id: 0x4b4e4f58, word: 'counter'},
  /** `GPUMantelTest` swap-or-not time permutations (`'MANT'`). */
  mantelTestShuffle: {id: 0x4d414e54, word: 'counter'},
  /** `GPUGeographicallyWeightedRegressionNonstationarityTest` location permutations (`'GWRN'`). */
  geographicallyWeightedRegressionNonstationarityShuffle: {id: 0x4757524e, word: 'counter'},
  /** `GPULocalPermutationTest` conditional draws. */
  localPermutationTest: {id: 0x10ca1, word: 'counter'},
  /** `GPUSpatialScanStatistic` Monte Carlo replicates. */
  spatialScanStatistic: {id: 0x5ca75747, word: 'counter'},
  /** Poisson replicates of `GPUExpectationBasedSpaceTimeScan` (`'EBCS'`). */
  expectationBasedScan: {id: 0x45424353, word: 'counter'},
  /** `GPUSpaceTimeDiggleTest` swap-or-not time permutations (`'DIGG'`). */
  spaceTimeDiggleShuffle: {id: 0x44494747, word: 'counter'},
  /** `GPUNetworkKFunction` simulated events (`'KFUN'`). */
  networkKFunction: {id: 0x4b46554e, word: 'counter'},
  /** `GPUNetworkLouvain` Fisher-Yates visit order (`'LOUV'`), counter `(block, 0, 0, 0)`. */
  networkLouvainVisitOrder: {id: 0x4c4f5556, word: 'key'},
  /** `GPUSpatialCrossValidation` block order (`'FOLD'`), counter `(block, 0, 0, 0)`. */
  spatialCrossValidationBlockOrder: {id: 0x464f4c44, word: 'key'},
  /**
   * `GPUSpatialKMeans` k-means++ exponential race (`'KMPP'`), counter `(row, round, 0, 0)`; the seed
   * word of the key is the restart seed (`getGPUSpatialKMeansRestartSeed`).
   */
  kMeansPlusPlusSeeding: {id: 0x4b4d5050, word: 'key'}
} as const satisfies Record<string, {id: number; word: 'key' | 'counter'}>;

/** Name of one registered Philox purpose. @internal */
export type PhiloxPurpose = keyof typeof PHILOX_PURPOSES;

/** Philox 4x32 round multipliers and Weyl key increments (Random123 constants). */
const PHILOX_M0 = 0xd2511f53;
const PHILOX_M1 = 0xcd9e8d57;
const PHILOX_W0 = 0x9e3779b9;
const PHILOX_W1 = 0xbb67ae85;

/**
 * WGSL source defining:
 * - `philox4x32(counter: vec4<u32>, key: vec2<u32>) -> vec4<u32>`: ten-round Philox block.
 * - `philoxBelow(word, bound)`: unbiased candidate index or `bound` when the word is rejected.
 * - `philoxUnitFloat(word: u32) -> f32`: top 24 bits mapped exactly to `[0, 1)`.
 * - `philoxOpenUnitFloat(word: u32) -> f32`: top 23 bits plus one half, mapped exactly to
 *   `[2^-24, 1 - 2^-24]`. Use it for a uniform that feeds `log()` or an inverse CDF: it cannot
 *   return 0 or 1. CPU mirrors: `getPhiloxUnitFloat`, `getPhiloxOpenUnitFloat`.
 */
export const PHILOX_WGSL = /* wgsl */ `
fn philoxMulHiLo(a: u32, b: u32) -> vec2<u32> {
  let aLow = a & 0xffffu;
  let aHigh = a >> 16u;
  let bLow = b & 0xffffu;
  let bHigh = b >> 16u;
  let lowLow = aLow * bLow;
  let highLow = aHigh * bLow;
  let lowHigh = aLow * bHigh;
  let highHigh = aHigh * bHigh;
  let middle = (lowLow >> 16u) + (highLow & 0xffffu) + (lowHigh & 0xffffu);
  let high = highHigh + (highLow >> 16u) + (lowHigh >> 16u) + (middle >> 16u);
  return vec2<u32>(high, a * b);
}

// The low word below (2^32 mod bound) belongs to a short residue interval. The caller
// retries with a fresh address when the result is bound. Requires a positive bound.
fn philoxBelow(word: u32, bound: u32) -> u32 {
  let product = philoxMulHiLo(word, bound);
  let threshold = (0u - bound) % bound;
  return select(product.x, bound, product.y < threshold);
}

fn philoxRound(counter: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let product0 = philoxMulHiLo(${PHILOX_M0}u, counter.x);
  let product1 = philoxMulHiLo(${PHILOX_M1}u, counter.z);
  return vec4<u32>(
    product1.x ^ counter.y ^ key.x,
    product1.y,
    product0.x ^ counter.w ^ key.y,
    product0.y
  );
}

fn philox4x32(counterIn: vec4<u32>, keyIn: vec2<u32>) -> vec4<u32> {
  var counter = counterIn;
  var key = keyIn;
  for (var roundIndex = 0u; roundIndex < 9u; roundIndex = roundIndex + 1u) {
    counter = philoxRound(counter, key);
    key = key + vec2<u32>(${PHILOX_W0}u, ${PHILOX_W1}u);
  }
  return philoxRound(counter, key);
}

fn philoxUnitFloat(word: u32) -> f32 {
  return f32(word >> 8u) * (1.0 / 16777216.0);
}

// Uniform in the open interval (0, 1), for log() and inverse-CDF draws. The top 23 bits plus one
// half are exact in f32, so the result lies in [2^-24, 1 - 2^-24] and neither end is reachable.
// (The 24-bit form (f32(word >> 8u) + 0.5) / 16777216.0 rounds to exactly 1.0 for the largest word.)
fn philoxOpenUnitFloat(word: u32) -> f32 {
  return (f32(word >> 9u) + 0.5) * (1.0 / 8388608.0);
}
`;

function multiplyHighLow(a: number, b: number): [number, number] {
  const aLow = a & 0xffff;
  const aHigh = a >>> 16;
  const bLow = b & 0xffff;
  const bHigh = b >>> 16;
  const lowLow = aLow * bLow;
  const highLow = aHigh * bLow;
  const lowHigh = aLow * bHigh;
  const highHigh = aHigh * bHigh;
  const middle = (lowLow >>> 16) + (highLow & 0xffff) + (lowHigh & 0xffff);
  const high = (highHigh + (highLow >>> 16) + (lowHigh >>> 16) + (middle >>> 16)) >>> 0;
  return [high, Math.imul(a, b) >>> 0];
}

/**
 * CPU mirror of WGSL `philox4x32`: returns four u32 words for a 4-word counter and 2-word key.
 */
export function getPhilox4x32(
  counter: readonly [number, number, number, number],
  key: readonly [number, number]
): [number, number, number, number] {
  let c0 = counter[0] >>> 0;
  let c1 = counter[1] >>> 0;
  let c2 = counter[2] >>> 0;
  let c3 = counter[3] >>> 0;
  let k0 = key[0] >>> 0;
  let k1 = key[1] >>> 0;
  for (let round = 0; round < 10; round++) {
    if (round > 0) {
      k0 = (k0 + PHILOX_W0) >>> 0;
      k1 = (k1 + PHILOX_W1) >>> 0;
    }
    const [high0, low0] = multiplyHighLow(PHILOX_M0, c0);
    const [high1, low1] = multiplyHighLow(PHILOX_M1, c2);
    const next0 = (high1 ^ c1 ^ k0) >>> 0;
    const next2 = (high0 ^ c3 ^ k1) >>> 0;
    c0 = next0;
    c1 = low1;
    c2 = next2;
    c3 = low0;
  }
  return [c0, c1, c2, c3];
}

/** CPU mirror of WGSL `philoxUnitFloat`: exact f32 value in `[0, 1)` from the top 24 bits. */
export function getPhiloxUnitFloat(word: number): number {
  return (word >>> 8) / 16777216;
}

/** CPU mirror of WGSL `philoxOpenUnitFloat`: exact f32 value in the open interval `(0, 1)`. */
export function getPhiloxOpenUnitFloat(word: number): number {
  return ((word >>> 9) + 0.5) / 8388608;
}
