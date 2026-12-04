import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./exact-float32-product-wgsl-xcsNQi7t.js";import{n}from"./uint64-wgsl-j3I60ZlC.js";import{_ as r}from"./gpu-contributor-utils-OuVhDNj4.js";var i=`
fn roundExactRouteCostMagnitude(magnitude: ptr<function, array<u32, SUM_WORDS>>) -> u32 {
  var word = SUM_WORDS;
  var highWord = 0u;
  // contract-allow: locates the highest set bit in a fixed nine-word route cost.
  loop {
    if (word == 0u) { return 0u; }
    word--;
    highWord = (*magnitude)[word];
    if (highWord != 0u) { break; }
  }
  let highestBit = word * 32u + firstLeadingBit(highWord);
  // This range covers subnormals and the first normal binade without rounding.
  if (highestBit <= 23u) { return highWord; }
  if (highestBit > 276u) { return INFINITY_BITS; }

  let shift = highestBit - 23u;
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var significand = (*magnitude)[firstWord] >> bit;
  if (bit != 0u) {
    significand |= (*magnitude)[firstWord + 1u] << (32u - bit);
  }
  significand &= 0x00ffffffu;

  let halfway = shift - 1u;
  let halfwayWord = halfway / 32u;
  let halfwayMask = 1u << (halfway % 32u);
  let halfwayBits = (*magnitude)[halfwayWord];
  if ((halfwayBits & halfwayMask) != 0u) {
    var sticky = (halfwayBits & (halfwayMask - 1u)) != 0u;
    // contract-allow: checks the low words of a fixed nine-word route cost for ties-to-even.
    for (var lowerWord = 0u; lowerWord < halfwayWord; lowerWord++) {
      sticky = sticky || (*magnitude)[lowerWord] != 0u;
    }
    significand += u32(sticky || (significand & 1u) != 0u);
  }
  // The leading significand bit contributes one to the biased exponent. A rounding carry
  // contributes another, including the carry to infinity.
  return (shift << 23u) + significand;
}
`,a=`GPUNetworkStopTour`,o=`network-stop-tour`;function s(t,n,r,i){let a=n??`exact`;return e(t,a===`exact`||a===`two-opt`,`method must be 'exact' or 'two-opt'`),e(t,a===`two-opt`||r===void 0,`maximumIterations is supported only with method 'two-opt'`),e(t,a===`two-opt`||!i,`initialOrder is supported only with method 'two-opt'`),a}function c(e,t,n,i,a){let o=s(e,n,i,a);r(e,`stopCount (matrix.rowCount)`,t,2,o===`exact`?12:128);let c=o===`exact`?0:i??8;return r(e,`maximumIterations`,c,0,16),{method:o,maximumIterations:c}}function l(e){let t=[e*e];for(;t[t.length-1]>1;)t.push(Math.ceil(t[t.length-1]/16));return t}var u=`
const NONE: u32 = 0xffffffffu;
const INFINITY_BITS: u32 = 0x7f800000u;
const READY_WORD: u32 = 0u;
const ITERATION_WORD: u32 = 1u;
const CONVERGED_WORD: u32 = 2u;
const BEST_WORD: u32 = 3u;
const ORDER_WORD: u32 = 13u;
const SUM_WORDS: u32 = 9u;
const SCORE_WORDS: u32 = 10u;
`,d=`
${u}
alias TourSum = array<u32, 9>;
struct TourScore {
  sum: TourSum,
  key: u32,
}

fn missingTourScore() -> TourScore {
  var empty: TourSum;
  return TourScore(empty, NONE);
}

fn betterTourScore(candidate: TourScore, best: TourScore) -> bool {
  if (candidate.key == NONE) { return false; }
  if (best.key == NONE) { return true; }
  // contract-allow: compares the fixed nine-word exact cost from most to least significant.
  for (var remaining = SUM_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (candidate.sum[word] != best.sum[word]) {
      return candidate.sum[word] < best.sum[word];
    }
  }
  return candidate.key < best.key;
}
`,f=`
fn loadTourScore(scoreIndex: u32) -> TourScore {
  let base = recordsOffset + scoreIndex * SCORE_WORDS;
  var score: TourScore;
  // contract-allow: loads the fixed nine-word cost of one candidate.
  for (var word = 0u; word < SUM_WORDS; word++) {
    score.sum[word] = records[base + word];
  }
  score.key = records[base + SUM_WORDS];
  return score;
}

fn storeTourScore(scoreIndex: u32, score: TourScore) {
  let base = recordsOffset + scoreIndex * SCORE_WORDS;
  // contract-allow: stores the fixed nine-word cost of one candidate.
  for (var word = 0u; word < SUM_WORDS; word++) {
    records[base + word] = score.sum[word];
  }
  records[base + SUM_WORDS] = score.key;
}
`,p=`
fn storeBestTourScore(score: TourScore) {
  // contract-allow: stores a fixed nine-word cost and one key.
  for (var word = 0u; word < SUM_WORDS; word++) {
    state[stateOffset + BEST_WORD + word] = score.sum[word];
  }
  state[stateOffset + BEST_WORD + SUM_WORDS] = score.key;
}
`;function m(e,r){return`
const STOP_COUNT: u32 = ${e}u;
const END_STOP: u32 = ${e-1}u;
${n}
${t(9)}

fn getArcBits(sourceRow: u32, destinationRow: u32) -> u32 {
  let bits = arcCosts[arcCostsOffset + ${r?`destinationRow * STOP_COUNT + sourceRow`:`sourceRow * STOP_COUNT + destinationRow`}];
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return 0u; }
  return select(bits, INFINITY_BITS, bits >= INFINITY_BITS);
}

fn addArcCost(sum: ptr<function, TourSum>, bits: u32) {
  if (bits == 0u) { return; }
  // Reuse the shared shifted-magnitude add with a single significand in units of 2^-149.
  addExactShiftedMagnitude(sum, vec3u(getExactFloat32Significand(bits), 0u, 0u),
    getExactFloat32Shift(bits), false);
}
`}var h=`
fn getReversedStop(position: u32, firstPosition: u32, lastPosition: u32) -> u32 {
  if (position >= firstPosition && position <= lastPosition) {
    return state[stateOffset + ORDER_WORD + firstPosition + lastPosition - position];
  }
  return state[stateOffset + ORDER_WORD + position];
}

fn scoreTour(firstPosition: u32, lastPosition: u32, moveKey: u32) -> TourScore {
  var sum: TourSum;
  var previousStop = 0u;
  // contract-allow: visits at most 127 directed legs of one reversal.
  for (var position = 1u; position < STOP_COUNT; position++) {
    let nextStop = getReversedStop(position, firstPosition, lastPosition);
    let arc = getArcBits(previousStop, nextStop);
    if (arc == INFINITY_BITS) { return missingTourScore(); }
    addArcCost(&sum, arc);
    previousStop = nextStop;
  }
  return TourScore(sum, moveKey);
}
`,g=`
override SUBSET_SIZE: u32;
const SUBSET_STRIDE = END_STOP;
const INTERIOR_COUNT: u32 = u32(STOP_COUNT - 2u);

fn getSubsetIndex(remaining: u32, currentStop: u32) -> u32 {
  return remaining * SUBSET_STRIDE + currentStop;
}
`,_=`
  if (state[stateOffset + READY_WORD] == 0u) { return; }
  let remaining = index / SUBSET_STRIDE;
  let currentStop = index % SUBSET_STRIDE;
  if (countOneBits(remaining) != SUBSET_SIZE) { return; }
  if (currentStop > 0u) {
    if (((1u << (currentStop - 1u)) & remaining) != 0u) { return; }
  }
  var best = missingTourScore();
  if (remaining == 0u) {
    let arc = getArcBits(currentStop, END_STOP);
    if (arc != INFINITY_BITS) {
      var sum: TourSum;
      addArcCost(&sum, arc);
      best = TourScore(sum, END_STOP);
    }
  } else {
    // contract-allow: at most ten interior stops contribute predecessor-layer candidates.
    for (var nextStop = 1u; nextStop <= INTERIOR_COUNT; nextStop++) {
      let stopBit = 1u << (nextStop - 1u);
      if ((remaining & stopBit) == 0u) { continue; }
      let arc = getArcBits(currentStop, nextStop);
      if (arc == INFINITY_BITS) { continue; }
      let suffix = loadTourScore(getSubsetIndex(remaining ^ stopBit, nextStop));
      if (suffix.key == NONE) { continue; }
      var sum = suffix.sum;
      addArcCost(&sum, arc);
      let candidate = TourScore(sum, nextStop);
      if (betterTourScore(candidate, best)) { best = candidate; }
    }
  }
  storeTourScore(index, best);
`,v=`
  var best = missingTourScore();
  let firstScore = index * 16u;
  // contract-allow: fixed fan-in of at most 16 exact composite scores per reduction step.
  for (var offset = 0u; offset < 16u; offset++) {
    let scoreIndex = firstScore + offset;
    if (scoreIndex >= INPUT_COUNT) { break; }
    let candidate = loadTourScore(INPUT_BASE + scoreIndex);
    if (betterTourScore(candidate, best)) { best = candidate; }
  }
  storeTourScore(OUTPUT_BASE + index, best);
`,y=`
${i}
fn roundTourCost() -> u32 {
  var magnitude: array<u32, SUM_WORDS>;
  // contract-allow: loads the nine words of the exact route cost.
  for (var word = 0u; word < SUM_WORDS; word++) {
    magnitude[word] = state[stateOffset + BEST_WORD + word];
  }
  return roundExactRouteCostMagnitude(&magnitude);
}
`;export{v as a,d as c,o as d,a as f,i as h,f as i,p as l,c as m,g as n,y as o,l as p,u as r,h as s,_ as t,m as u};