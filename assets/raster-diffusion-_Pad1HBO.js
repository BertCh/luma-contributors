import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,I as n,M as r,N as i,_ as a,j as o,v as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as l}from"./gpu-raster-DyQ7IG51.js";import{d as u,n as d}from"./construction-snapshot-DoJVhTks.js";import{b as f,c as p,d as m,i as h,r as g,u as _}from"./raster-band-utils-CSuUYOxG.js";import{a as v,n as y}from"./raster-grid-metadata-DO6MhI3g.js";import{r as b}from"./raster-storage-preflight-7PdhsIKy.js";import{r as x,s as S}from"./fixed-point-accumulator-UHrsJ1AF.js";import{h as C,p as w,r as T}from"./wgsl-common-BKrfDSni.js";import{d as E,o as D,s as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as k,r as A,t as j}from"./raster-diffusion-arithmetic-wgsl-CJO_dE3x.js";import{t as M}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as N}from"./raster-band-CkYV6eRc.js";import{t as P}from"./gpu-raster-grid-Czdi1kaA.js";import{n as F}from"./define-run-CmSjKmXo.js";import{a as I}from"./pointer-overlay-BrluZLp7.js";import{ul as L}from"./entry-preview-BpX85BBF.js";import{t as R}from"./bands-B1XJ904f.js";var ee=.25,te=65536,z=1024,B=1073741823,V=2**-126;function ne(e){let t=`raster-diffusion`,{timeStep:n,uniformDiffusivity:r=0,dirichletValue:i=0,solverTolerance:a=1e-6,massTolerance:o=1e-5,grid:s}=e;U(t,`timeStep`,n),c(t,`uniformDiffusivity`,r,0),c(t,`dirichletValue`,i),c(t,`solverTolerance`,a,0),c(t,`massTolerance`,o,0,1);let l=0;return s!==void 0&&(l=Math.fround(H(t,s.affine)),c(t,`grid.affine cell area`,l**2,V)),Float32Array.of(n,r,i,a,o,l)}function H(t,n){e(t,Array.isArray(n)&&n.length===6&&n.every(Number.isFinite),`grid.affine must be six finite values`);let[r,i,,a,o]=n;return e(t,i===0&&a===0&&r!==0&&Math.abs(r)===Math.abs(o),`grid.affine must describe an axis-aligned square grid with nonzero cell size`),Math.abs(r)}function U(e,t,n){c(e,t,n,V)}function re(t,n,r,i,a){U(t,`maximumTimeStep`,n),c(t,`maximumDiffusivity`,r,0),e(t,r===0||r>=V,`maximumDiffusivity must be zero or a positive normal float32`);let o=i*i;c(t,`grid.affine cell area`,o,V);let s=Math.fround(i),l=s**2;c(t,`grid.affine cell area`,l,V);let u=Math.fround(n)*Math.fround(r)/l,d=a===`explicit`?ee:te;return e(t,n*r/o<=d&&u<=d,`maximumTimeStep * maximumDiffusivity / cellSize^2 must be <= ${d} for ${a}`),s}var W=`
const TIME_STEP: u32 = 0u;
const UNIFORM_DIFFUSIVITY: u32 = 1u;
const BOUNDARY_VALUE: u32 = 2u;
const SOLVER_TOLERANCE: u32 = 3u;
const MASS_TOLERANCE: u32 = 4u;
const DIFFUSIVITY_BOUND: u32 = 5u;
const CELL_AREA: u32 = 6u;
`,ie=`
fn isDiffusionCoefficient(value: f32, maximum: f32) -> bool {
  let bits = bitcast<u32>(value);
  return bits <= (bitcast<u32>(maximum) & 0x7fffffffu) || bits == 0x80000000u;
}
`,G=`
const INVALID_COUNT: u32 = 0u;
const COMPLETED_STEPS: u32 = 1u;
const TOTAL_ITERATIONS: u32 = 2u;
const LOCAL_ITERATIONS: u32 = 3u;
const LIMIT_REACHED: u32 = 4u;
const SOLVING: u32 = 5u;
const CHANGED: u32 = 6u;
const CANDIDATE_INVALID_COUNT: u32 = 7u;
`,K=`
const INACTIVE: u32 = 0u;
const EVOLVING: u32 = 1u;
const PINNED: u32 = 2u;
`,q=`
override WIDTH: u32;
override HEIGHT: u32;
fn isBoundary(cell: u32) -> bool {
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  return column == 0u || row == 0u || column + 1u == WIDTH || row + 1u == HEIGHT;
}
// An off-grid face returns its center. The conductance pass gives it zero weight.
fn getNeighbor(cell: u32, face: u32) -> u32 {
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  switch face {
    case 0u: { if (column > 0u) { return cell - 1u; } }
    case 1u: { if (column + 1u < WIDTH) { return cell + 1u; } }
    case 2u: { if (row > 0u) { return cell - WIDTH; } }
    default: { if (row + 1u < HEIGHT) { return cell + WIDTH; } }
  }
  return cell;
}
`;function ae(e){return{declarations:`${W}
${G}
${w}
${A}
${k}
${e?``:ie}
override MAXIMUM_TIME_STEP: f32;
override MAXIMUM_DIFFUSIVITY: f32;
override MINIMUM_CELL_SIZE: f32;`,body:`
  let timeStep = parameters[parametersOffset];
  let uniformDiffusivity = parameters[parametersOffset + 1u];
  let boundaryValue = parameters[parametersOffset + 2u];
  let solverTolerance = parameters[parametersOffset + 3u];
  let packedMassTolerance = parameters[parametersOffset + 4u];
  let massTolerance = select(packedMassTolerance, 0.0, bitcast<u32>(packedMassTolerance) == 0x80000000u);
  let packedCellSize = parameters[parametersOffset + 5u];
  let cellSize = select(packedCellSize, MINIMUM_CELL_SIZE, bitcast<u32>(packedCellSize) == 0u);
  var cellArea = 0.0;
  if (isFiniteValue(cellSize) && cellSize >= MINIMUM_CELL_SIZE) {
    let area = multiplyDiffusionFloats(cellSize, cellSize, 0);
    cellArea = area.value;
  }
  let valid =
    isFiniteValue(timeStep) && timeStep >= ${V} &&
    timeStep <= MAXIMUM_TIME_STEP &&
    isFiniteValue(cellArea) && cellArea >= ${V} &&
    isFiniteValue(boundaryValue) &&
    isFiniteValue(solverTolerance) && solverTolerance >= 0.0 &&
    isFiniteValue(massTolerance) && massTolerance >= 0.0 && massTolerance <= 1.0
    ${e?``:`&& isDiffusionCoefficient(uniformDiffusivity, MAXIMUM_DIFFUSIVITY)`};
  settings[settingsOffset + TIME_STEP] = select(0.0, timeStep, valid);
  settings[settingsOffset + UNIFORM_DIFFUSIVITY] = uniformDiffusivity;
  settings[settingsOffset + BOUNDARY_VALUE] = boundaryValue;
  settings[settingsOffset + SOLVER_TOLERANCE] = solverTolerance;
  settings[settingsOffset + MASS_TOLERANCE] = massTolerance;
  settings[settingsOffset + DIFFUSIVITY_BOUND] = MAXIMUM_DIFFUSIVITY;
  settings[settingsOffset + CELL_AREA] = select(1.0, cellArea, valid);
  atomicStore(&control[controlOffset + INVALID_COUNT], u32(!valid));
  atomicStore(&control[controlOffset + COMPLETED_STEPS], 0u);
  atomicStore(&control[controlOffset + TOTAL_ITERATIONS], 0u);
  atomicStore(&control[controlOffset + LOCAL_ITERATIONS], 0u);
  atomicStore(&control[controlOffset + LIMIT_REACHED], 0u);
  atomicStore(&control[controlOffset + SOLVING], 0u);
  atomicStore(&control[controlOffset + CHANGED], 0u);
  atomicStore(&control[controlOffset + CANDIDATE_INVALID_COUNT], 0u);`}}function oe(e){return{declarations:`${e.dirichlet?q:``}
${K}
${W}
${G}
${C}
${w}
${e.hasDiffusivity?ie:``}
${e.hasSource?`${A}
${k}`:``}`,body:`
  let value = state[stateOffset + index];
  domain[domainOffset + index] = INACTIVE;
  forcing[forcingOffset + index] = 0.0;
  if (isNanValue(value) ${e.hasValidity?`|| validity[validityOffset + index] == 0u`:``}) { return; }
  let pinned = ${e.dirichlet?`isBoundary(index)`:`false`};
  domain[domainOffset + index] = select(EVOLVING, PINNED, pinned);
  var valid = isFiniteValue(value);
  ${e.hasDiffusivity?`
  let coefficient = diffusivity[diffusivityOffset + index];
  valid = valid && isDiffusionCoefficient(coefficient, settings[settingsOffset + DIFFUSIVITY_BOUND]);`:``}
  ${e.hasSource?`
  if (!pinned) {
    let rate = sourceRate[sourceRateOffset + index];
    if (!isFiniteValue(rate)) {
      valid = false;
    } else {
      let increment = multiplyDiffusionFloats(settings[settingsOffset + TIME_STEP], rate, 0);
      valid = valid && increment.valid != 0u;
      forcing[forcingOffset + index] = increment.value;
    }
  }`:``}
  if (!valid) { atomicAdd(&control[controlOffset + INVALID_COUNT], 1u); }`}}function se(e){return{declarations:`${q}
${K}
${W}
${G}
${A}
override MAXIMUM_WEIGHT: f32;

fn getDiffusionFaceWeight(first: f32, second: f32, time: DiffusionFloatParts,
    area: DiffusionFloatParts) -> DiffusionArithmeticResult {
  let firstBits = bitcast<u32>(first) & 0x7fffffffu;
  let secondBits = bitcast<u32>(second) & 0x7fffffffu;
  let smaller = splitDiffusionFloat(bitcast<f32>(min(firstBits, secondBits)));
  if (smaller.fraction == 0.0) { return DiffusionArithmeticResult(0.0, 1u); }
  let larger = splitDiffusionFloat(bitcast<f32>(max(firstBits, secondBits)));
  let gap = smaller.exponent - larger.exponent;
  // Terms below this range cannot affect the float32 denominator 1 + ratio.
  var ratio = 0.0;
  if (gap >= -25) {
    let scaledRatio = scaleDiffusionFloat(smaller.fraction / larger.fraction, gap);
    ratio = scaledRatio.value;
  }
  let fraction = (time.fraction * smaller.fraction) * (2.0 / (1.0 + ratio)) / area.fraction;
  let weight = scaleDiffusionFloat(fraction, time.exponent + smaller.exponent - area.exponent);
  // The construction envelope bounds the exact weight. Clamp division rounding at its edge.
  if (weight.valid == 0u || (bitcast<u32>(weight.value) & 0x7fffffffu) > bitcast<u32>(MAXIMUM_WEIGHT)) {
    return DiffusionArithmeticResult(MAXIMUM_WEIGHT, 1u);
  }
  // A positive weight rounded to zero can still give a representable flux for a large state.
  return DiffusionArithmeticResult(weight.value, u32(bitcast<u32>(weight.value) != 0u));
}`,body:`
  let time = splitDiffusionFloat(settings[settingsOffset + TIME_STEP]);
  let area = splitDiffusionFloat(settings[settingsOffset + CELL_AREA]);
  ${e?`let coefficient = diffusivity[diffusivityOffset + index];`:`let coefficient = settings[settingsOffset + UNIFORM_DIFFUSIVITY];
  let uniformWeight = getDiffusionFaceWeight(coefficient, coefficient, time, area);`}
  var valid = true;
  for (var face = 0u; face < 4u; face += 1u) {
    let neighbor = getNeighbor(index, face);
    var weight = DiffusionArithmeticResult(0.0, 1u);
    if (neighbor != index && domain[domainOffset + index] == EVOLVING &&
        domain[domainOffset + neighbor] != INACTIVE) {
      weight = ${e?`getDiffusionFaceWeight(coefficient, diffusivity[diffusivityOffset + neighbor], time, area)`:`uniformWeight`};
    }
    faces[facesOffset + 4u * index + face] = weight.value;
    valid = valid && weight.valid != 0u;
  }
  if (!valid) { atomicAdd(&control[controlOffset + INVALID_COUNT], 1u); }`}}var ce=`
fn getDiffusionExplicitValue(cell: u32, previous: f32, weights: vec4f, centerWeight: f32,
    power: i32) -> DiffusionArithmeticResult {
  // A dominant center retains accuracy for small fluxes; near the stability limit a
  // direct weighted stencil avoids cancelling the center against rounded differences.
  let useStencil = centerWeight <= 0.5;
  var minimum = previous;
  var maximum = previous;
  var value = DiffusionArithmeticResult(0.0, 1u);
  if (useStencil) { value = multiplyDiffusionFloats(previous, centerWeight, power); }
  for (var face = 0u; face < 4u; face += 1u) {
    let weight = weights[face];
    if (bitcast<u32>(weight) != 0u) {
      let sampleValue = getDiffusionNeighborValue(cell, face);
      minimum = min(minimum, sampleValue);
      maximum = max(maximum, sampleValue);
      var contribution: DiffusionArithmeticResult;
      if (useStencil) {
        contribution = multiplyDiffusionFloats(sampleValue, weight, power);
      } else {
        contribution = getDiffusionWeightedDifference(sampleValue, previous, weight, power);
      }
      if (contribution.valid == 0u) { return contribution; }
      value = addDiffusionFloats(value.value, contribution.value);
      if (value.valid == 0u) { return value; }
    }
  }
  if (!useStencil) {
    let scaledPrevious = scaleDiffusionFloat(previous, power);
    value = addDiffusionFloats(scaledPrevious.value, value.value);
    if (value.valid == 0u) { return value; }
  }
  // The source-free result lies inside the stencil range, including exact constant fields.
  let lower = scaleDiffusionFloat(minimum, power);
  let upper = scaleDiffusionFloat(maximum, power);
  return scaleDiffusionFloat(clamp(value.value, lower.value, upper.value), -power);
}`,le=`${M}
fn getDiffusionCorrection(cell: u32, previous: f32, weights: vec4f, inverseDiagonal: f32,
    power: i32) -> DiffusionArithmeticResult {
  var correction = getDiffusionWeightedDifference(state[stateOffset + cell], previous, inverseDiagonal, power);
  if (correction.valid == 0u) { return correction; }
  // Recover each addition's float32 rounding error before larger terms can cancel.
  var roundingError = 0.0;
  for (var face = 0u; face < 4u; face += 1u) {
    if (bitcast<u32>(weights[face]) != 0u) {
      let weight = multiplyDiffusionFloats(weights[face], inverseDiagonal, 0);
      // A zero scaled weight would silently remove an open face before applying its gradient.
      if (bitcast<u32>(weight.value) == 0u) { return DiffusionArithmeticResult(0.0, 0u); }
      let sampleValue = getDiffusionNeighborValue(cell, face);
      let flux = getDiffusionWeightedDifference(sampleValue, previous, weight.value, power);
      if (flux.valid == 0u) { return flux; }
      let next = addDiffusionFloats(correction.value, flux.value);
      if (next.valid == 0u) { return next; }
      roundingError += getAdditionRoundingError(correction.value, flux.value, next.value);
      correction = next;
    }
  }
  let sourceCorrection = multiplyDiffusionFloats(forcing[forcingOffset + cell], inverseDiagonal, power);
  let total = addDiffusionFloats(correction.value, sourceCorrection.value);
  if (total.valid == 0u) { return total; }
  roundingError += getAdditionRoundingError(correction.value, sourceCorrection.value, total.value);
  return addDiffusionFloats(total.value, roundingError);
}`;function J(e){return{declarations:`${q}
${K}
${W}
${G}
${A}
${k}
${j}

fn getDiffusionNeighborValue(cell: u32, face: u32) -> f32 {
  let neighbor = getNeighbor(cell, face);
  return select(estimate[estimateOffset + neighbor], settings[settingsOffset + BOUNDARY_VALUE],
    domain[domainOffset + neighbor] == PINNED);
}
${e?le:ce}`,body:`
  let cellType = domain[domainOffset + index];
  let previous = estimate[estimateOffset + index];
  if (cellType == INACTIVE) {
    candidate[candidateOffset + index] = previous;
    return;
  }
  if (cellType == PINNED) {
    candidate[candidateOffset + index] = settings[settingsOffset + BOUNDARY_VALUE];
    return;
  }
  let base = facesOffset + 4u * index;
  let weights = vec4f(faces[base], faces[base + 1u], faces[base + 2u], faces[base + 3u]);
  ${e?de:ue}`}}var ue=`
  // Sum deficits from the face stability limit to retain a small positive center weight.
  let centerWeight = (((0.25 - weights.x) + (0.25 - weights.y)) + (0.25 - weights.z)) +
    (0.25 - weights.w);
  var diffused = getDiffusionExplicitValue(index, previous, weights, centerWeight, 0);
  if (diffused.valid == 0u) {
    // Quarter units keep the weighted sum and the extreme signed inputs in range.
    diffused = getDiffusionExplicitValue(index, previous, weights, centerWeight, -2);
  }
  var updated = diffused;
  if (diffused.valid != 0u) {
    updated = addDiffusionFloats(diffused.value, forcing[forcingOffset + index]);
  }
  if (updated.valid == 0u) {
    atomicAdd(&control[controlOffset + INVALID_COUNT], 1u);
    candidate[candidateOffset + index] = previous;
    return;
  }
  candidate[candidateOffset + index] = updated.value;`,de=`
  let inverseDiagonal = 1.0 / (1.0 + ((weights.x + weights.y) + weights.z) + weights.w);
  var power = 0;
  var correction = getDiffusionCorrection(index, previous, weights, inverseDiagonal, power);
  if (correction.valid == 0u) {
    // Scale the residual to quarter units before attempting cancellation with the old value.
    power = -2;
    correction = getDiffusionCorrection(index, previous, weights, inverseDiagonal, power);
  }
  if (correction.valid == 0u) {
    atomicAdd(&control[controlOffset + INVALID_COUNT], 1u);
    candidate[candidateOffset + index] = previous;
    return;
  }
  // The global residual decides acceptance even when a cell's candidate rounds back to previous.
  let tolerance = scaleDiffusionFloat(settings[settingsOffset + SOLVER_TOLERANCE], power);
  if (abs(correction.value) > tolerance.value) { atomicOr(&control[controlOffset + CHANGED], 1u); }
  let scaledPrevious = scaleDiffusionFloat(previous, power);
  let scaledCandidate = addDiffusionFloats(scaledPrevious.value, correction.value);
  if (scaledCandidate.valid != 0u) {
    let updated = scaleDiffusionFloat(scaledCandidate.value, -power);
    if (updated.valid != 0u) {
      candidate[candidateOffset + index] = updated.value;
      return;
    }
  }
  atomicAdd(&control[controlOffset + CANDIDATE_INVALID_COUNT], 1u);
  candidate[candidateOffset + index] = previous;`,Y=`GPURasterDiffusion`,fe=1024,X=16,Z=`
const MASS_VALUE_COUNT: u32 = 4u;
const BEFORE_MASS: u32 = 0u;
const AFTER_MASS: u32 = 1u;
const FORCING_MASS: u32 = 2u;
const CHANGE_MASS: u32 = 3u;
`;function pe(e,t,n){let{state:r,domain:i,forcing:a,settings:o,control:s,output:c,stepCount:l}=n,d=r.length,f=Math.min(d,fe),p=Math.ceil(Math.log2(d*(l+2))),m=u(e,`${t}-mass-initial`,`float32`,d),h=u(e,`${t}-mass-scale`,`uint32`,1),g=u(e,`${t}-mass-shards`,`uint32`,f*X),_=u(e,`${t}-mass-totals`,`uint32`,X),v=E(`state`,r),y=E(`initial`,m),b=E(`control`,s),C=E(`massScale`,h),w=[b,E(`domain`,i),v,y,E(`forcing`,a)],D=`${G}\n${x}`,j=`if (control[controlOffset + INVALID_COUNT] != 0u || domain[domainOffset + index] == 0u) { return; }`;return{snapshot:O(e,{id:`${t}-mass-snapshot`,operation:Y,invocationCount:d,bindings:[v,E(`initial`,m,`read_write`)],body:`initial[initialOffset + index] = state[stateOffset + index];`}),massNodes:[O(e,{id:`${t}-mass-clear`,operation:Y,invocationCount:g.length,bindings:[E(`massScale`,h,`read_write`),E(`shards`,g,`read_write`),E(`totals`,_,`read_write`)],body:`
  shards[shardsOffset + index] = 0u;
  if (index < ${X}u) { totals[totalsOffset + index] = 0u; }
  if (index == 0u) { massScale[massScaleOffset] = 0u; }`}),O(e,{id:`${t}-mass-scale`,operation:Y,invocationCount:d,bindings:[...w,E(`massScale`,h,`atomic`)],declarations:D,body:`
  ${j}
  let before = getFixedPointExponentBits(initial[initialOffset + index]);
  let after = getFixedPointExponentBits(state[stateOffset + index]);
  let source = getFixedPointExponentBits(forcing[forcingOffset + index]);
  atomicMax(&massScale[massScaleOffset], max(max(before, after), source));`}),O(e,{id:`${t}-mass-accumulate`,operation:Y,invocationCount:d,bindings:[...w,C,E(`shards`,g,`atomic`)],constants:{MASS_SHARD_COUNT:f,MASS_HEADROOM:p},declarations:`${D}
${Z}
${S(`shards`)}
override MASS_SHARD_COUNT: u32;
override MASS_HEADROOM: u32;

fn losesMassUnit(value: f32, unit: i32) -> u32 {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitude == 0u) { return 0u; }
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = unit - (i32(max(1u, exponent)) - 150);
  if (shift <= 0) { return 0u; }
  if (shift >= 24) { return 1u; }
  return u32((significand & ((1u << u32(shift)) - 1u)) != 0u);
}

fn accumulateDiffusionMass(slot: u32, value: vec3u, inexactCount: u32) {
  addFixedPointToShards(slot, value);
  if (inexactCount != 0u) {
    let countBase = shardsOffset + 3u * MASS_SHARD_COUNT * MASS_VALUE_COUNT;
    atomicAdd(&shards[countBase + slot], inexactCount);
  }
}`,body:`
  ${j}
  let unit = getFixedPointUnitExponent(massScale[massScaleOffset], MASS_HEADROOM);
  let slot = (index % MASS_SHARD_COUNT) * MASS_VALUE_COUNT;
  let before = initial[initialOffset + index];
  let after = state[stateOffset + index];
  let source = forcing[forcingOffset + index];
  let beforeUnits = quantizeFixedPoint(before, unit);
  let afterUnits = quantizeFixedPoint(after, unit);
  let beforeLoss = losesMassUnit(before, unit);
  let afterLoss = losesMassUnit(after, unit);
  accumulateDiffusionMass(slot + BEFORE_MASS, beforeUnits, beforeLoss);
  accumulateDiffusionMass(slot + AFTER_MASS, afterUnits, afterLoss);
  accumulateDiffusionMass(slot + FORCING_MASS, quantizeFixedPoint(source, unit), losesMassUnit(source, unit));
  if (bitcast<u32>(before) != bitcast<u32>(after)) {
    let change = addFixedPoint(afterUnits, negateFixedPoint(beforeUnits));
    accumulateDiffusionMass(slot + CHANGE_MASS, change, beforeLoss + afterLoss);
  }`}),O(e,{id:`${t}-mass-merge`,operation:Y,invocationCount:f*4,bindings:[E(`shards`,g),E(`totals`,_,`atomic`)],constants:{MASS_SHARD_COUNT:f},declarations:`${Z}
override MASS_SHARD_COUNT: u32;
${S(`totals`)}`,body:`
  let kind = index % MASS_VALUE_COUNT;
  let word = shardsOffset + 3u * index;
  addFixedPointToTotals(kind, vec3u(shards[word], shards[word + 1u], shards[word + 2u]));
  let count = shards[shardsOffset + 3u * MASS_SHARD_COUNT * MASS_VALUE_COUNT + index];
  if (count != 0u) { atomicAdd(&totals[totalsOffset + 3u * MASS_VALUE_COUNT + kind], count); }`}),O(e,{id:`${t}-mass-balance`,operation:Y,invocationCount:1,bindings:[b,E(`settings`,o),C,E(`totals`,_),...c.massBalance?[E(`massBalance`,c.massBalance,`read_write`)]:[],...c.status.massConserved?[E(`massConserved`,c.status.massConserved,`read_write`)]:[]],constants:{MASS_HEADROOM:p},declarations:`${Z}
${G}
${W}
${x}
${T}
${A}
${k}
override MASS_HEADROOM: u32;

fn loadDiffusionMass(kind: u32) -> vec3u {
  let word = totalsOffset + 3u * kind;
  return vec3u(totals[word], totals[word + 1u], totals[word + 2u]);
}

fn getDiffusionMassLoss(kind: u32) -> f32 {
  return f32(totals[totalsOffset + 3u * MASS_VALUE_COUNT + kind]);
}

fn multiplyDiffusionMass(value: vec3u, steps: u32) -> vec3u {
  // Multiply the signed total modulo 2^96. Construction leaves room for every time step.
  let low = multiplyUint32Wide(value.x, steps);
  let middle = multiplyUint32Wide(value.y, steps);
  let middleWord = middle.y + low.x;
  let carry = u32(middleWord < middle.y);
  return vec3u(low.y, middleWord, value.z * steps + middle.x + carry);
}`,body:`
  let steps = control[controlOffset + COMPLETED_STEPS];
  let rateUnits = loadDiffusionMass(FORCING_MASS);
  let forcingUnits = multiplyDiffusionMass(rateUnits, steps);
  let changeUnits = loadDiffusionMass(CHANGE_MASS);
  let negativeForcingUnits = negateFixedPoint(forcingUnits);
  let balanceUnits = addFixedPoint(changeUnits, negativeForcingUnits);
  // Normalize all totals in the same units. Their floats stay in range even for very large sums.
  let exponent = getFixedPointUnitExponent(massScale[massScaleOffset], MASS_HEADROOM) + 95;
  let before = getFixedPointFloat(loadDiffusionMass(BEFORE_MASS), -95);
  let after = getFixedPointFloat(loadDiffusionMass(AFTER_MASS), -95);
  let added = getFixedPointFloat(forcingUnits, -95);
  let error = getFixedPointFloat(balanceUnits, -95);
  let area = settings[settingsOffset + CELL_AREA];
  let physicalBefore = multiplyDiffusionFloats(before, area, exponent);
  let physicalAfter = multiplyDiffusionFloats(after, area, exponent);
  let physicalAdded = multiplyDiffusionFloats(added, area, exponent);
  let physicalError = multiplyDiffusionFloats(error, area, exponent);
  let valid = control[controlOffset + INVALID_COUNT] == 0u && physicalBefore.valid != 0u &&
    physicalAfter.valid != 0u && physicalAdded.valid != 0u && physicalError.valid != 0u;
  ${c.massBalance?`
  let missing = getNaN();
  massBalance[massBalanceOffset] = select(missing, physicalBefore.value, valid);
  massBalance[massBalanceOffset + 1u] = select(missing, physicalAfter.value, valid);
  massBalance[massBalanceOffset + 2u] = select(missing, physicalAdded.value, valid);
  massBalance[massBalanceOffset + 3u] = select(missing, physicalError.value, valid);`:``}
  ${c.status.massConserved?`
  massConserved[massConservedOffset] = 0u;
  if (!valid) { return; }
  // Each inexact operand loses at most one unit. Expand the upper bound and shrink the lower
  // bounds by 16 f32 unit roundoffs to cover decoding, count conversion, and threshold arithmetic.
  let unit = 0x1p-95;
  let upperMargin = 1.0 + 0x1p-20;
  let lowerMargin = 1.0 - 0x1p-20;
  let sourceLoss = getDiffusionMassLoss(FORCING_MASS) * f32(steps);
  let errorBound = (abs(error) + unit * (getDiffusionMassLoss(CHANGE_MASS) + sourceLoss)) * upperMargin;
  let beforeLower = abs(before) * lowerMargin - unit * getDiffusionMassLoss(BEFORE_MASS) * upperMargin;
  let afterLower = abs(after) * lowerMargin - unit * getDiffusionMassLoss(AFTER_MASS) * upperMargin;
  let sourceLower = abs(added) * lowerMargin - unit * sourceLoss * upperMargin;
  let referenceLower = max(0.0, max(max(beforeLower, afterLower), sourceLower)) * lowerMargin;
  let tolerance = settings[settingsOffset + MASS_TOLERANCE];
  let relativeLimit = tolerance * referenceLower * lowerMargin;
  let toleranceParts = splitDiffusionFloat(tolerance);
  let areaParts = splitDiffusionFloat(area);
  let unitFloor = scaleDiffusionFloat((toleranceParts.fraction / areaParts.fraction) * lowerMargin,
    toleranceParts.exponent - areaParts.exponent - exponent);
  let errorMagnitude = bitcast<u32>(errorBound) & 0x7fffffffu;
  let relativeMagnitude = bitcast<u32>(relativeLimit) & 0x7fffffffu;
  let floorMagnitude = bitcast<u32>(unitFloor.value) & 0x7fffffffu;
  massConserved[massConservedOffset] = u32(errorMagnitude <= relativeMagnitude ||
    unitFloor.valid == 0u || errorMagnitude <= floorMagnitude);`:``}`})]}}var Q=`GPURasterDiffusion`;function me(e,t,n,r){let{grid:i,output:a}=n,{width:o,height:s}=i,c=o*s,l=n.state.storage.values,d=a.alternate,f=n.method===`implicit-jacobi`,p=!!(a.massBalance||a.status.massConserved),m=n.diffusivity&&h(e,`${t}-diffusivity`,n.diffusivity,i,!0),g=n.source&&h(e,`${t}-source`,n.source,i,!0),_=m?.band.storage.values,v=g?.band.storage.values,y=u(e,`${t}-settings`,`float32`,7),b=u(e,`${t}-control`,`uint32`,8),x=u(e,`${t}-domain`,`uint32`,c),S=u(e,`${t}-forcing`,`float32`,c),C=u(e,`${t}-faces`,`float32`,4*c),w=D(e,{id:`${t}-evolution-dispatch`,operation:Q,shapes:[[c]]}),T=E(`settings`,y),k=E(`control`,b,`atomic`),A=E(`control`,b),j=E(`domain`,x),M=E(`forcing`,S),N=E(`state`,l),P={WIDTH:o,HEIGHT:s},F=[...m?.nodes??[],...g?.nodes??[],O(e,{id:`${t}-setup`,operation:Q,invocationCount:1,bindings:[E(`parameters`,n.parameters),E(`settings`,y,`read_write`),k],constants:{MAXIMUM_TIME_STEP:Math.fround(n.maximumTimeStep),MAXIMUM_DIFFUSIVITY:Math.fround(n.maximumDiffusivity),MINIMUM_CELL_SIZE:r},...ae(!!_)}),O(e,{id:`${t}-domain`,operation:Q,invocationCount:c,bindings:[N,T,k,E(`domain`,x,`read_write`),E(`forcing`,S,`read_write`),...n.state.validity?[E(`validity`,n.state.validity)]:[],..._?[E(`diffusivity`,_)]:[],...v?[E(`sourceRate`,v)]:[]],constants:n.boundary===`dirichlet`?P:void 0,...oe({hasValidity:!!n.state.validity,hasDiffusivity:!!_,hasSource:!!v,dirichlet:n.boundary===`dirichlet`})}),O(e,{id:`${t}-enable-face-weights`,operation:Q,invocationCount:1,bindings:[A,w.binding],declarations:G,body:`if (control[controlOffset + INVALID_COUNT] == 0u) {
        ${w.armWGSL}
      } else {
        ${w.disarmWGSL}
      }`}),O(e,{id:`${t}-face-weights`,operation:Q,invocationCount:c,bindings:[j,T,k,E(`faces`,C,`read_write`),..._?[E(`diffusivity`,_)]:[]],...se(!!_),constants:{...P,MAXIMUM_WEIGHT:f?te:ee},...w.getGate(0)}),O(e,{id:`${t}-check-face-weights`,operation:Q,invocationCount:1,bindings:[A,w.binding],declarations:G,body:`if (control[controlOffset + INVALID_COUNT] != 0u) {
        ${w.disarmWGSL}
      }`})],I=p&&pe(e,t,{state:l,domain:x,forcing:S,settings:y,control:b,output:a,stepCount:n.stepCount});I&&F.push(I.snapshot);let L=f&&u(e,`${t}-jacobi-trial`,`float32`,c),R=f&&D(e,{id:`${t}-solve-dispatch`,operation:Q,shapes:[[c]]}),z=n.maximumIterations??0;for(let r=0;r<n.stepCount;r++){let n=`${t}-step-${r}`;if(L&&R){F.push(O(e,{id:`${n}-begin-jacobi`,operation:Q,invocationCount:1,bindings:[k,R.binding],declarations:G,body:`
  if (atomicLoad(&control[controlOffset + INVALID_COUNT]) != 0u) {
    ${R.disarmWGSL}
    return;
  }
  atomicStore(&control[controlOffset + LOCAL_ITERATIONS], 0u);
  atomicStore(&control[controlOffset + CHANGED], 0u);
  atomicStore(&control[controlOffset + CANDIDATE_INVALID_COUNT], 0u);
  atomicStore(&control[controlOffset + SOLVING], 1u);
  ${R.armWGSL}`}),O(e,{id:`${n}-initial-guess`,operation:Q,invocationCount:c,bindings:[N,T,j,E(`alternate`,d,`read_write`)],declarations:`${K}\n${W}`,body:`
  alternate[alternateOffset + index] = select(state[stateOffset + index],
    settings[settingsOffset + BOUNDARY_VALUE], domain[domainOffset + index] == PINNED);`,...w.getGate(0)}));for(let t=0;t<=z;t++){let r=t%2==0,i=`${n}-jacobi-${t}`;F.push(O(e,{id:i,operation:Q,invocationCount:c,bindings:[N,E(`estimate`,r?d:L),E(`candidate`,r?L:d,`read_write`),j,M,E(`faces`,C),T,k],constants:P,...J(!0),...R.getGate(0)}),O(e,{id:`${i}-gate`,operation:Q,invocationCount:1,bindings:[k,R.binding],declarations:`${G}\noverride HAS_BUDGET: u32;`,constants:{HAS_BUDGET:Number(t<z)},body:`
  if (atomicLoad(&control[controlOffset + SOLVING]) == 0u) { return; }
  let valid = atomicLoad(&control[controlOffset + INVALID_COUNT]) == 0u;
  let changed = atomicExchange(&control[controlOffset + CHANGED], 0u) != 0u;
  let candidateInvalidCount = atomicExchange(&control[controlOffset + CANDIDATE_INVALID_COUNT], 0u);
  if (valid && changed && HAS_BUDGET != 0u) {
    if (candidateInvalidCount == 0u) {
      atomicAdd(&control[controlOffset + LOCAL_ITERATIONS], 1u);
      return;
    }
    atomicAdd(&control[controlOffset + INVALID_COUNT], candidateInvalidCount);
  } else if (valid && changed) {
    atomicStore(&control[controlOffset + LIMIT_REACHED], 1u);
  }
  atomicStore(&control[controlOffset + SOLVING], 0u);
  ${R.disarmWGSL}`}))}F.push(O(e,{id:`${n}-publish-guess`,operation:Q,invocationCount:c,bindings:[A,E(`alternate`,d),E(`trial`,L),E(`state`,l,`read_write`)],declarations:G,body:`
  if (control[controlOffset + INVALID_COUNT] != 0u) { return; }
  let odd = (control[controlOffset + LOCAL_ITERATIONS] & 1u) != 0u;
  state[stateOffset + index] = select(alternate[alternateOffset + index], trial[trialOffset + index], odd);`,...w.getGate(0)}))}else{let t=r%2==0;F.push(O(e,{id:n,operation:Q,invocationCount:c,bindings:[E(`estimate`,t?l:d),E(`candidate`,t?d:l,`read_write`),j,M,E(`faces`,C),T,k],constants:P,...J(!1),...w.getGate(0)}))}F.push(O(e,{id:`${n}-finish`,operation:Q,invocationCount:1,bindings:[k,w.binding],declarations:G,body:`
  if (atomicLoad(&control[controlOffset + INVALID_COUNT]) != 0u) {
    ${w.disarmWGSL}
    return;
  }
  atomicAdd(&control[controlOffset + COMPLETED_STEPS], 1u);
  atomicAdd(&control[controlOffset + TOTAL_ITERATIONS], ${f?`atomicLoad(&control[controlOffset + LOCAL_ITERATIONS])`:`1u`});`}))}f||F.push(O(e,{id:`${t}-publish-current`,operation:Q,invocationCount:c,bindings:[A,E(`alternate`,d),E(`state`,l,`read_write`)],declarations:G,body:`
  if ((control[controlOffset + COMPLETED_STEPS] & 1u) != 0u) {
    state[stateOffset + index] = alternate[alternateOffset + index];
  }`}));let B=a.status,V=Object.entries({converged:`u32(completeResult)`,complete:`u32(completeResult)`,iterationCount:`control[controlOffset + TOTAL_ITERATIONS]`,iterationLimitReached:`limitReached`,approximation:`limitReached`,invalidCount:`rejectedCount`}).flatMap(([e,t])=>{let n=B[e];return n?[{name:e,value:t,view:n}]:[]});return F.push(O(e,{id:`${t}-status`,operation:Q,invocationCount:1,bindings:[A,...V.map(({name:e,view:t})=>E(e,t,`read_write`))],declarations:G,body:`
  let rejectedCount = control[controlOffset + INVALID_COUNT];
  let limitReached = control[controlOffset + LIMIT_REACHED];
  let completeResult = rejectedCount == 0u && limitReached == 0u;
  ${V.map(({name:e,value:t})=>`${e}[${e}Offset] = ${t};`).join(`
  `)}`})),I&&F.push(...I.massNodes),F}var $=[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`,`complete`,`approximation`,`massConserved`],he=8,ge=7,_e=8,ve=5,ye=class{id;estimatedCommandNodeCount;props;minimumCellSize;constructor(t){let c=d(t,[`id`,`grid`,`cellSizeMode`,`state`,`diffusivity`,`source`,`maximumTimeStep`,`maximumDiffusivity`,`parameters`,`method`,`boundary`,`stepCount`,`maximumIterations`,`output`]),l=c.id??`raster-diffusion`;this.id=l;let u=c.method??`explicit`,f=c.boundary??`neumann`,m=c.maximumIterations??(u===`explicit`?0:64);e(l,c.grid!=null,`grid must supply raster metadata`);let h=d(c.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(l,Array.isArray(h.affine),`grid.affine must be six finite values`);let _=y(h),b=v(l,_);a(l,`grid cell count`,b,1,B),e(l,(c.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be 'uniform' (planar ground distances)`);let x=H(l,_.affine);e(l,u===`explicit`||u===`implicit-jacobi`,`method must be 'explicit' or 'implicit-jacobi'`),e(l,f===`neumann`||f===`dirichlet`,`boundary must be 'neumann' or 'dirichlet'`),a(l,`stepCount`,c.stepCount,1,z),a(l,`maximumIterations`,m,0,u===`explicit`?0:512),this.minimumCellSize=re(l,c.maximumTimeStep,c.maximumDiffusivity,x,u),e(l,c.state!=null,`state must supply a float32 buffer band`);let S=d(c.state,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(l,S.storage?.kind===`buffer`,`state.storage must use float32 buffer storage`);let C=p(S);e(l,C.format===`float32`,`state must use float32 buffer storage`);let w=C.storage;e(l,w.kind===`buffer`,`state must use float32 buffer storage`);let T={...C,storage:w};e(l,w.values!=null,`state.storage.values must supply a packed float32 view`),e(l,(T.scale??1)===1&&(T.offset??0)===0&&(T.noDataValue===void 0||Number.isNaN(T.noDataValue)),`state must use identity calibration and NaN for no-data`);let E=be(l,`diffusivity`,c.diffusivity),D=be(l,`source`,c.source);e(l,c.output!=null,`output must supply alternate and status`);let O=d(c.output,[`alternate`,`massBalance`,`status`]);e(l,O.status!=null,`output.status must supply converged`);let k=O.status;r(l,k,$,()=>`output.status accepts only ${$.join(`, `)}`);let A={...O,status:d(k,$)},{parameters:j}=c;o(j,[`float32`],`${l} parameters`,l),i(l,`parameters`,j,6);for(let[e,t]of[[`state`,T],[`diffusivity`,E],[`source`,D]])t&&xe(l,e,t,_,b);e(l,!T.storage.values.buffer.transient,`state.storage.values must use an imported nontransient buffer for replay`),o(A.alternate,[`float32`],`${l} output.alternate`,l),i(l,`output.alternate`,A.alternate,b),e(l,A.status.converged!=null,`output.status.converged must supply one packed uint32 row`);for(let e of $){let t=A.status[e];t&&(o(t,[`uint32`],`${l} output.status.${e}`,l),i(l,`output.status.${e}`,t,1))}let M=!!(A.massBalance||A.status.massConserved);e(l,!M||f===`neumann`,`output.massBalance and output.status.massConserved require boundary 'neumann'`),A.massBalance&&(o(A.massBalance,[`float32`],`${l} output.massBalance`,l),i(l,`output.massBalance`,A.massBalance,4));let N=new Map,P=[j,T.validity,...E?g(E):[],...D?g(D):[]];for(let e of P)e&&N.set(n(e),`an input`);let F={"state.storage.values":T.storage.values,"output.alternate":A.alternate,"output.massBalance":A.massBalance,...Object.fromEntries($.map(e=>[`output.status.${e}`,A.status[e]]))};for(let[t,r]of Object.entries(F)){if(!r)continue;let i=n(r),a=N.get(i);e(l,!a,`${t} must use a distinct buffer from ${a}`),N.set(i,t)}this.estimatedCommandNodeCount=7+Number(!!E)+Number(!!D)+c.stepCount*(u===`explicit`?2:4+2*(m+1))+(M?6:0),s(l,this.estimatedCommandNodeCount),this.props={...c,grid:_,state:T,diffusivity:E,source:D,method:u,boundary:f,maximumIterations:m,output:A}}getCommandNodes(n){let{id:r,props:i}=this,{grid:a,state:o,diffusivity:s,source:c,output:l}=i,u=[...g(o),...s?g(s):[],...c?g(c):[],i.parameters,l.alternate,l.massBalance,...Object.values(l.status)];t(r,n,u),s&&m(r,n,s,[]),c&&m(r,n,c,[]);let d=i.method===`implicit-jacobi`?_e:ge,f=ve+Number(!!o.validity)+Number(!!s)+Number(!!c),p=Math.max(d,f),h=n.device.limits.maxStorageBuffersPerShaderStage;if(e(r,p<=h,`method '${i.method}' requires ${p} storage bindings per shader stage (device limit ${h})`),b(n,r,u,{"four packed face weights per cell":a.width*a.height*16}),s||c){let{limits:t}=n.device,i=he,o=i*t.maxComputeWorkgroupsPerDimension;e(r,Math.max(a.width,a.height)<=o,`optional band conversion grid width and height must each be <= ${o} for the device dispatch limit`),e(r,t.maxComputeWorkgroupSizeX>=i&&t.maxComputeWorkgroupSizeY>=i&&t.maxComputeInvocationsPerWorkgroup>=64,`optional band conversion requires device workgroups of at least ${i} by ${i} and 64 invocations`)}return me(n,r,i,this.minimumCellSize)}};function be(t,n,r){if(r!==void 0)return e(t,typeof r==`object`&&!!r,`${n} must supply a raster band`),p(new Proxy(r,{get(r,i){let a=Reflect.get(r,i);return i===`storage`&&e(t,typeof a==`object`&&!!a,`${n}.storage must be a buffer or texture`),a}}))}function xe(t,n,r,a,s){let u=`${t} ${n}`,{storage:d}=r;if(e(t,d.kind===`buffer`||d.kind===`texture`,`${n}.storage must be a buffer or texture`),d.kind===`buffer`)o(d.values,[r.format],`${u}.storage.values`,t);else{let{view:r}=d;e(t,typeof r==`object`&&!!r&&typeof r.width==`number`&&typeof r.height==`number`&&typeof r.format==`string`&&typeof r.dimension==`string`&&typeof r.aspect==`string`&&typeof r.baseMipLevel==`number`&&typeof r.mipLevelCount==`number`&&typeof r.baseArrayLayer==`number`&&typeof r.arrayLayerCount==`number`&&r.texture!=null&&typeof r.texture==`object`&&typeof r.texture.id==`string`&&typeof r.texture.usage==`number`&&r.texture.graph!=null&&typeof r.texture.graph==`object`,`${n}.storage.view must be a graph texture view`)}_(r,a,u),r.scale!==void 0&&c(t,`${n}.scale`,r.scale),r.offset!==void 0&&c(t,`${n}.offset`,r.offset),r.validity&&(o(r.validity,[`uint32`],`${u}.validity`,t),i(t,`${n}.validity`,r.validity,s)),r.storage.kind===`buffer`?(i(t,`${n}.storage.values`,r.storage.values,s),new l({id:u,metadata:a,bands:[r]})):f(u,r,a)}var Se=F({parameters:L,caption:`A Gaussian pulse spreads over 20 time steps with zero-flux edges.`,createInputs({aspect:e}){let t=Math.max(17,Math.min(97,Math.round(49/e)));return{columns:49,rows:t,initial:Float32Array.from({length:49*t},(e,n)=>{let r=n%49-24,i=Math.floor(n/49)-(t-1)/2;return Math.exp(-(r**2+i**2)/18)})}},build(e,{columns:t,rows:n,initial:r}){let i=P({width:t,height:n,cellSize:1}),a=e.upload(`initial`,`float32`,r),o=e.upload(`state`,`float32`,r),s=e.allocate(`parameters`,`float32`,6);return e.graph.add(new ye({grid:i,state:N(o.view,i),parameters:s.view,maximumTimeStep:.25,maximumDiffusivity:1,stepCount:20,output:{alternate:e.allocate(`alternate`,`float32`,r.length).view,status:{converged:e.allocate(`converged`,`uint32`,1).view}}})),{outputs:{initialField:a,state:o},update:({timeStep:e,uniformDiffusivity:t})=>{o.write(r),s.write(ne({timeStep:e,uniformDiffusivity:t,grid:i}))}}},interaction:I(L,{kind:`pad`,hint:`adjust diffusion`,x:`timeStep`,y:`uniformDiffusivity`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({inputs:e,outputs:t})=>[R(e,t.initialField,{context:!0,range:[0,1],smoothing:!0}),R(e,t.state,{range:[0,1],smoothing:!0})]});export{Se as default};