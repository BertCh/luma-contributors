import{a as e,c as t,i as n,l as r,n as i,o as a,r as o,s,t as c}from"./terrain-noise-parameters-CJSgKByC.js";import{b as l,f as u}from"./spatial-context-DmS4L1rK.js";import{D as d,M as f,N as p,_ as m,h,j as g,v as _,x as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as y}from"./analysis-validation-error-CvcPbFHS.js";import{t as b}from"./gpu-raster-DyQ7IG51.js";import{d as x,n as S}from"./construction-snapshot-DoJVhTks.js";import{b as C,c as w,d as T,i as E,r as D,u as O}from"./raster-band-utils-CSuUYOxG.js";import{t as k}from"./raster-view-validation-CV1Y_wvR.js";import{r as A}from"./terrain-binding-preflight-BtK0W7sy.js";import{s as j}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as M}from"./gpu-reduction-3lRYdrui.js";import{t as N}from"./gpu-segmented-reduction-CKOHljCl.js";import{p as P,r as F}from"./wgsl-common-BKrfDSni.js";import{n as I,t as L}from"./terrain-sight-line-mofQf3AZ.js";import{t as R}from"./raster-band-CkYV6eRc.js";import{t as z}from"./gpu-raster-grid-Czdi1kaA.js";import{n as B}from"./define-run-CmSjKmXo.js";import{B as V,V as H}from"./pointer-overlay-BrluZLp7.js";import{A as U}from"./entry-preview-BpX85BBF.js";var W=`GPUTerrainNoisePropagation`,ee=i.length,te=20,ne=340,re=2**116,ie=2**-126,G=`const DECIBELS_PER_LOG2: f32 = ${10*Math.log10(2)};`,K=`
const UNRESOLVED: u32 = 0u;
const SILENCE: u32 = 1u;
fn encodeLevel(level: f32) -> u32 {
  let bits = bitcast<u32>(level);
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn decodeLevel(code: u32) -> f32 {
  return bitcast<f32>(select(~code, code ^ 0x80000000u, (code & 0x80000000u) != 0u));
}
`;function q(e){let t=e?`vec4<f32>`:`vec3<f32>`;return`
fn getElevation(cell: vec2<u32>) -> f32 {
  return elevationValues[elevationValuesOffset + cell.y * WIDTH + cell.x];
}
fn isValidElevation(cell: vec2<u32>) -> bool {
  return elevationValidity[elevationValidityOffset + cell.y * WIDTH + cell.x] != 0u;
}
// Return relative ground height, its weighted absolute magnitude, and validity.
${e?`// The fourth component is the barrier height.`:``}
fn sampleRelativeElevation(position: vec2<f32>, datum: f32${e?`, includeBarrier: bool`:``}) -> ${t} {
  let maximum = vec2<u32>(WIDTH - 1u, HEIGHT - 1u);
  let clamped = clamp(position, vec2<f32>(0.0), vec2<f32>(maximum));
  let base = vec2<u32>(floor(clamped));
  let next = min(base + vec2<u32>(1u), maximum);
  let fraction = clamped - vec2<f32>(base);
  let inverse = vec2<f32>(1.0) - fraction;
  let weights = vec4<f32>(inverse.x * inverse.y, fraction.x * inverse.y,
    inverse.x * fraction.y, fraction.x * fraction.y);
  var corners = array<vec2<u32>, 4>(base, vec2<u32>(next.x, base.y),
    vec2<u32>(base.x, next.y), next);
  var height = 0.0;
  var magnitude = 0.0;
  ${e?`var barrierHeight = 0.0;`:``}
  for (var corner = 0u; corner < 4u; corner++) {
    let weight = weights[corner];
    if (weight > 0.0) {
      let cell = corners[corner];
      let relative = getElevation(cell) - datum;
      if (!isValidElevation(cell) || !isFiniteValue(relative)) { return ${t}(0.0); }
      let weighted = weight * relative;
      height += weighted;
      magnitude += abs(weighted);
      ${e?`if (includeBarrier) {
        let heightAboveGround = profileRaster[profileRasterOffset + cell.y * WIDTH + cell.x];
        if (heightAboveGround < 0.0) { return vec4<f32>(0.0); }
        barrierHeight += weight * heightAboveGround;
      }`:``}
    }
  }
  return ${t}(height, magnitude, 1.0${e?`, barrierHeight`:``});
}
`}var J=`
// Scaling before the norm preserves small positive distances when squaring them
// directly would underflow, and large finite distances when squaring would overflow.
fn acousticDistance(offset: vec2<f32>) -> f32 {
  let scale = max(abs(offset.x), abs(offset.y));
  if (scale == 0.0 || !isFiniteValue(scale)) { return scale; }
  return scale * length(offset / scale);
}

// ISO 9613-2:1996, 7.3.1 Table 3, with one effective G across the three ground regions.
fn endpointGroundCoefficient(band: u32, height: f32, distance: f32) -> f32 {
  let heightSquared = height * height;
  let distanceFactor = 1.0 - exp(-distance / 50.0);
  switch band {
    case 0u: { return 0.0; }
    case 1u: {
      let heightOffset = height - 5.0;
      return 1.5 + 3.0 * exp(-0.12 * heightOffset * heightOffset) * distanceFactor +
        5.7 * exp(-0.09 * heightSquared) * (1.0 - exp(-2.8e-6 * distance * distance));
    }
    case 2u: { return 1.5 + 8.6 * exp(-0.09 * heightSquared) * distanceFactor; }
    case 3u: { return 1.5 + 14.0 * exp(-0.46 * heightSquared) * distanceFactor; }
    case 4u: { return 1.5 + 5.0 * exp(-0.9 * heightSquared) * distanceFactor; }
    default: { return 1.5; }
  }
}
fn groundAttenuation(band: u32, factor: f32, sourceHeight: f32, receiverHeight: f32, distance: f32) -> f32 {
  var middleWeight = 0.0;
  if (distance > 30.0 * (sourceHeight + receiverHeight)) {
    middleWeight = 1.0 - (30.0 * (sourceHeight + receiverHeight)) / distance;
  }
  let middleFactor = select(1.0 - factor, 1.0, band == 0u);
  return -3.0 + factor * (
    endpointGroundCoefficient(band, sourceHeight, distance) +
    endpointGroundCoefficient(band, receiverHeight, distance)
  ) - 3.0 * middleWeight * middleFactor;
}

// In coordinates along/perpendicular to the direct line, each leg contributes
// hypot(projection, normal) - projection. Rationalize the first difference to keep
// shallow diffraction from losing precision when the direct distance is large.
fn legExcess(projection: f32, normal: f32) -> f32 {
  let magnitude = abs(projection);
  let denominator = acousticDistance(vec2<f32>(magnitude, normal)) + magnitude;
  if (denominator == 0.0) { return 0.0; }
  return normal * (normal / denominator) + 2.0 * max(-projection, 0.0);
}
fn diffractedPathExcess(
  legs: vec2<f32>, clearance: f32, horizontal: f32, vertical: f32, direct: f32
) -> f32 {
  let projectionShift = clearance * (vertical / direct);
  let normal = clearance * (horizontal / direct);
  return legExcess(legs.x * direct + projectionShift, normal) +
    legExcess(legs.y * direct - projectionShift, normal);
}
`;function ae(e){return`
// Ground cover is approximately piecewise constant; use the nearest cell for each sample.
fn sampleGroundFactor(position: vec2<f32>) -> f32 {
  let base = floor(position);
  let upper = position - base >= vec2<f32>(0.5);
  let nearest = vec2<u32>(base) + select(vec2<u32>(0u), vec2<u32>(1u), upper);
  let cell = min(nearest, vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  let pixel = cell.y * WIDTH + cell.x;
  ${e?`let factor = profileRaster[profileRasterOffset + WIDTH * HEIGHT + pixel];
  if (factor < 0.0) {`:`let factor = groundValues[groundValuesOffset + pixel];
  if (groundValidity[groundValidityOffset + pixel] == 0u ||
      !isFiniteValue(factor) || factor < 0.0 || factor > 1.0) {`}
    return getNaN();
  }
  return factor;
}
`}function oe(t,r,s){let{grid:c,output:l}=s,{width:u,height:d}=c,f=u*d,p=s.sourcePositions.length,m=f*p,{outOfRange:h}=l,{unresolvedCount:g}=l.status,{sourceAreaWeights:_}=s,{cellSizeMode:v,maximumProfileSamples:y}=s,b=E(t,r,s.elevation,c,!0),S=s.groundFactor?E(t,`${r}-ground`,s.groundFactor,c,!0):void 0,C=s.barrierHeight?E(t,`${r}-barrier`,s.barrierHeight,c,!0):void 0,w=C?x(t,`${r}-profile-raster`,`float32`,(S?2:1)*f):void 0,T=x(t,`${r}-offsets`,`uint32`,f+1),D=x(t,`${r}-pair-levels`,`uint32`,h?2*m:m),O=h?t.createDataView(D.buffer,{format:`uint32`,length:m}):D,k=_?x(t,`${r}-internal-unresolved-paths`,`uint32`,m):void 0,A=x(t,`${r}-peak-levels`,`uint32`,f),R=x(t,`${r}-pair-energies`,`float32`,m),z=x(t,`${r}-total-energies`,`float32`,f),B=[{name:`elevationValues`,view:b.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:b.band.validity,type:`u32`,access:`read`},{name:`positions`,view:s.sourcePositions,type:`f32`,access:`read`},{name:`spectra`,view:s.sourceSoundPowerLevels,type:`f32`,access:`read`},{name:`settings`,view:s.parameters,type:`f32`,access:`read`},{name:`pairLevels`,view:D,type:`u32`,access:`read_write`}];return w?B.push({name:`profileRaster`,view:w,type:`f32`,access:`read`}):S&&B.push({name:`groundValues`,view:S.band.storage.values,type:`f32`,access:`read`},{name:`groundValidity`,view:S.band.validity,type:`u32`,access:`read`}),[...b.nodes,...S?.nodes??[],...C?.nodes??[],...w&&C?[j(t,{id:`${r}-pack-profile-raster`,operation:W,variant:S?`pack-barrier-and-ground`:`pack-barrier`,bindings:[{name:`barrierValues`,view:C.band.storage.values,type:`f32`,access:`read`},{name:`barrierValidity`,view:C.band.validity,type:`u32`,access:`read`},...S?[{name:`groundValues`,view:S.band.storage.values,type:`f32`,access:`read`},{name:`groundValidity`,view:S.band.validity,type:`u32`,access:`read`}]:[],{name:`profileRaster`,view:w,type:`f32`,access:`read_write`}],invocationCount:f,declarations:P,body:`
  let heightAboveGround = barrierValues[barrierValuesOffset + index];
  profileRaster[profileRasterOffset + index] = select(-1.0, heightAboveGround,
    barrierValidity[barrierValidityOffset + index] != 0u && isFiniteValue(heightAboveGround) &&
    heightAboveGround >= 0.0 && heightAboveGround <= ${re});
  ${S?`let factor = groundValues[groundValuesOffset + index];
  profileRaster[profileRasterOffset + ${f}u + index] = select(-1.0, factor,
    groundValidity[groundValidityOffset + index] != 0u && isFiniteValue(factor) &&
    factor >= 0.0 && factor <= 1.0);`:``}`})]:[],j(t,{id:`${r}-segments`,operation:W,variant:`receiver-segments`,bindings:[{name:`segmentOffsets`,view:T,type:`u32`,access:`read_write`}],invocationCount:f+1,body:`segmentOffsets[segmentOffsetsOffset + index] = index * ${p}u;`}),j(t,{id:`${r}-profiles`,operation:W,variant:`profile-${v}-${S?`ground-raster`:`scalar-ground`}${C?`-barrier`:``}`,bindings:B,invocationCount:m,declarations:`
const WIDTH: u32 = ${u}u;
const HEIGHT: u32 = ${d}u;
const SOURCE_COUNT: u32 = ${p}u;
const MAXIMUM_PROFILE_SAMPLES: u32 = ${y}u;
const BAND_COUNT: u32 = ${ee}u;
const OCTAVE_FREQUENCIES = array<f32, BAND_COUNT>(${i.map(e=>`${e}.0`).join(`, `)});
const A_WEIGHTING = array<f32, BAND_COUNT>(${n.map(e=>Number.isInteger(e)?`${e}.0`:e).join(`, `)});
${G}
${K}
${P}
${q(!!C)}
${L}
${J}
${v===`uniform`?``:I(v)}
${S?F+ae(!!C):``}
`,body:`
  let pairOutput = pairLevelsOffset + index;
  pairLevels[pairOutput] = UNRESOLVED;
  ${h?`pairLevels[pairOutput + ${m}u] = 0u;`:``}
  if (settings[settingsOffset + ${o-1}u] != ${e[v]}.0) { return; }
  let receiver = index / SOURCE_COUNT;
  let receiverColumn = receiver % WIDTH;
  let receiverRow = receiver / WIDTH;
  let receiverPixel = vec2<f32>(f32(receiverColumn), f32(receiverRow));
  let source = index % SOURCE_COUNT;
  let sourceOffset = positionsOffset + 3u * source;
  let sourcePixel = vec2<f32>(positions[sourceOffset], positions[sourceOffset + 1u]);
  let sourceHeight = positions[sourceOffset + 2u];
  let receiverHeight = settings[settingsOffset];
  if (!isFiniteValue(sourcePixel.x) || !isFiniteValue(sourcePixel.y) ||
      any(sourcePixel < vec2<f32>(0.0)) || any(sourcePixel > vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u))) ||
      !isFiniteValue(sourceHeight) || sourceHeight < 0.0 ||
      !isFiniteValue(receiverHeight) || receiverHeight < 0.0 ||
      !isValidElevation(vec2<u32>(receiverColumn, receiverRow))) { return; }

  // March in raster order even when source and receiver exchange roles. Bilinear
  // samples and clearance comparisons then use the same floating-point evaluation.
  let sourceFirst = sourcePixel.y < receiverPixel.y ||
    (sourcePixel.y == receiverPixel.y && sourcePixel.x <= receiverPixel.x);
  let startPixel = select(receiverPixel, sourcePixel, sourceFirst);
  let endPixel = select(sourcePixel, receiverPixel, sourceFirst);
  // Remove the same datum from every participating corner before interpolation.
  let datum = getElevation(vec2<u32>(floor(startPixel)));
  if (!isFiniteValue(datum)) { return; }
  let sourceSample = sampleRelativeElevation(sourcePixel, datum${C?`, false`:``});
  let receiverGround = getElevation(vec2<u32>(receiverColumn, receiverRow)) - datum;
  if (sourceSample.z == 0.0 || !isFiniteValue(receiverGround)) { return; }
  let sourceGround = sourceSample.x;
  let startGround = select(receiverGround, sourceGround, sourceFirst);
  let endGround = select(sourceGround, receiverGround, sourceFirst);
  let startMagnitude = select(abs(receiverGround), sourceSample.y, sourceFirst);
  let endMagnitude = select(sourceSample.y, abs(receiverGround), sourceFirst);
  let startHeight = select(receiverHeight, sourceHeight, sourceFirst);
  let endHeight = select(sourceHeight, receiverHeight, sourceFirst);
  let vertical = (endGround - startGround) + (endHeight - startHeight);
  let delta = endPixel - startPixel;
  let packedCellSize = vec2<f32>(settings[settingsOffset + 2u], settings[settingsOffset + 3u]);
  if (!isFiniteValue(packedCellSize.x) || !isFiniteValue(packedCellSize.y) ||
      any(packedCellSize <= vec2<f32>(0.0))) { return; }
  ${v===`uniform`?`let cellSize = packedCellSize;`:`
  let northEdge = settings[settingsOffset + 4u];
  let southEdge = settings[settingsOffset + 5u];
  if (!isFiniteValue(northEdge) || !isFiniteValue(southEdge)${v===`geographic`?` || abs(northEdge) > 90.0 || abs(southEdge) > 90.0`:``}) { return; }
  let cellSize = getRayGroundCell(packedCellSize, northEdge, southEdge, 0.5 * (sourcePixel.y + receiverPixel.y) + 0.5);`}
  if (!isFiniteValue(cellSize.x) || !isFiniteValue(cellSize.y) || any(cellSize <= vec2<f32>(0.0))) { return; }
  let horizontalOffset = delta * cellSize;
  if (!isFiniteValue(horizontalOffset.x) || !isFiniteValue(horizontalOffset.y) || !isFiniteValue(vertical)) { return; }
  let horizontal = acousticDistance(horizontalOffset);
  let direct = acousticDistance(vec2<f32>(horizontal, vertical));
  if (!isFiniteValue(direct)) { return; }

  // Near rays use the existing one-pixel convention. Long rays distribute the same fixed
  // budget across the entire segment, excluding the endpoints from the screening test.
  let intervals = max(1u, min(MAXIMUM_PROFILE_SAMPLES + 1u, u32(ceil(max(abs(delta.x), abs(delta.y))))));
  ${S?`
  let sourceFactor = sampleGroundFactor(sourcePixel);
  let receiverFactor = sampleGroundFactor(receiverPixel);
  if (!isFiniteValue(sourceFactor) || !isFiniteValue(receiverFactor)) { return; }
  var groundSum = 0.5 * (sourceFactor + receiverFactor);`:`
  let groundFactor = settings[settingsOffset + 1u];
  if (!isFiniteValue(groundFactor) || groundFactor < 0.0 || groundFactor > 1.0) { return; }`}
  var highestClearanceScaled = 0.0;
  var highestError = 0.0;
  var pathExcess = 0.0;
  ${C?`// Find the maximum first. Compare every candidate with that final maximum so
  // a chain of adjacent near-ties cannot carry a lower edge into the result.
  for (var selectionPass = 0u; selectionPass < 2u; selectionPass++) {
    if (selectionPass == 1u && highestClearanceScaled == 0.0) { break; }`:``}
  for (var profileIndex = 1u; profileIndex <= MAXIMUM_PROFILE_SAMPLES; profileIndex++) {
    if (profileIndex >= intervals) { break; }
    let position = rayPosition(startPixel, delta, profileIndex, intervals);
    let groundSample = sampleRelativeElevation(position, datum${C?`, true`:``});
    if (groundSample.z == 0.0) { return; }
    let remaining = f32(intervals - profileIndex);
    let traveled = f32(profileIndex);
    let riseFromStart = groundSample.x - startGround;
    let riseFromEnd = groundSample.x - endGround;
    ${C?`// Add relative barrier height after subtracting the ground datum and endpoint heights.`:``}
    let clearanceScaled = remaining * (riseFromStart - startHeight) +
      traveled * (riseFromEnd - endHeight)${C?` + f32(intervals) * groundSample.w`:``};
    // Scale by the magnitudes entering interpolation and subtraction, including corner
    // terms that cancel. The datum keeps this error independent of absolute elevation.
    let clearanceError = 9.5367431640625e-7 * (
      remaining * (groundSample.y + startMagnitude + startHeight) +
      traveled * (groundSample.y + endMagnitude + endHeight)${C?` + f32(intervals) * groundSample.w`:``}
    );
    if (!isFiniteValue(clearanceScaled) || !isFiniteValue(clearanceError)) { return; }
    ${C?`if (direct > 0.0 && clearanceScaled > clearanceError) {
      if (selectionPass == 0u) {
        if (clearanceScaled > highestClearanceScaled) {
          highestClearanceScaled = clearanceScaled;
          highestError = clearanceError;
        } else if (clearanceScaled == highestClearanceScaled) {
          highestError = max(highestError, clearanceError);
        }
      } else if (clearanceScaled >= highestClearanceScaled - (clearanceError + highestError)) {
        let legs = vec2<f32>(traveled, remaining) / f32(intervals);
        let candidateExcess = diffractedPathExcess(legs, clearanceScaled / f32(intervals), horizontal, vertical, direct);
        if (!isFiniteValue(candidateExcess)) { return; }
        pathExcess = max(pathExcess, candidateExcess);
      }
    }`:`let tieError = clearanceError + highestError;
    if (direct > 0.0 && clearanceScaled > clearanceError &&
        clearanceScaled >= highestClearanceScaled - tieError) {
      let legs = vec2<f32>(traveled, remaining) / f32(intervals);
      let candidateExcess = diffractedPathExcess(legs, clearanceScaled / f32(intervals), horizontal, vertical, direct);
      if (!isFiniteValue(candidateExcess)) { return; }
      if (clearanceScaled > highestClearanceScaled + tieError) {
        pathExcess = candidateExcess;
      } else {
        pathExcess = max(pathExcess, candidateExcess);
      }
      if (clearanceScaled > highestClearanceScaled) {
        highestClearanceScaled = clearanceScaled;
        highestError = clearanceError;
      }
    }`}
    ${S?`${C?`if (selectionPass == 0u) {`:``}
    let factor = sampleGroundFactor(position);
    if (!isFiniteValue(factor)) { return; }
    groundSum += factor;
    ${C?`}`:``}`:``}
  }
  ${C?`}`:``}
  ${S?`let groundFactor = groundSum / f32(intervals);`:``}
  let screened = highestClearanceScaled > 0.0;
  // A coincident source and receiver use the 1 m reference divergence. Every
  // positive distance uses its own logarithm, even within one metre.
  var divergence = 11.0;
  if (direct > 0.0) {
    divergence += 2.0 * DECIBELS_PER_LOG2 * log2(direct);
  }
  var peak = 0.0;
  var normalizedSum = 0.0;
  for (var band = 0u; band < BAND_COUNT; band++) {
    let coefficient = settings[settingsOffset + 6u + band];
    if (!isFiniteValue(coefficient) || coefficient < 0.0) { return; }
    let power = spectra[spectraOffset + source * BAND_COUNT + band];
    if (bitcast<u32>(power) == 0xff800000u) { continue; }
    if (!isFiniteValue(power)) { return; }
    var attenuation = groundAttenuation(band, groundFactor, sourceHeight, receiverHeight, horizontal);
    if (screened) {
      // Abar = max(0, Dz - Agr), so the two terms together are max(Agr, Dz).
      let inverseWavelength = OCTAVE_FREQUENCIES[band] / ${ne}.0;
      let diffraction = min(${te}.0,
        DECIBELS_PER_LOG2 * log2(3.0 + 20.0 * inverseWavelength * pathExcess));
      attenuation = max(attenuation, diffraction);
    }
    let level = power + A_WEIGHTING[band] - divergence - coefficient * (direct / 1000.0) - attenuation;
    if (!isFiniteValue(level)) { return; }
    if (normalizedSum == 0.0) {
      peak = level;
      normalizedSum = 1.0;
    } else if (level > peak) {
      normalizedSum = 1.0 + normalizedSum * exp2((peak - level) / DECIBELS_PER_LOG2);
      peak = level;
    } else {
      normalizedSum += exp2((level - peak) / DECIBELS_PER_LOG2);
    }
  }
  if (normalizedSum == 0.0) {
    pairLevels[pairOutput] = SILENCE;
  } else {
    let pairLevel = peak + DECIBELS_PER_LOG2 * log2(normalizedSum);
    if (isFiniteValue(pairLevel)) {
      pairLevels[pairOutput] = encodeLevel(pairLevel);
      ${h?`pairLevels[pairOutput + ${m}u] = select(0u, 1u, direct > ${a}.0);`:``}
    }
  }`}),..._&&k&&g?[j(t,{id:`${r}-weight-area-paths`,operation:W,variant:`weight-area-paths`,bindings:[{name:`areaWeights`,view:_,type:`f32`,access:`read`},{name:`pairLevels`,view:O,type:`u32`,access:`read_write`},{name:`unresolvedPaths`,view:k,type:`u32`,access:`read_write`}],invocationCount:m,declarations:G+K+P,body:`
  let weight = areaWeights[areaWeightsOffset + index % ${p}u];
  let pairOutput = pairLevelsOffset + index;
  var code = pairLevels[pairOutput];
  if (!isFiniteValue(weight) || weight < ${ie}) {
    code = UNRESOLVED;
  } else if (code > SILENCE && weight != 1.0) {
    // Multiply received energy by area by shifting the level before the peak and sum passes.
    let level = decodeLevel(code) + DECIBELS_PER_LOG2 * log2(weight);
    code = UNRESOLVED;
    if (isFiniteValue(level)) { code = encodeLevel(level); }
  }
  pairLevels[pairOutput] = code;
  unresolvedPaths[unresolvedPathsOffset + index] = select(0u, 1u, code == UNRESOLVED);`}),...new M({id:`${r}-internal-unresolved-count`,input:k,output:g,operation:`sum`}).getCommandNodes(t)]:[],...new N({id:`${r}-receiver-peaks`,segmentOffsets:T,input:O,output:A,operation:`max`}).getCommandNodes(t),j(t,{id:`${r}-relative-energies`,operation:W,variant:`relative-energy`,bindings:[{name:`pairLevels`,view:O,type:`u32`,access:`read`},{name:`peakLevels`,view:A,type:`u32`,access:`read`},{name:`pairEnergies`,view:R,type:`f32`,access:`read_write`}],invocationCount:m,declarations:G+K,body:`
  let code = pairLevels[pairLevelsOffset + index];
  var energy = 0.0;
  if (code == UNRESOLVED) {
    // Each valid pair contributes at most one. Any unresolved pair forces a negative sum.
    energy = -${p+1}.0;
  } else if (code != SILENCE) {
    let peak = peakLevels[peakLevelsOffset + index / ${p}u];
    energy = exp2((decodeLevel(code) - decodeLevel(peak)) / DECIBELS_PER_LOG2);
  }
  pairEnergies[pairEnergiesOffset + index] = energy;`}),...new N({id:`${r}-receiver-energies`,segmentOffsets:T,input:R,output:z,operation:`sum`}).getCommandNodes(t),j(t,{id:`${r}-receivers`,operation:W,variant:`receiver-output`,bindings:[{name:`peakLevels`,view:A,type:`u32`,access:`read`},{name:`totalEnergies`,view:z,type:`f32`,access:`read`},{name:`levels`,view:l.soundPressureLevel,type:`f32`,access:`read_write`},{name:`validity`,view:l.validity,type:`u32`,access:`read_write`},{name:`approximation`,view:l.status.approximation,type:`u32`,access:`read_write`},...h?[{name:`pairLevels`,view:D,type:`u32`,access:`read`},{name:`outOfRange`,view:h,type:`u32`,access:`read_write`}]:[]],invocationCount:f,declarations:G+K+F+P,body:`
  let sum = totalEnergies[totalEnergiesOffset + index];
  var valid = 0u;
  var level = getNaN();
  if (sum > 0.0) {
    let peak = peakLevels[peakLevelsOffset + index];
    let result = decodeLevel(peak) + DECIBELS_PER_LOG2 * log2(sum);
    if (isFiniteValue(result)) {
      level = result;
      valid = 1u;
    }
  } else if (sum == 0.0) {
    var silenceBits = 0xff800000u;
    level = bitcast<f32>(silenceBits);
    valid = 1u;
  }
  levels[levelsOffset + index] = level;
  validity[validityOffset + index] = valid;
  ${h?`var extrapolated = 0u;
  if (valid != 0u && sum > 0.0) {
    let start = pairLevelsOffset + ${m}u + index * ${p}u;
    for (var source = 0u; source < ${p}u; source++) {
      extrapolated = pairLevels[start + source];
      if (extrapolated != 0u) { break; }
    }
  }
  outOfRange[outOfRangeOffset + index] = extrapolated;`:``}
  if (index == 0u) { approximation[approximationOffset] = 1u; }`}),...new M({id:`${r}-complete`,input:l.validity,output:l.status.complete,operation:`min`}).getCommandNodes(t)]}var Y=[`complete`,`approximation`],se=[...Y,`unresolvedCount`],ce=16,le=2,ue=5,X=7,de=8;function Z(e,t,n){return y(e,typeof n==`object`&&!!n,`${t} must supply a raster band`),Object.freeze(w(new Proxy(n,{get(n,r){let i=Reflect.get(n,r);return r===`storage`&&y(e,typeof i==`object`&&!!i,`${t}.storage must supply buffer or texture storage`),i}})))}var Q=class{id;estimatedCommandNodeCount;props;constructor(e){let n=S(e,[`id`,`grid`,`cellSizeMode`,`spatialContext`,`elevation`,`barrierHeight`,`groundFactor`,`sourcePositions`,`sourceSoundPowerLevels`,`sourceAreaWeights`,`parameters`,`maximumProfileSamples`,`output`]),a=n.id??`terrain-noise-propagation`;this.id=a,y(a,n.output!=null,`output must supply soundPressureLevel, validity and status`);let{grid:s,cellCount:d,cellSizeMode:x}=t(a,n.grid,n.cellSizeMode),w=Z(a,`elevation`,n.elevation),T=n.barrierHeight===void 0?void 0:Z(a,`barrierHeight`,n.barrierHeight),E=n.groundFactor===void 0?void 0:Z(a,`groundFactor`,n.groundFactor),A=S(n.output,[`soundPressureLevel`,`validity`,`outOfRange`,`status`]),j=n.sourceAreaWeights!==void 0,M=j?`complete, approximation and unresolvedCount`:`complete and approximation`;y(a,A.status!=null&&typeof A.status==`object`,`output.status must provide ${M} views`),f(a,A.status,j?se:Y,e=>`output.status must contain only ${M} views (${String(e)} is unsupported)`);let N=Object.freeze({...S(A.status,Y),...j?S(A.status,[`unresolvedCount`]):{}}),P=Object.freeze({...A,status:N}),F=n.maximumProfileSamples??128,I=x===`geographic`,L=l(a,n.spatialContext??(I?{coordinateSpace:`longitude-latitude`,metric:`none`}:void 0),I?{coordinateSpaces:[`longitude-latitude`],metrics:[`none`],edgeModels:[`linear`],units:[`meters`]}:{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`,`meters`],measure:`distance`});if(y(a,!I||L.datum===void 0||u(L.datum)===`EPSG:4326`,`spatialContext.datum must be WGS84 for geographic raster scaling`),x===`web-mercator`&&L.frame){let{frame:e}=L;y(a,e.kind===`crs`,`spatialContext.frame.kind must be crs for EPSG:3857 cell sizes`),e.crs!==void 0&&r(a,`spatialContext.frame.crs`,x,e.crs)}let R=L.frame?.unit?.metersPerUnit;y(a,R===void 0||R===1,`spatialContext.frame.unit.metersPerUnit must be 1 for a metric raster grid`),m(a,`maximumProfileSamples`,F,0,256),g(n.sourcePositions,[`float32x3`],`${a} sourcePositions`);let z=n.sourcePositions.length;if(m(a,`sourcePositions.length`,z,1,256),m(a,`grid receiver count × sourcePositions.length`,d*z,1,c),j){let{sourceAreaWeights:e}=n,{unresolvedCount:t}=N;y(a,h(e),`sourceAreaWeights must be a packed float32 view with one row per source position`),p(a,`sourceAreaWeights`,e,z),g(e,[`float32`],`${a} sourceAreaWeights`),y(a,h(t),`output.status.unresolvedCount must be a packed uint32 view with 1 row in area mode`),p(a,`output.status.unresolvedCount`,t,1),g(t,[`uint32`],`${a} output.status.unresolvedCount`)}for(let[e,t,r,s]of[[`sourceSoundPowerLevels`,n.sourceSoundPowerLevels,`float32`,z*i.length],[`parameters`,n.parameters,`float32`,o],[`output.soundPressureLevel`,P.soundPressureLevel,`float32`,d],[`output.validity`,P.validity,`uint32`,d],[`output.status.complete`,N.complete,`uint32`,1],[`output.status.approximation`,N.approximation,`uint32`,1]])p(a,e,t,s),g(t,[r],`${a} ${e}`);P.outOfRange!==void 0&&(p(a,`output.outOfRange`,P.outOfRange,d),g(P.outOfRange,[`uint32`],`${a} output.outOfRange`));for(let[e,t]of Object.entries({elevation:w,groundFactor:E,barrierHeight:T})){if(!t)continue;let n=`${a} ${e}`;if(e===`barrierHeight`){let{storage:e}=t;e.kind===`buffer`?y(a,h(e.values),`barrierHeight.storage.values must supply a graph data view`):e.kind===`texture`&&y(a,e.view?.texture!=null,`barrierHeight.storage.view must supply a graph texture view`)}O(t,s,n),C(n,t,s),t.storage.kind===`buffer`&&(p(a,`${e}.storage.values`,t.storage.values,d),g(t.storage.values,[t.format],`${n}.storage.values`),new b({id:n,metadata:s,bands:[t]})),t.validity&&(p(a,`${e}.validity`,t.validity,d),g(t.validity,[`uint32`],`${n}.validity`)),t.scale!==void 0&&v(a,`${e}.scale`,t.scale),t.offset!==void 0&&v(a,`${e}.offset`,t.offset)}let B=[P.soundPressureLevel,P.validity,N.approximation,...P.outOfRange?[P.outOfRange]:[]],V=N.unresolvedCount?[N.unresolvedCount]:[];k(a,[n.sourcePositions,n.sourceSoundPowerLevels,...n.sourceAreaWeights?[n.sourceAreaWeights]:[],n.parameters,...D(w),...E?D(E):[],...T?D(T):[]],[...B,N.complete,...V],[{inputs:[],outputs:B},{inputs:[P.validity],outputs:[N.complete]},{inputs:[],outputs:V}]),this.estimatedCommandNodeCount=ce+(T?le:0)+(j?ue:0),_(a,this.estimatedCommandNodeCount),this.props=Object.freeze({...n,grid:s,elevation:w,barrierHeight:T,groundFactor:E,output:P,cellSizeMode:x,maximumProfileSamples:F,spatialContext:L})}getCommandNodes(e){let{id:t,props:n}=this,{width:r,height:i}=n.grid,a=r*i,o=e.device.limits,s=de;return y(t,o.maxComputeWorkgroupSizeX>=s&&o.maxComputeWorkgroupSizeY>=s&&o.maxComputeInvocationsPerWorkgroup>=64,`grid raster conversion requires ${s}×${s} workgroups with 64 invocations`),m(t,`grid.width raster conversion workgroups`,Math.ceil(r/s),1,o.maxComputeWorkgroupsPerDimension),m(t,`grid.height raster conversion workgroups`,Math.ceil(i/s),1,o.maxComputeWorkgroupsPerDimension),A(e,t,n,{"canonical raster":4*a,"barrierHeight profile raster":n.barrierHeight?(n.groundFactor?8:4)*a:0,"receiver segment offsets":4*(a+1),"receiver/source pairs":(n.output.outOfRange?8:4)*a*n.sourcePositions.length,"unresolved receiver/element flags":n.sourceAreaWeights?4*a*n.sourcePositions.length:0}),T(t,e,n.elevation,[]),n.groundFactor&&T(t,e,n.groundFactor,[]),n.barrierHeight&&(T(`${t} barrierHeight`,e,n.barrierHeight,[]),y(t,o.maxStorageBuffersPerShaderStage>=X,`barrierHeight profiles require maxStorageBuffersPerShaderStage of at least ${X}`)),d(t,e,[n.sourcePositions,n.sourceSoundPowerLevels,...n.sourceAreaWeights?[n.sourceAreaWeights]:[],n.parameters,n.output.soundPressureLevel,n.output.validity,n.output.status.complete,n.output.status.approximation,...n.output.status.unresolvedCount?[n.output.status.unresolvedCount]:[],...n.output.outOfRange?[n.output.outOfRange]:[]]),oe(e,t,n)}},$=[.28,.56],fe=2,pe=Float32Array.of(87,91,97,101,103,98,91,86),me=Float32Array.of(.1,.3,.8,2.1,4.8,13,25,33),he=B({parameters:U,createInputs({world:e,aspect:t}){let n=Math.max(16,Math.min(120,Math.round(42*t))),r=z({width:n,height:42,cellSize:10,origin:[0,420]}),i=[0,0,e.width,e.height];return{grid:r,bounds:i,elevation:Float32Array.from({length:n*42},(e,t)=>{let r=Math.floor(t/n)/41,i=(t%n/(n-1)-(.55+.05*Math.sin(r*Math.PI*2)))/.043,a=(r-.29)/.14;return(18-14*Math.exp(-(a**2)))*Math.exp(-(i**2))}),source:V(n,42,i,$[0]*e.width,(1-$[1])*e.height)}},build(e,t){let{grid:n}=t,r=n.width*n.height,i=e.upload(`elevation`,`float32`,t.elevation),a=e.allocate(`source-positions`,`float32x3`,1),c=e.upload(`sound-power`,`float32`,pe),l=e.allocate(`parameters`,`float32`,o),u=e.allocate(`receiver-levels`,`float32`,r),d=e.allocate(`receiver-validity`,`uint32`,r),f=e.allocate(`complete`,`uint32`,1),p=e.allocate(`approximation`,`uint32`,1);return e.graph.add(new Q({grid:n,elevation:R(i.view,n),sourcePositions:a.view,sourceSoundPowerLevels:c.view,parameters:l.view,output:{soundPressureLevel:u.view,validity:d.view,status:{complete:f.view,approximation:p.view}}})),{outputs:{elevation:i,levels:u},update({groundFactor:e,receiverHeight:r}){a.write(Float32Array.of(t.source.column,t.source.row,fe)),l.write(s({groundFactor:e,receiverHeight:r,atmosphericAbsorption:me},n))}}},interaction:{kind:`place`,hint:`move the source`,rest:$,resolve(e,{inputs:t,values:n}){let{width:r,height:i}=t.grid,a=V(r,i,t.bounds,e.x,e.y),o=a.index!==t.source.index;return t.source=a,{rerun:o,glyphs:[{shape:`crosshair`,at:H(r,i,t.bounds,a.column,a.row)}],readout:`Source [${a.column}, ${a.row}] · receiver ${n.receiverHeight} m`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.elevation,columns:e.grid.width,rows:e.grid.height,ramp:`grey`,range:[0,18],smoothing:!0},{layer:`raster`,values:t.levels,columns:e.grid.width,rows:e.grid.height,range:[26,86],ramp:`sequential`,alpha:.82,smoothing:!0}]});export{he as default};