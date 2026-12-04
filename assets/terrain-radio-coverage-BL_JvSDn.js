import{D as e,N as t,_ as n,j as r,v as i,x as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as o,r as s}from"./analysis-validation-error-CvcPbFHS.js";import{t as c}from"./crs-identifier-Dtoa_xyB.js";import{f as l,r as u}from"./normalize-DwNgFnKZ.js";import{n as d,t as f}from"./projjson-CdhBA3jT.js";import{r as p,u as m}from"./raster-grid-004g_EJ0.js";import{n as h}from"./earth-DODowzP2.js";import{d as g,n as _}from"./construction-snapshot-DoJVhTks.js";import{b as v,c as y,d as b,f as x,i as S,l as C,m as w,p as T,r as E,u as ee}from"./raster-band-utils-CSuUYOxG.js";import{a as D,n as O}from"./raster-grid-metadata-DO6MhI3g.js";import{b as te,f as ne}from"./spatial-context-DmS4L1rK.js";import{t as re}from"./gpu-raster-DyQ7IG51.js";import{r as k}from"./terrain-binding-preflight-BtK0W7sy.js";import{s as A,u as j}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as ie}from"./gpu-reduction-3lRYdrui.js";import{t as M}from"./gpu-segmented-reduction-CKOHljCl.js";import{a as ae,l as oe,p as se,r as ce,t as N}from"./wgsl-common-BKrfDSni.js";import{i as le,n as ue}from"./terrain-sight-line-mofQf3AZ.js";import{t as de}from"./raster-band-CkYV6eRc.js";import{t as fe}from"./gpu-raster-grid-Czdi1kaA.js";import{n as P}from"./define-run-CmSjKmXo.js";import{B as F,V as I}from"./pointer-overlay-BrluZLp7.js";import{k as L}from"./entry-preview-BpX85BBF.js";var R=1048576,z=3e7,B=1e11,pe=5e5,V={uniform:0,geographic:1,"web-mercator":2},H=1e4,U=.1,me=Math.fround(1/(2*h*U));function W(e,t,n,r){let i=r===`geographic`?[`EPSG:4326`,`OGC:CRS84`]:[`EPSG:3857`];s(e,typeof n==`string`&&i.includes(c(n)),`${t} must identify ${i.join(` or `)} for ${r} cell sizes`)}function he(e,t,n){if(!t)return;let r=`grid.coordinateReferenceSystem`,{authority:i,wellKnownText:a,projectionJson:o}=t;n!==`uniform`&&i!==void 0&&W(e,`${r}.authority`,i,n);let p=t=>{s(e,t!==`geographic`||n===`geographic`,`cellSizeMode must be geographic for angular ${r} coordinates`),s(e,n!==`geographic`||t===`geographic`,`cellSizeMode geographic requires angular ${r} coordinates`)},m=t=>{if(p(t.kind),n===`geographic`)s(e,Math.abs(t.angularUnit/(Math.PI/180)-1)<=1e-12,`${r} horizontal units must be degrees for geographic cell sizes`);else if(s(e,t.toMeter===1,`${r} horizontal units must be metres for ${n} cell sizes`),n===`web-mercator`){let{parameters:n,ellipsoid:i}=t;s(e,t.projection===`merc`&&i.semiMajorAxis===6378137&&i.eccentricitySquared===0&&t.primeMeridian===0&&[`lon_0`,`lat_0`,`lat_ts`,`x_0`,`y_0`].every(e=>Number(n[e]??0)===0)&&Number(n.k_0??n.k??1)===1,`${r} must describe EPSG:3857 for web-mercator cell sizes`)}};if(typeof i==`string`){let e=c(i);if(e===`OGC:CRS84`||e===`OGC:CRS84h`)p(`geographic`);else{let t;try{t=u(e)}catch(e){if(!(e instanceof l))throw e}t&&m(t)}}for(let[t,n]of[[`wellKnownText`,a],[`projectionJson`,o]]){if(n===void 0)continue;if(typeof n==`object`&&n?.type===`GeographicCRS`&&Object.keys(n).every(e=>e===`type`||e===`name`)){p(`geographic`);continue}let i;try{i=u(n,{parsers:[d,f]})}catch{s(e,!1,`${r}.${t} must describe a supported CRS and units`)}m(i)}}function G(e,t,n=`uniform`){s(e,t!=null,`grid must supply raster metadata`);let r=_(t,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);s(e,Array.isArray(r.affine),`grid.affine must contain six finite values`);let i=O(r),o=D(e,i);s(e,i.pixelInterpretation===`area`||i.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),m(e,n),he(e,i.coordinateReferenceSystem,n),T(e,i,n),w(e,i);let c=p(i),l=n===`geographic`?90:20037508.342789244;return n!==`uniform`&&(a(e,`grid first row edge`,c.northEdge,-l,l),a(e,`grid last row edge`,c.southEdge,-l,l)),{grid:i,cellCount:o,cellSizeMode:n,georeference:c}}function ge(e,t,n=new Float32Array(7)){let r=`terrain-radio-coverage`;C(r,n,7);let{receiverHeight:i=1.5,effectiveEarthRadiusFactor:o=4/3}=e,{cellSizeMode:s,georeference:c}=G(r,t,e.cellSizeMode);return a(r,`receiverHeight`,i,0,H),o!==1/0&&a(r,`effectiveEarthRadiusFactor`,o,U),n.set([i,1/(2*h*o),...c.cellSize,s===`uniform`?0:c.northEdge,s===`uniform`?0:c.southEdge,V[s]]),n}var K=`GPUTerrainRadioCoverage`,_e=299792458,q=`const DECIBELS_PER_LOG2: f32 = ${j(10*Math.log10(2))};`,J=`
const LINE_OF_SIGHT: u32 = 1u;
const FULL_PROFILE: u32 = 2u;
`,ve=`
struct RadioProfile {
  startPixel: vec2<f32>,
  endPixel: vec2<f32>,
  elevationDatum: f32,
  startGround: f32,
  intervalCount: u32,
  groundDistance: f32,
  curvatureScale: f32,
  inverseWavelength: f32,
}

// Relative float32 band for a signed comparison of the two weighted rises.
const GRAZING_ROUNDOFF: f32 = 9.5367431640625e-7;

struct RadioEdge {
  sampleIndex: u32,
  height: f32,
  diffractionParameter: f32,
  valid: bool,
}

fn isAntennaHeight(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 &&
    value <= ${j(H)};
}

fn interpolateRadioElevationRow(baseColumn: u32, nextColumn: u32, row: u32, fraction: f32, datum: f32) -> vec2<f32> {
  let first = getElevation(baseColumn, row);
  if (!isFiniteValue(first)) { return vec2<f32>(0.0); }
  if (fraction == 0.0) { return vec2<f32>(first - datum, 1.0); }
  let second = getElevation(nextColumn, row);
  if (!isFiniteValue(second)) { return vec2<f32>(0.0); }
  return vec2<f32>(interpolateElevation(first - datum, second - datum, fraction), 1.0);
}

// Shift the participating DEM values before bilinear interpolation. Subtracting a datum after
// interpolation would already have rounded away some of the rise along a fractional profile.
fn sampleRadioElevation(pixel: vec2<f32>, datum: f32) -> vec2<f32> {
  let wholePixel = floor(pixel);
  let base = vec2<u32>(wholePixel);
  let next = min(base + vec2<u32>(1u), vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  let fraction = pixel - wholePixel;
  let top = interpolateRadioElevationRow(base.x, next.x, base.y, fraction.x, datum);
  if (fraction.y == 0.0 || top.y == 0.0) { return top; }
  let bottom = interpolateRadioElevationRow(base.x, next.x, next.y, fraction.x, datum);
  if (bottom.y == 0.0) { return bottom; }
  return vec2<f32>(interpolateElevation(top.x, bottom.x, fraction.y), 1.0);
}

fn radioSampleCoordinate(start: f32, end: f32, sampleIndex: u32, count: u32) -> f32 {
  let startWeight = count - sampleIndex;
  let startWhole = floor(start);
  let endWhole = floor(end);
  // Keep the weighted whole pixels exact even if the products exceed float32 integer precision.
  // The pair and profile limits bound the numerator to less than 2^32. One endpoint is an
  // integer, so an exact lattice hit also has an exactly representable fractional contribution.
  let whole = u32(startWhole) * startWeight + u32(endWhole) * sampleIndex;
  let remainder = whole % count;
  let fraction = (start - startWhole) * f32(startWeight) + (end - endWhole) * f32(sampleIndex);
  return f32((whole - remainder) / count) + (f32(remainder) + fraction) / f32(count);
}

fn sampleRadioProfile(profile: RadioProfile, sampleIndex: u32) -> vec2<f32> {
  if (sampleIndex == 0u) { return vec2<f32>(profile.startGround, 1.0); }
  if (sampleIndex == profile.intervalCount) {
    return sampleRadioElevation(profile.endPixel, profile.elevationDatum);
  }
  let pixel = vec2<f32>(
    radioSampleCoordinate(profile.startPixel.x, profile.endPixel.x, sampleIndex, profile.intervalCount),
    radioSampleCoordinate(profile.startPixel.y, profile.endPixel.y, sampleIndex, profile.intervalCount)
  );
  return sampleRadioElevation(pixel, profile.elevationDatum);
}

// ITU-R P.526 single knife-edge approximation, with the zero-loss cutoff.
fn getKnifeEdgeLoss(diffractionParameter: f32) -> f32 {
  if (diffractionParameter <= -0.78) { return 0.0; }
  let shifted = diffractionParameter - 0.1;
  var logarithm: f32;
  if (shifted > 1.0) {
    // Factor out shifted to keep the calculation finite for large obstacles.
    let inverse = 1.0 / shifted;
    logarithm = log2(shifted) + log2(sqrt(1.0 + inverse * inverse) + 1.0);
  } else {
    logarithm = log2(sqrt(1.0 + shifted * shifted) + shifted);
  }
  return 6.9 + 2.0 * DECIBELS_PER_LOG2 * logarithm;
}

fn findRadioEdge(
  profile: RadioProfile,
  startIndex: u32,
  endIndex: u32,
  startHeight: f32,
  endHeight: f32,
  onlyTerrainEdges: bool
) -> RadioEdge {
  // Any v <= -1 is below the zero-loss cutoff. This also represents an empty subpath.
  var strongest = RadioEdge(0u, 0.0, -1.0, true);
  if (startIndex + 1u >= endIndex) { return strongest; }
  var previousGround = 0.0;
  if (onlyTerrainEdges) { previousGround = sampleRadioProfile(profile, startIndex).x; }
  var sample = sampleRadioProfile(profile, startIndex + 1u);
  let intervalCount = f32(profile.intervalCount);
  let intervalDistance = profile.groundDistance / intervalCount;
  for (var sampleOffset = 1u; sampleOffset <= MAXIMUM_PROFILE_SAMPLES; sampleOffset++) {
    let sampleIndex = startIndex + sampleOffset;
    if (sampleIndex >= endIndex) { break; }
    let currentGround = sample.x;
    if (sample.y == 0.0 || !isFiniteValue(currentGround)) {
      return RadioEdge(0u, 0.0, 0.0, false);
    }
    if (onlyTerrainEdges || sampleIndex + 1u < endIndex) {
      sample = sampleRadioProfile(profile, sampleIndex + 1u);
    }
    if (onlyTerrainEdges) {
      // Subsidiary knife edges require a downward turn in the sampled terrain. Test the
      // uncurved ground so that collinear ridge faces and the smooth Earth bulge add no edges.
      let riseBefore = currentGround - previousGround;
      let riseAfter = sample.x - currentGround;
      previousGround = currentGround;
      let roundingBand = GRAZING_ROUNDOFF * (abs(riseBefore) + abs(riseAfter));
      if (riseBefore - riseAfter <= roundingBand) { continue; }
    }
    // d1*d2/(2*k*R) is measured relative to the full path's chord; reuse the same
    // curved terrain heights when the Deygout subpaths establish their own chords.
    let bulgeFraction = f32(sampleIndex * (profile.intervalCount - sampleIndex)) /
      (intervalCount * intervalCount);
    let height = (currentGround - profile.startGround) + profile.curvatureScale * bulgeFraction;
    let beforeWeight = f32(sampleOffset);
    let afterWeight = f32(endIndex - sampleIndex);
    let leadingRise = height - startHeight;
    let trailingRise = endHeight - height;
    let leadingLeg = vec2<f32>(intervalDistance * beforeWeight, leadingRise);
    let trailingLeg = vec2<f32>(intervalDistance * afterWeight, trailingRise);
    let leadingDistance = length(leadingLeg);
    let trailingDistance = length(trailingLeg);
    if (!isFiniteValue(leadingDistance) || !isFiniteValue(trailingDistance) ||
        leadingDistance == 0.0 || trailingDistance == 0.0) {
      return RadioEdge(0u, 0.0, 0.0, false);
    }
    // Compare the slopes using exact integer weights before forming a distance fraction.
    // This is also the signed turn determinant divided by the interval distance.
    let weightedLeadingRise = leadingRise * afterWeight;
    let weightedTrailingRise = trailingRise * beforeWeight;
    let weightedClearance = weightedLeadingRise - weightedTrailingRise;
    let roundingBand = GRAZING_ROUNDOFF * (abs(weightedLeadingRise) + abs(weightedTrailingRise));
    var diffractionParameter = 0.0;
    if (abs(weightedClearance) > roundingBand) {
      // P.526 Eq. 27 in the vertical path plane: positive turn means an obstructing edge.
      let angle = guardedAtan2(intervalDistance * weightedClearance, dot(leadingLeg, trailingLeg));
      diffractionParameter = angle *
        sqrt(2.0 * profile.inverseWavelength / (1.0 / leadingDistance + 1.0 / trailingDistance));
    }
    if (!isFiniteValue(diffractionParameter)) { return RadioEdge(0u, 0.0, 0.0, false); }
    if (diffractionParameter > strongest.diffractionParameter) {
      strongest = RadioEdge(sampleIndex, height, diffractionParameter, true);
    }
  }
  return strongest;
}
`;function ye(e,t,n){let{width:r,height:i}=n.grid,{output:a,cellSizeMode:o,maximumProfileSamples:s,diffractionMethod:c}=n,l=r*i,u=n.transmitterPositions.length,d=l*u,f=n.aggregation===`energetic-sum`,p=S(e,t,n.elevation,n.grid,!0),m=g(e,`${t}-offsets`,`uint32`,l+1),h=g(e,`${t}-pair-keys`,`uint32`,d),_=g(e,`${t}-pair-flags`,`uint32`,d),v=g(e,`${t}-receiver-keys`,`uint32`,l),y=g(e,`${t}-server-candidates`,`uint32`,d),b=g(e,`${t}-minimum-flags`,`uint32`,1),x=f?g(e,`${t}-energies`,`float32`,d):void 0,C=f?g(e,`${t}-total-energies`,`float32`,l):void 0;return[...p.nodes,A(e,{id:`${t}-segments`,operation:K,variant:`receiver-segments`,bindings:[{name:`segmentOffsets`,view:m,type:`u32`,access:`read_write`}],invocationCount:l+1,body:`segmentOffsets[segmentOffsetsOffset + index] = index * ${u}u;`}),A(e,{id:`${t}-profiles`,operation:K,variant:`${c}-${o}`,bindings:[{name:`elevationValues`,view:p.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:p.band.validity,type:`u32`,access:`read`},{name:`positions`,view:n.transmitterPositions,type:`f32`,access:`read`},{name:`signals`,view:n.transmitterSignals,type:`f32`,access:`read`},{name:`settings`,view:n.parameters,type:`f32`,access:`read`},{name:`pairKeys`,view:h,type:`u32`,access:`read_write`},{name:`pairFlags`,view:_,type:`u32`,access:`read_write`}],invocationCount:d,declarations:`
const WIDTH: u32 = ${r}u;
const HEIGHT: u32 = ${i}u;
const TRANSMITTER_COUNT: u32 = ${u}u;
const MAXIMUM_PROFILE_SAMPLES: u32 = ${s}u;
const MINIMUM_DISTANCE: f32 = ${j(1)};
const MAXIMUM_DISTANCE: f32 = ${j(pe)};
const MINIMUM_FREQUENCY: f32 = ${j(z)};
const MAXIMUM_FREQUENCY: f32 = ${j(B)};
const LIGHT_SPEED: f32 = ${j(_e)};
const MAXIMUM_CURVATURE: f32 = ${j(me)};
${se}
${oe}
${ae}
${q}
${J}
${le}
${o===`uniform`?``:ue(o)}
${ve}
`,body:`
  pairKeys[pairKeysOffset + index] = 0u;
  pairFlags[pairFlagsOffset + index] = 0u;
  if (settings[settingsOffset + 6u] != ${V[o]}.0) { return; }
  let receiver = index / TRANSMITTER_COUNT;
  let receiverColumn = receiver % WIDTH;
  let receiverRow = receiver / WIDTH;
  let receiverPixel = vec2<f32>(f32(receiverColumn), f32(receiverRow));
  let positionBase = positionsOffset + 3u * (index % TRANSMITTER_COUNT);
  let signalBase = signalsOffset + 2u * (index % TRANSMITTER_COUNT);
  let transmitterPixel = vec2<f32>(positions[positionBase], positions[positionBase + 1u]);
  let transmitterHeight = positions[positionBase + 2u];
  let receiverHeight = settings[settingsOffset];
  let curvature = settings[settingsOffset + 1u];
  let radiatedPower = signals[signalBase];
  let frequency = signals[signalBase + 1u];
  if (!isFiniteValue(transmitterPixel.x) || !isFiniteValue(transmitterPixel.y) ||
      any(transmitterPixel < vec2<f32>(0.0)) ||
      any(transmitterPixel > vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u))) ||
      !isAntennaHeight(transmitterHeight) || !isAntennaHeight(receiverHeight) ||
      !isFiniteValue(radiatedPower) || !isFiniteValue(frequency) ||
      frequency < MINIMUM_FREQUENCY || frequency > MAXIMUM_FREQUENCY ||
      !isFiniteValue(curvature) || curvature < 0.0 || curvature > MAXIMUM_CURVATURE) { return; }

  if (!isValidPixel(receiverColumn, receiverRow)) { return; }
  let receiverGround = getElevation(receiverColumn, receiverRow);
  if (!isFiniteValue(receiverGround)) { return; }

  let packedCellSize = vec2<f32>(settings[settingsOffset + 2u], settings[settingsOffset + 3u]);
  let cellSize = ${o===`uniform`?`packedCellSize`:`getRayGroundCell(packedCellSize, settings[settingsOffset + 4u], settings[settingsOffset + 5u], 0.5 * (transmitterPixel.y + receiverPixel.y) + 0.5)`};
  if (!isFiniteValue(cellSize.x) || !isFiniteValue(cellSize.y) || any(cellSize <= vec2<f32>(0.0))) { return; }

  // Follow the same physical profile when the endpoints are swapped. The scan's first edge
  // on an exact tie is then independent of which endpoint supplies the transmitter.
  let reverseProfile = receiverPixel.y < transmitterPixel.y ||
    (receiverPixel.y == transmitterPixel.y && receiverPixel.x < transmitterPixel.x);
  let startPixel = select(transmitterPixel, receiverPixel, reverseProfile);
  let endPixel = select(receiverPixel, transmitterPixel, reverseProfile);
  let datumPixel = vec2<u32>(floor(startPixel));
  let elevationDatum = getElevation(datumPixel.x, datumPixel.y);
  if (!isFiniteValue(elevationDatum)) { return; }
  let transmitterSample = sampleRadioElevation(transmitterPixel, elevationDatum);
  if (transmitterSample.y == 0.0 || !isFiniteValue(transmitterSample.x)) { return; }
  let relativeReceiverGround = receiverGround - elevationDatum;
  let startGround = select(transmitterSample.x, relativeReceiverGround, reverseProfile);
  let endGround = select(relativeReceiverGround, transmitterSample.x, reverseProfile);
  let startHeight = select(transmitterHeight, receiverHeight, reverseProfile);
  let endHeight = (endGround - startGround) + select(receiverHeight, transmitterHeight, reverseProfile);
  let delta = endPixel - startPixel;
  let groundDistance = length(delta * cellSize);
  let slantDistance = length(vec2<f32>(groundDistance, endHeight - startHeight));
  if (!isFiniteValue(slantDistance) || slantDistance > MAXIMUM_DISTANCE) { return; }

  let nominalIntervals = max(1u, u32(ceil(max(abs(delta.x), abs(delta.y)))));
  let intervals = min(nominalIntervals, MAXIMUM_PROFILE_SAMPLES + 1u);
  let inverseWavelength = frequency / LIGHT_SPEED;
  let freeSpaceLoss = 2.0 * DECIBELS_PER_LOG2 *
    log2(12.566370614359172 * max(slantDistance, MINIMUM_DISTANCE) * inverseWavelength);
  var diffractionLoss = 0.0;
  var visible = true;
  if (intervals > 1u) {
    let profile = RadioProfile(startPixel, endPixel, elevationDatum, startGround, intervals, groundDistance,
      (curvature * groundDistance) * groundDistance, inverseWavelength);
    let dominant = findRadioEdge(profile, 0u, intervals, startHeight, endHeight, false);
    if (!dominant.valid) { return; }
    visible = dominant.diffractionParameter <= 0.0;
    diffractionLoss = getKnifeEdgeLoss(dominant.diffractionParameter);
    ${c===`deygout`?`
    if (diffractionLoss > 0.0) {
      let leading = findRadioEdge(profile, 0u, dominant.sampleIndex, startHeight, dominant.height, true);
      let trailing = findRadioEdge(profile, dominant.sampleIndex, intervals, dominant.height, endHeight, true);
      if (!leading.valid || !trailing.valid) { return; }
      diffractionLoss += getKnifeEdgeLoss(leading.diffractionParameter) +
        getKnifeEdgeLoss(trailing.diffractionParameter);
    }`:``}
  }
  let power = radiatedPower - freeSpaceLoss - diffractionLoss;
  if (!isFiniteValue(power)) { return; }
  // Collapse signed zeros so equal dBm always ties on transmitter row.
  pairKeys[pairKeysOffset + index] = getOrderedKey(select(power, 0.0, power == 0.0));
  pairFlags[pairFlagsOffset + index] =
    select(0u, LINE_OF_SIGHT, visible) | select(0u, FULL_PROFILE, intervals == nominalIntervals);
`}),...new M({id:`${t}-peaks`,segmentOffsets:m,input:h,output:v,operation:`max`}).getCommandNodes(e),A(e,{id:`${t}-server-candidates`,operation:K,variant:n.aggregation,bindings:[{name:`pairKeys`,view:h,type:`u32`,access:`read`},{name:`receiverKeys`,view:v,type:`u32`,access:`read`},{name:`serverCandidates`,view:y,type:`u32`,access:`read_write`},...x?[{name:`energies`,view:x,type:`f32`,access:`read_write`}]:[]],invocationCount:d,declarations:x?N+q:``,body:`
  let key = pairKeys[pairKeysOffset + index];
  let peak = receiverKeys[receiverKeysOffset + index / ${u}u];
  serverCandidates[serverCandidatesOffset + index] =
    select(0xffffffffu, index % ${u}u, key != 0u && key == peak);
  ${x?`
  var energy = 0.0;
  if (key != 0u) {
    // Normalize in dBm before exponentiating; at least one valid term is exactly one.
    energy = exp2((decodeOrderedKey(key) - decodeOrderedKey(peak)) / DECIBELS_PER_LOG2);
  }
  energies[energiesOffset + index] = energy;`:``}
`}),...new M({id:`${t}-best-server`,segmentOffsets:m,input:y,output:a.bestServerIndex,operation:`min`}).getCommandNodes(e),...x&&C?new M({id:`${t}-energy-sum`,segmentOffsets:m,input:x,output:C,operation:`sum`}).getCommandNodes(e):[],A(e,{id:`${t}-receivers`,operation:K,variant:n.aggregation,bindings:[{name:`pairFlags`,view:_,type:`u32`,access:`read`},{name:`receiverKeys`,view:v,type:`u32`,access:`read`},{name:`bestServer`,view:a.bestServerIndex,type:`u32`,access:`read`},{name:`receivedPower`,view:a.receivedPower,type:`f32`,access:`read_write`},{name:`lineOfSight`,view:a.lineOfSight,type:`u32`,access:`read_write`},{name:`validity`,view:a.validity,type:`u32`,access:`read_write`},...C?[{name:`totalEnergies`,view:C,type:`f32`,access:`read`}]:[]],invocationCount:l,declarations:N+ce+q+J,body:`
  let best = bestServer[bestServerOffset + index];
  var power = getNaN();
  var visible = 0u;
  if (best != 0xffffffffu) {
    power = decodeOrderedKey(receiverKeys[receiverKeysOffset + index]);
    ${C?`power += DECIBELS_PER_LOG2 * log2(totalEnergies[totalEnergiesOffset + index]);`:``}
    visible = pairFlags[pairFlagsOffset + index * ${u}u + best] & LINE_OF_SIGHT;
  }
  receivedPower[receivedPowerOffset + index] = power;
  lineOfSight[lineOfSightOffset + index] = visible;
  validity[validityOffset + index] = select(0u, 1u, best != 0xffffffffu);
`}),...new ie({id:`${t}-profile-completeness`,input:_,output:b,operation:`min`}).getCommandNodes(e),A(e,{id:`${t}-status`,operation:K,variant:`status`,bindings:[{name:`minimumFlags`,view:b,type:`u32`,access:`read`},{name:`complete`,view:a.status.complete,type:`u32`,access:`read_write`},{name:`approximation`,view:a.status.approximation,type:`u32`,access:`read_write`}],invocationCount:1,declarations:J,body:`
  complete[completeOffset] = select(0u, 1u, minimumFlags[minimumFlagsOffset] >= FULL_PROFILE);
  approximation[approximationOffset] = 1u;
`})]}var Y=[`complete`,`approximation`],X=13,Z=8,Q=256,be=128,xe=class{id;estimatedCommandNodeCount=X;props;constructor(e){let c=_(e,[`id`,`grid`,`elevation`,`spatialContext`,`cellSizeMode`,`transmitterPositions`,`transmitterSignals`,`parameters`,`maximumProfileSamples`,`diffractionMethod`,`aggregation`,`output`]),l=c.id??`terrain-radio-coverage`,u={id:l,contributor:`GPUTerrainRadioCoverage`};this.id=l;let{grid:d,cellCount:f,cellSizeMode:p}=G(l,c.grid,c.cellSizeMode),m=p===`geographic`,h=te(l,c.spatialContext??(m?{coordinateSpace:`longitude-latitude`,metric:`none`}:void 0),m?{coordinateSpaces:[`longitude-latitude`],metrics:[`none`],edgeModels:[`linear`],units:[`meters`]}:{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`,`meters`],measure:`distance`});s(l,!m||h.datum===void 0||ne(h.datum)===`EPSG:4326`,`spatialContext.datum must be WGS84 for geographic cell sizes`);let g=h.frame?.unit?.metersPerUnit;if(s(l,g===void 0||g===1,`spatialContext.frame.unit.metersPerUnit must be 1 for a metric raster grid`),p===`web-mercator`&&h.frame){let{frame:e}=h;s(l,e.kind===`crs`,`spatialContext.frame.kind must be crs for web-mercator cell sizes`),e.crs!==void 0&&W(l,`spatialContext.frame.crs`,e.crs,p)}let b=c.maximumProfileSamples??be,S=c.diffractionMethod??`deygout`,C=c.aggregation??`max`;n(l,`maximumProfileSamples`,b,0,256),s(l,S===`single-knife-edge`||S===`deygout`,`diffractionMethod must be single-knife-edge or deygout`),s(l,C===`max`||C===`energetic-sum`,`aggregation must be max or energetic-sum`),s(l,c.elevation!=null&&typeof c.elevation==`object`,`elevation must supply a raster band`);let w=y(new Proxy(c.elevation,{get(e,t,n){let r=Reflect.get(e,t,n);return t===`storage`&&s(l,typeof r==`object`&&!!r,`elevation.storage must be a buffer or texture`),r}})),{storage:T}=w;s(l,T.kind===`buffer`||T.kind===`texture`,`elevation.storage must be a buffer or texture`),T.kind===`buffer`?(t(l,`elevation.storage.values`,T.values,f),r(T.values,[w.format],u,`elevation.storage.values`)):s(l,T.view instanceof o,`elevation.storage.view must be a graph texture view`);let D=`${l} elevation`;ee(w,d,D),w.validity&&(t(l,`elevation.validity`,w.validity,f),r(w.validity,[`uint32`],u,`elevation.validity`)),w.scale!==void 0&&a(l,`elevation.scale`,w.scale),w.offset!==void 0&&a(l,`elevation.offset`,w.offset),T.kind===`buffer`?new re({id:D,metadata:d,bands:[w]}):v(D,w,d),r(c.transmitterPositions,[`float32x3`],u,`transmitterPositions`);let O=c.transmitterPositions.length;n(l,`transmitterPositions.length`,O,1,256),n(l,`grid receiver count × transmitterPositions.length`,f*O,1,R),s(l,c.output!=null,`output must supply coverage views and status`);let k=_(c.output,[`receivedPower`,`bestServerIndex`,`lineOfSight`,`validity`,`status`]);s(l,k.status!=null&&Reflect.ownKeys(k.status).every(e=>Y.some(t=>t===e)),`output.status must contain only complete and approximation views`);let A=Object.freeze({...k,status:_(k.status,Y)});for(let[e,n,i,a]of[[`transmitterSignals`,c.transmitterSignals,`float32x2`,O],[`parameters`,c.parameters,`float32`,7],[`output.receivedPower`,A.receivedPower,`float32`,f],[`output.bestServerIndex`,A.bestServerIndex,`uint32`,f],[`output.lineOfSight`,A.lineOfSight,`uint32`,f],[`output.validity`,A.validity,`uint32`,f],[`output.status.complete`,A.status.complete,`uint32`,1],[`output.status.approximation`,A.status.approximation,`uint32`,1]])t(l,e,n,a),r(n,[i],u,e);x(l,[A.receivedPower,A.bestServerIndex,A.lineOfSight,A.validity,A.status.complete,A.status.approximation],[...E(w),c.transmitterPositions,c.transmitterSignals,c.parameters]),i(l,this.estimatedCommandNodeCount),this.props=Object.freeze({grid:d,elevation:w,cellSizeMode:p,transmitterPositions:c.transmitterPositions,transmitterSignals:c.transmitterSignals,parameters:c.parameters,maximumProfileSamples:b,diffractionMethod:S,aggregation:C,output:A})}getCommandNodes(t){let{id:r,props:i}=this,{width:a,height:o}=i.grid,c=a*o,{limits:l}=t.device;s(r,l.maxStorageBuffersPerShaderStage>=7,`maxStorageBuffersPerShaderStage must be at least 7 for radio coverage (received ${l.maxStorageBuffersPerShaderStage})`),s(r,l.maxComputeWorkgroupSizeX>=Q&&l.maxComputeWorkgroupSizeY>=Z&&l.maxComputeInvocationsPerWorkgroup>=Q,`grid raster conversion and transmitter reductions require ${Q} x invocations and ${Z} y invocations per workgroup dimension`);for(let[e,t]of[[`width`,a],[`height`,o]])n(r,`grid.${e} raster conversion workgroups`,Math.ceil(t/Z),1,l.maxComputeWorkgroupsPerDimension);return b(r,t,i.elevation,[]),e(r,t,[i.transmitterPositions,i.transmitterSignals,i.parameters,i.output.receivedPower,i.output.bestServerIndex,i.output.lineOfSight,i.output.validity,i.output.status.complete,i.output.status.approximation]),k(t,r,i,{"canonical raster":4*c,"receiver segment offsets":4*(c+1),"receiver/transmitter pairs":4*c*i.transmitterPositions.length}),ye(t,r,i)}},$=[.15,.52],Se=10,Ce=Float32Array.of(50,1e9),we=P({parameters:L,rebuildOn:[`diffractionMethod`],buildCache:2,createInputs({world:e,aspect:t}){let n=Math.max(18,Math.min(80,Math.round(34*t))),r=fe({width:n,height:34,cellSize:100,origin:[0,3400]}),i=[0,0,e.width,e.height];return{grid:r,bounds:i,elevation:Float32Array.from({length:n*34},(e,t)=>{let r=Math.floor(t/n)/33,i=t%n/(n-1),a=.035*Math.sin(2*Math.PI*r),o=(i-.31-a)/.031,s=(i-.51+a)/.038,c=(i-.73-a)/.032;return 35*Math.exp(-(o**2))+50*Math.exp(-(s**2))+30*Math.exp(-(c**2))}),transmitter:F(n,34,i,$[0]*e.width,(1-$[1])*e.height)}},build(e,t,n){let{grid:r}=t,i=r.width*r.height,a=e.upload(`elevation`,`float32`,t.elevation),o=e.allocate(`transmitter-positions`,`float32x3`,1),s=e.upload(`transmitter-signals`,`float32x2`,Ce),c=e.allocate(`parameters`,`float32`,7),l=e.allocate(`received-power`,`float32`,i);return e.graph.add(new xe({grid:r,elevation:de(a.view,r),transmitterPositions:o.view,transmitterSignals:s.view,parameters:c.view,diffractionMethod:n.diffractionMethod===0?`deygout`:`single-knife-edge`,output:{receivedPower:l.view,bestServerIndex:e.allocate(`best-server`,`uint32`,i).view,lineOfSight:e.allocate(`line-of-sight`,`uint32`,i).view,validity:e.allocate(`validity`,`uint32`,i).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{elevation:a,receivedPower:l},update({receiverHeight:e}){let{column:n,row:i}=t.transmitter;o.write(Float32Array.of(n,i,Se)),c.write(ge({receiverHeight:e},r))}}},interaction:{kind:`place`,hint:`move the transmitter`,rest:$,resolve(e,{inputs:t,values:n}){let{width:r,height:i}=t.grid,a=F(r,i,t.bounds,e.x,e.y),o=a.index!==t.transmitter.index;return t.transmitter=a,{rerun:o,glyphs:[{shape:`crosshair`,at:I(r,i,t.bounds,a.column,a.row)}],readout:`Transmitter [${a.column}, ${a.row}] · receiverHeight ${n.receiverHeight} m`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.elevation,columns:e.grid.width,rows:e.grid.height,ramp:`grey`,range:[0,50],smoothing:!0},{layer:`raster`,values:t.receivedPower,columns:e.grid.width,rows:e.grid.height,ramp:`sequential`,range:[-120,-55],alpha:.82,smoothing:!0}]});export{we as default};