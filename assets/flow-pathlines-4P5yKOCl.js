import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,s as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,N as a,O as o,_ as s,j as c,o as l,v as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{t as h}from"./crs-identifier-Dtoa_xyB.js";import{t as g}from"./wkt-crs-BF9NujhX.js";import{b as _}from"./spatial-context-DmS4L1rK.js";import{n as v}from"./temporal-context-xddVhAJD.js";import{s as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{l as b,p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{r as C}from"./raster-band-utils-CSuUYOxG.js";import{n as w}from"./raster-grid-metadata-DO6MhI3g.js";import{r as T}from"./raster-storage-preflight-7PdhsIKy.js";import{t as E}from"./raster-view-validation-CV1Y_wvR.js";import{i as D}from"./residence-time-parameters-DcLAm6Xl.js";import{i as O}from"./spectral-poisson-parameters-BJ8Vky-9.js";import{t as k}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as A}from"./binary-search-wgsl-KqEjkes6.js";import{t as j}from"./vector-field-sampling-KzXxZj8z.js";import{n as M}from"./define-run-CmSjKmXo.js";import{o as N}from"./pointer-overlay-BrluZLp7.js";import{nn as P}from"./entry-preview-BpX85BBF.js";var F=`GPUFlowPathlines`,ee=2048,te=2048,ne=l(8),re=l(16),I=2**-126;function L(t,n=new Float32Array(4+t.snapshotTimes.length)){let{snapshotTimes:r,startTime:i,endTime:a,timeStep:o,releaseEndTime:c=a}=t,l=F;s(l,`snapshotTimes.length`,r.length,2,64),e(l,n.length===4+r.length,`destination must have exactly ${4+r.length} rows`),d(l,`timeStep`,o,I),d(l,`startTime`,i),d(l,`endTime`,a),d(l,`releaseEndTime`,c);let u=r.map((e,t)=>(d(l,`snapshotTimes[${t}]`,e),Math.fround(e)||0));for(let e=1;e<u.length;e++){let t=Math.fround(u[e]-u[e-1]);d(l,`snapshotTimes[${e}] minus snapshotTimes[${e-1}]`,t,I)}let f=Math.fround(i)||0,p=Math.fround(a)||0,m=Math.fround(c)||0;return e(l,u[0]<=f&&f<=p&&p<=u[u.length-1],`startTime and endTime must be ordered and within snapshotTimes after float32 packing`),e(l,f<=m&&m<=p,`releaseEndTime must be within startTime and endTime`),n[0]=f,n[1]=p,n[2]=o,n[3]=m,n.set(u,4),n}var R;(function(e){e[e.ReachedEndTime=0]=`ReachedEndTime`,e[e.OutsideDomain=1]=`OutsideDomain`,e[e.MissingData=2]=`MissingData`,e[e.NumericalFailure=3]=`NumericalFailure`,e[e.IterationLimitReached=4]=`IterationLimitReached`,e[e.InvalidParameters=5]=`InvalidParameters`})(R||={});var z=`
${x}
fn isFiniteVector(value: vec2<f32>) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}
`;function B(e,t){let n=(e,t)=>{let n=[`!isFiniteValue(raw${e})`];return t.hasValidity&&n.push(`validity${e}[validity${e}Offset + index] == 0u`),t.noDataValue!==void 0&&Number.isFinite(t.noDataValue)&&n.push(`raw${e} == ${r(t.noDataValue)}`),n.join(` || `)};return`
  let rawX = velocityX[velocityXOffset + index];
  let rawY = velocityY[velocityYOffset + index];
  var velocity = vec2<f32>(getNaN());
  if (!(${n(`X`,e)} || ${n(`Y`,t)})) {
    let decoded = vec2<f32>(
      rawX * ${r(e.scale)} + ${r(e.offset)},
      rawY * ${r(t.scale)} + ${r(t.offset)}
    );
    if (isFiniteVector(decoded)) { velocity = decoded; }
  }
  let address = fieldOffset + 2u * index;
  field[address] = velocity.x;
  field[address + 1u] = velocity.y;
`}var V=S+z;function H(e){return`
const START_TIME: u32 = 0u;
const END_TIME: u32 = 1u;
const TIME_STEP: u32 = 2u;
const RELEASE_END_TIME: u32 = 3u;
const FIRST_SNAPSHOT_TIME: u32 = 4u;
const SNAPSHOT_COUNT: u32 = ${e}u;
const GRID_START: u32 = FIRST_SNAPSHOT_TIME + SNAPSHOT_COUNT;
const FRAME_VALIDITY: u32 = GRID_START + 6u;
const RELEASE_TIMES_START: u32 = FRAME_VALIDITY + 1u;
const MINIMUM_NORMAL: f32 = ${r(I)};
`}function U(e,t){return`
${x}
${H(e)}
var<workgroup> planInvalid: atomic<u32>;

fn readTiming(slot: u32) -> f32 {
  let value = timing[timingOffset + slot];
  // The shared float binary search orders negative zero separately. Canonicalize zero.
  return select(value, 0.0, value == 0.0);
}
${t>0?`
const RELEASE_COUNT: u32 = ${t}u;
const PLAN_WORKGROUP_SIZE: u32 = 64u;

fn getReleaseTime(slot: u32, first: f32, last: f32, span: f32) -> f32 {
  if (slot == 0u) { return first; }
  if (slot == RELEASE_COUNT - 1u) { return last; }
  let fraction = f32(slot) / f32(RELEASE_COUNT - 1u);
  return clamp(first + fraction * span, first, last);
}
`:``}
`}function ie(e){return`
  // A single workgroup. Each lane validates one snapshot and its preceding interval.
  if (index < SNAPSHOT_COUNT) {
    let slot = FIRST_SNAPSHOT_TIME + index;
    let timestamp = readTiming(slot);
    frame[frameOffset + slot] = timestamp;
    if (!isFiniteValue(timestamp)) { atomicOr(&planInvalid, 1u); }
    if (index > 0u) {
      let span = timestamp - readTiming(slot - 1u);
      if (!isFiniteValue(span) || span < MINIMUM_NORMAL) { atomicOr(&planInvalid, 1u); }
    }
  }
  if (index == 0u) {
    let startTime = readTiming(START_TIME);
    let endTime = readTiming(END_TIME);
    let timeStep = readTiming(TIME_STEP);
    let releaseEndTime = readTiming(RELEASE_END_TIME);
    if (!isFiniteValue(startTime) || !isFiniteValue(endTime) ||
        !isFiniteValue(timeStep) || timeStep < MINIMUM_NORMAL ||
        startTime > endTime || startTime < readTiming(FIRST_SNAPSHOT_TIME) ||
        endTime > readTiming(GRID_START - 1u)) {
      atomicOr(&planInvalid, 1u);
    }
    frame[frameOffset + START_TIME] = startTime;
    frame[frameOffset + END_TIME] = endTime;
    frame[frameOffset + TIME_STEP] = timeStep;
    frame[frameOffset + RELEASE_END_TIME] = releaseEndTime;
  }
  if (index < 6u) {
    frame[frameOffset + GRID_START + index] = gridParameters[gridParametersOffset + index];
  }
  ${e?`
  let firstRelease = readTiming(START_TIME);
  let lastRelease = readTiming(RELEASE_END_TIME);
  let releaseSpan = lastRelease - firstRelease;
  let releaseSpanValid = isFiniteValue(releaseSpan) && releaseSpan >= MINIMUM_NORMAL &&
    lastRelease <= readTiming(END_TIME);
  let releaseBase = frameOffset + RELEASE_TIMES_START;
  if (releaseSpanValid) {
    // At most MAXIMUM_RELEASE_COUNT / PLAN_WORKGROUP_SIZE (32) slots per lane.
    for (var slot = index; slot < RELEASE_COUNT; slot += PLAN_WORKGROUP_SIZE) {
      frame[releaseBase + slot] = getReleaseTime(slot, firstRelease, lastRelease, releaseSpan);
    }
  } else if (index == 0u) {
    atomicOr(&planInvalid, 1u);
  }
  storageBarrier();
  if (releaseSpanValid) {
    // Check the stored float32 values that all seed traces will actually consume.
    for (var slot = index + 1u; slot < RELEASE_COUNT; slot += PLAN_WORKGROUP_SIZE) {
      if (frame[releaseBase + slot] <= frame[releaseBase + slot - 1u]) {
        atomicOr(&planInvalid, 1u);
      }
    }
  }
  `:``}
  workgroupBarrier();
  if (index == 0u) {
    let isValid = u32(atomicLoad(&planInvalid) == 0u);
    frame[frameOffset + FRAME_VALIDITY] = f32(isValid);
    approximation[approximationOffset] = isValid;
  }
`}function ae(e){let t=e?4:2;return`
  let missing = getNaN();
  let positionBase = positionsOffset + ${t}u * index;
  ${Array.from({length:t},(e,t)=>`positions[positionBase + ${t}u] = missing;`).join(`
  `)}
  let timeBase = timesOffset + 2u * index;
  times[timeBase] = missing;
  times[timeBase + 1u] = missing;
  validity[validityOffset + index] = 0u;
`}function oe(e){let{width:t,height:n,snapshotCount:r,maximumIterations:i,slots:a,ribbon:o,streakline:s}=e,c=j(`field`,t,n).replace(`fieldOffset + 2u`,`fieldOffset + snapshotWordOffset + 2u`);return`
${z}
${s?S:``}
${k}
${H(r)}
${A(`frame`,`f32`,`SnapshotTimes`)}
var<private> snapshotWordOffset: u32;
${c}
const MAXIMUM_ITERATIONS: u32 = ${i}u;
const SLOTS: u32 = ${a}u;
const CELL_COUNT: u32 = ${t*n}u;
const REACHED_END_TIME: u32 = ${R.ReachedEndTime}u;
const OUTSIDE_DOMAIN: u32 = ${R.OutsideDomain}u;
const MISSING_DATA: u32 = ${R.MissingData}u;
const NUMERICAL_FAILURE: u32 = ${R.NumericalFailure}u;
const ITERATION_LIMIT_REACHED: u32 = ${R.IterationLimitReached}u;
const INVALID_PARAMETERS: u32 = ${R.InvalidParameters}u;

struct FlowSample {
  value: vec2<f32>,
  code: u32,
}

struct FlowInterval {
  upperSnapshot: u32,
  anchor: f32,
  boundary: f32,
  duration: f32,
  durationCorrection: f32,
  snapshotSpan: f32,
  anchorOffset: f32,
  endsAtSnapshot: bool,
}

fn readFrame(slot: u32) -> f32 {
  return frame[frameOffset + slot];
}

fn readSnapshotTime(snapshot: u32) -> f32 {
  return readFrame(FIRST_SNAPSHOT_TIME + snapshot);
}

fn getUpperSnapshot(time: f32) -> u32 {
  let key = select(time, 0.0, time == 0.0);
  let upper = upperBoundSnapshotTimes(FIRST_SNAPSHOT_TIME + 1u, GRID_START, key);
  return min(upper - FIRST_SNAPSHOT_TIME, SNAPSHOT_COUNT - 1u);
}

fn getFlowInterval(anchor: f32, upper: u32, endTime: f32) -> FlowInterval {
  let lowerTime = readSnapshotTime(upper - 1u);
  let upperTime = readSnapshotTime(upper);
  let boundary = min(endTime, upperTime);
  let duration = boundary - anchor;
  let correction = getAdditionRoundingError(boundary, -anchor, duration);
  return FlowInterval(upper, anchor, boundary, duration, correction,
    upperTime - lowerTime, anchor - lowerTime, boundary == upperTime);
}

fn getGridOrigin() -> vec2<f32> {
  return vec2<f32>(readFrame(GRID_START + 4u), readFrame(GRID_START + 5u));
}

fn getPixel(position: vec2<f32>) -> vec2<f32> {
  let axisColumn = vec2<f32>(readFrame(GRID_START), readFrame(GRID_START + 1u));
  let axisRow = vec2<f32>(readFrame(GRID_START + 2u), readFrame(GRID_START + 3u));
  return vec2<f32>(dot(axisColumn, position), dot(axisRow, position));
}

fn sampleSnapshot(pixel: vec2<f32>, snapshot: u32) -> FlowSample {
  snapshotWordOffset = 2u * snapshot * CELL_COUNT;
  let result = sampleField(pixel, vec4<f32>(0.0, 0.0, 1.0, 1.0));
  if (result.z == 0.0) { return FlowSample(vec2<f32>(0.0), MISSING_DATA); }
  if (!isFiniteVector(result.xy)) { return FlowSample(vec2<f32>(0.0), NUMERICAL_FAILURE); }
  return FlowSample(result.xy, REACHED_END_TIME);
}

fn sampleVelocity(position: vec2<f32>, interval: FlowInterval, elapsed: f32, atUpper: bool) -> FlowSample {
  let pixel = getPixel(position);
  if (!isFiniteVector(pixel)) { return FlowSample(vec2<f32>(0.0), NUMERICAL_FAILURE); }
  if (any(pixel < vec2<f32>(0.0)) ||
      any(pixel >= vec2<f32>(f32(FIELD_WIDTH), f32(FIELD_HEIGHT)))) {
    return FlowSample(vec2<f32>(0.0), OUTSIDE_DOMAIN);
  }
  let upper = interval.upperSnapshot;
  if (atUpper) { return sampleSnapshot(pixel, upper); }
  if (elapsed == 0.0 && interval.anchorOffset == 0.0) { return sampleSnapshot(pixel, upper - 1u); }
  let lowerSample = sampleSnapshot(pixel, upper - 1u);
  if (lowerSample.code != REACHED_END_TIME) { return lowerSample; }
  let upperSample = sampleSnapshot(pixel, upper);
  if (upperSample.code != REACHED_END_TIME) { return upperSample; }
  let weight = clamp((interval.anchorOffset + elapsed) / interval.snapshotSpan, 0.0, 1.0);
  let blended = lowerSample.value * (1.0 - weight) + upperSample.value * weight;
  if (!isFiniteVector(blended)) { return FlowSample(vec2<f32>(0.0), NUMERICAL_FAILURE); }
  return FlowSample(blended, REACHED_END_TIME);
}

// The GPUParticleAdvection midpoint rule, with the stage velocity sampled at stage time.
fn advanceParticle(
  position: vec2<f32>,
  interval: FlowInterval,
  elapsed: f32,
  step: f32,
  nextElapsed: f32,
  atUpper: bool
) -> FlowSample {
  let first = sampleVelocity(position, interval, elapsed, false);
  if (first.code != REACHED_END_TIME) { return first; }
  let halfStep = 0.5 * step;
  let middle = sampleVelocity(position + halfStep * first.value, interval, elapsed + halfStep, false);
  if (middle.code != REACHED_END_TIME) { return middle; }
  let landing = position + step * middle.value;
  if (!isFiniteVector(landing + getGridOrigin())) { return FlowSample(landing, NUMERICAL_FAILURE); }
  let support = sampleVelocity(landing, interval, nextElapsed, atUpper);
  return FlowSample(landing, support.code);
}

fn writeVertex(row: u32, position: vec2<f32>, partner: vec2<f32>, time: f32, releaseTime: f32) {
  let origin = getGridOrigin();
  let published = position + origin;
  let positionBase = positionsOffset + ${o?4:2}u * row;
  positions[positionBase] = published.x;
  positions[positionBase + 1u] = published.y;
  ${o?`
  let publishedPartner = partner + origin;
  positions[positionBase + 2u] = publishedPartner.x;
  positions[positionBase + 3u] = publishedPartner.y;`:`_ = partner;`}
  let timeBase = timesOffset + 2u * row;
  times[timeBase] = time;
  times[timeBase + 1u] = releaseTime;
  validity[validityOffset + row] = 1u;
}

fn writeDiagnostics(row: u32, code: u32, iterationCount: u32) {
  let word = traceDiagnosticsOffset + 4u * row;
  traceDiagnostics[word] = code;
  traceDiagnostics[word + 1u] = iterationCount;
  traceDiagnostics[word + 2u] = u32(code == ITERATION_LIMIT_REACHED);
  traceDiagnostics[word + 3u] = u32(code == REACHED_END_TIME);
}

${s?`
fn writeLastAcceptedState(row: u32, published: vec2<f32>, time: f32, releaseTime: f32) {
  let word = lastAcceptedStateOffset + 4u * row;
  lastAcceptedState[word] = published.x;
  lastAcceptedState[word + 1u] = published.y;
  lastAcceptedState[word + 2u] = time;
  lastAcceptedState[word + 3u] = releaseTime;
}
`:``}
`}function se(e,t){return`
  ${t?`
  let missing = getNaN();
  writeLastAcceptedState(index, vec2<f32>(missing), missing, missing);
  `:``}
  if (readFrame(FRAME_VALIDITY) == 0.0) {
    writeDiagnostics(index, INVALID_PARAMETERS, 0u);
    return;
  }
  let endTime = readFrame(END_TIME);
  let nominalStep = readFrame(TIME_STEP);
  ${t?`
  let seedIndex = index / SLOTS;
  let releaseSlot = index % SLOTS;
  let releaseTime = readFrame(RELEASE_TIMES_START + releaseSlot);
  `:`
  let seedIndex = index;
  let releaseTime = readFrame(START_TIME);
  let vertexBase = index * SLOTS;
  `}
  let origin = getGridOrigin();
  let seedBase = seedsOffset + 2u * seedIndex;
  var position = vec2<f32>(seeds[seedBase], seeds[seedBase + 1u]) - origin;
  var partner = vec2<f32>(0.0);
  let releaseUpper = getUpperSnapshot(releaseTime);
  var interval = getFlowInterval(releaseTime, releaseUpper, endTime);
  let releaseAtUpper = releaseTime == readSnapshotTime(releaseUpper);
  var code = sampleVelocity(position, interval, 0.0, releaseAtUpper).code;
  ${e?`
  let partnerBase = ribbonSeedsOffset + 2u * seedIndex;
  partner = vec2<f32>(ribbonSeeds[partnerBase], ribbonSeeds[partnerBase + 1u]) - origin;
  if (code == REACHED_END_TIME) {
    code = sampleVelocity(partner, interval, 0.0, releaseAtUpper).code;
  }
  `:``}
  if (code != REACHED_END_TIME) {
    writeDiagnostics(index, code, 0u);
    return;
  }

  var publishedTime = releaseTime;
  var reachedEndTime = releaseTime == endTime;
  var elapsed = 0.0;
  var clockCorrection = 0.0;
  var iterationCount = 0u;
  ${t?``:`writeVertex(vertexBase, position, partner, publishedTime, releaseTime);`}
  // At most MAXIMUM_ITERATIONS steps per invocation, with no work after termination.
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    if (reachedEndTime) { break; }
    // Take a physical step on the interval-local clock. The rounded output timestamp
    // never controls duration, interpolation or completion.
    let remaining = (interval.duration - elapsed) + (interval.durationCorrection - clockCorrection);
    let step = min(nominalStep, remaining);
    if (step < MINIMUM_NORMAL || !isFiniteValue(step)) {
      code = NUMERICAL_FAILURE;
      break;
    }
    let finishesInterval = step == remaining;
    let nextElapsed = elapsed + step;
    let nextCorrection = clockCorrection + getAdditionRoundingError(elapsed, step, nextElapsed);
    let fromElapsed = elapsed + clockCorrection;
    let toElapsed = nextElapsed + nextCorrection;
    let landsAtSnapshot = finishesInterval && interval.endsAtSnapshot;
    let next = advanceParticle(position, interval, fromElapsed, step, toElapsed, landsAtSnapshot);
    if (next.code != REACHED_END_TIME) {
      code = next.code;
      break;
    }
    ${e?`
    let nextPartner = advanceParticle(partner, interval, fromElapsed, step, toElapsed, landsAtSnapshot);
    if (nextPartner.code != REACHED_END_TIME) {
      code = nextPartner.code;
      break;
    }
    partner = nextPartner.value;
    `:``}
    position = next.value;
    iterationCount += 1u;
    if (finishesInterval) {
      publishedTime = interval.boundary;
      reachedEndTime = interval.boundary == endTime;
      if (!reachedEndTime) {
        interval = getFlowInterval(interval.boundary, interval.upperSnapshot + 1u, endTime);
        elapsed = 0.0;
        clockCorrection = 0.0;
      }
    } else {
      elapsed = nextElapsed;
      clockCorrection = nextCorrection;
      publishedTime = min(interval.anchor + toElapsed, interval.boundary);
    }
    ${t?``:`writeVertex(vertexBase + iterationCount, position, partner, publishedTime, releaseTime);`}
  }

  if (code == REACHED_END_TIME && !reachedEndTime) { code = ITERATION_LIMIT_REACHED; }
  ${t?`
  writeLastAcceptedState(index, position + origin, publishedTime, releaseTime);
  if (code == REACHED_END_TIME) { writeVertex(index, position, partner, publishedTime, releaseTime); }
  `:``}
  writeDiagnostics(index, code, iterationCount);
`}function ce(e){return`
${V}
${b}
const RIBBON_SLOTS: u32 = ${e}u;

fn readCrossSection(row: u32) -> vec2<f32> {
  let word = positionsOffset + 4u * row;
  return vec2<f32>(positions[word + 2u] - positions[word], positions[word + 3u] - positions[word + 1u]);
}

fn getCrossSectionScale(crossSection: vec2<f32>) -> f32 {
  let scale = max(abs(crossSection.x), abs(crossSection.y));
  return select(0.0, scale, isFiniteVector(crossSection) && scale >= ${r(I)});
}
`}var le=`
  var width = getNaN();
  var twist = getNaN();
  if (validity[validityOffset + index] != 0u) {
    let crossSection = readCrossSection(index);
    let scale = getCrossSectionScale(crossSection);
    if (all(crossSection == vec2<f32>(0.0))) { width = 0.0; }
    if (scale > 0.0) {
      let direction = crossSection / scale;
      let lengthValue = scale * length(direction);
      if (isFiniteValue(lengthValue)) { width = lengthValue; }
      if (index % RIBBON_SLOTS == 0u) {
        twist = 0.0;
      } else if (validity[validityOffset + index - 1u] != 0u) {
        let previous = readCrossSection(index - 1u);
        let previousScale = getCrossSectionScale(previous);
        if (previousScale > 0.0) {
          let previousDirection = previous / previousScale;
          let cross = previousDirection.x * direction.y - previousDirection.y * direction.x;
          twist = guardedAtan2(cross, dot(previousDirection, direction));
        }
      }
    }
  }
  let word = ribbonGeometryOffset + 2u * index;
  ribbonGeometry[word] = width;
  ribbonGeometry[word + 1u] = twist;
`,ue={encodings:[`float32-relative`],axisKinds:[`irregular`]},de=[`approximation`],W={id:F,contributor:F},fe=class{id;seedCount;slotsPerSeed;estimatedCommandNodeCount;ports;gridParameters;width;height;snapshotCount;maximumIterations;mode;constructor(t){let n=p(t,[`id`,`grid`,`spatialContext`,`temporalContext`,`snapshotCount`,`velocityX`,`velocityY`,`seeds`,`ribbonSeeds`,`mode`,`releaseCount`,`maximumIterations`,`parameters`,`output`]),r=F,{mode:i,snapshotCount:a,maximumIterations:l,parameters:f,seeds:h,ribbonSeeds:g}=n,y=i===`ribbon`,b=i===`streakline`;e(r,i===`pathline`||y||b,`mode must be 'pathline', 'streakline' or 'ribbon'`),s(r,`maximumIterations`,l,0,ee);let x=l+1;b?(e(r,n.releaseCount!==void 0,`releaseCount is required for streakline mode`),s(r,`releaseCount`,n.releaseCount,2,te),x=n.releaseCount):e(r,n.releaseCount===void 0,`releaseCount is only supported in streakline mode`),e(r,n.grid!=null,`grid must supply raster metadata and a six-value affine`);let S=p(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(r,Array.isArray(S.affine),`grid.affine must supply six values`);let C=w(S);O(r,C.coordinateReferenceSystem);let{frame:T}=_(`${r} spatialContext`,n.spatialContext,{coordinateSpaces:[`planar`],metricsByCoordinateSpace:{planar:[`none`,`native`]}});e(r,T?.precision!==`float64-split`&&T?.unit?.degreesPerUnit===void 0,`spatialContext.frame must describe float32 planar linear coordinates`),T?.crs&&(O(`${r} spatialContext.frame`,{authority:T.crs}),pe(T.crs,C.coordinateReferenceSystem));let k=D(r,C),A=T?.anchor===`relative-origin`||T?.precision===`float32-origin-relative`&&T.anchor!==`projection-center`?T?.origin:void 0,j=C.affine[2]-(A?.[0]??0),M=C.affine[5]-(A?.[1]??0);d(r,`grid.affine[2] relative to the frame origin`,j),d(r,`grid.affine[5] relative to the frame origin`,M),this.gridParameters=Float32Array.of(...k,j,M),e(r,n.temporalContext!=null,`temporalContext must declare a float32-relative irregular time axis`),v(`${r} temporalContext`,p(n.temporalContext,[`axis`,`encoding`,`epoch`,`unit`,`timeZone`]),ue),s(r,`snapshotCount`,a,2,64);let N=C.width*C.height*a;o(r,`grid cell count times snapshotCount`,N,ne);let P=q(`velocityX`,n.velocityX,N),I=q(`velocityY`,n.velocityY,N);K(`parameters`,f,`float32`,4+a),c(h,[`float32x2`],W,`seeds`),s(r,`seeds.length`,h.length,1,re);let L=h.length*x;o(r,`seeds.length times slotsPerSeed`,L,re),G(`ribbonSeeds`,g,`ribbon`,y,`float32x2`,h.length),e(r,n.output!=null,`output must supply the caller-owned destinations`);let R=p(n.output,[`positions`,`times`,`validity`,`traceDiagnostics`,`lastAcceptedState`,`ribbonGeometry`,`status`]);e(r,R.status!=null,`output.status must supply approximation`);let z=Object.freeze({...R,status:m(W,R.status,de)});K(`output.positions`,z.positions,y?`float32x4`:`float32x2`,L),K(`output.times`,z.times,`float32x2`,L),K(`output.validity`,z.validity,`uint32`,L),K(`output.traceDiagnostics`,z.traceDiagnostics,`uint32x4`,b?L:h.length),K(`output.status.approximation`,z.status.approximation,`uint32`,1),G(`output.ribbonGeometry`,z.ribbonGeometry,`ribbon`,y,`float32x2`,L),G(`output.lastAcceptedState`,z.lastAcceptedState,`streakline`,b,`float32x4`,L);let B=Object.freeze({seeds:h,ribbonSeeds:g,velocityX:P,velocityY:I,parameters:f,output:z}),V=X(z),H=g?[h,g]:[h],U=[...V,z.traceDiagnostics,...z.lastAcceptedState?[z.lastAcceptedState]:[]];E(r,Y(B),Z(z),[{inputs:[f],outputs:[z.status.approximation]},{inputs:[],outputs:V},{inputs:H,outputs:U},...z.ribbonGeometry?[{inputs:[z.positions,z.validity],outputs:[z.ribbonGeometry]}]:[]]),this.estimatedCommandNodeCount=y?6:5,u(r,this.estimatedCommandNodeCount),this.id=n.id??`flow-pathlines`,this.seedCount=h.length,this.slotsPerSeed=x,this.width=C.width,this.height=C.height,this.snapshotCount=a,this.maximumIterations=l,this.mode=i,this.ports=B}getCommandNodes(e){let{id:r,ports:a,width:o,height:s,snapshotCount:c,maximumIterations:l,slotsPerSeed:u,mode:d}=this,{output:p,seeds:m,ribbonSeeds:h,velocityX:g,velocityY:_,parameters:v}=a,b=F,x=d===`streakline`,C=d===`ribbon`,w=o*s*c,E=x?u:0,D=v.length+6+1+E,O=[...Y(a),...Z(p)];i(b,e,O),T(e,b,O,{field:w*8,frame:D*4,gridParameters:this.gridParameters.byteLength});let k=y(e,`${r}-grid`,this.gridParameters),A=f(e,`${r}-frame`,`float32`,D),j=f(e,`${r}-field`,`float32x2`,w),M=[t(`positions`,p.positions,`read_write`),t(`times`,p.times,`read_write`),t(`validity`,p.validity,`read_write`)],N=this.seedCount*u;return[...k.nodes,n(e,{id:`${r}-prepare-plan`,operation:b,bindings:[t(`gridParameters`,k.parameters),t(`timing`,v),t(`frame`,A,`read_write`),t(`approximation`,p.status.approximation,`read_write`)],invocationCount:64,workgroupSize:64,guardIndex:!1,declarations:U(c,E),body:ie(x)}),n(e,{id:`${r}-prepare-velocity`,operation:b,bindings:[t(`velocityX`,g.storage.values),t(`velocityY`,_.storage.values),...g.validity?[t(`validityX`,g.validity)]:[],..._.validity?[t(`validityY`,_.validity)]:[],t(`field`,j,`read_write`)],invocationCount:w,declarations:V,body:B(J(g),J(_))}),n(e,{id:`${r}-clear-history`,operation:b,bindings:M,invocationCount:N,declarations:S,body:ae(C)}),n(e,{id:`${r}-trace`,operation:b,variant:d,bindings:[t(`seeds`,m),...h?[t(`ribbonSeeds`,h)]:[],t(`frame`,A),t(`field`,j),...M,...p.lastAcceptedState?[t(`lastAcceptedState`,p.lastAcceptedState,`read_write`)]:[],t(`traceDiagnostics`,p.traceDiagnostics,`read_write`)],invocationCount:x?N:this.seedCount,declarations:oe({width:o,height:s,snapshotCount:c,maximumIterations:l,slots:u,ribbon:C,streakline:x}),body:se(C,x)}),...p.ribbonGeometry?[n(e,{id:`${r}-measure-ribbon`,operation:b,bindings:[t(`positions`,p.positions),t(`validity`,p.validity),t(`ribbonGeometry`,p.ribbonGeometry,`read_write`)],invocationCount:N,declarations:ce(u),body:le})]:[]]}};function pe(t,n){if(!n)return;let{authority:r,projectionJson:i,wellKnownText:a}=n,o=i?.id,s=o&&typeof o==`object`&&`authority`in o&&typeof o.authority==`string`&&`code`in o&&(typeof o.code==`string`||typeof o.code==`number`)?`${o.authority}:${o.code}`:void 0,c=a===void 0?void 0:g(a).root.values.find(e=>e.type===`node`&&(e.keyword===`ID`||e.keyword===`AUTHORITY`)),[l,u]=c?.type===`node`?c.values:[],d=l?.type===`string`&&(u?.type===`number`||u?.type===`string`)?`${l.value}:${u.value}`:void 0,f=h(t),p=[r,s,d].find(e=>e&&h(e)!==f);e(F,p===void 0,`grid.coordinateReferenceSystem (${p}) must match spatialContext.frame.crs (${t})`)}function G(t,n,r,i,a,o){let s=`${t} is required in ${r} mode and only supported there`;i?(e(F,n!=null,s),K(t,n,a,o)):e(F,n===void 0,s)}function K(e,t,n,r){c(t,[n],W,e),a(F,e,t,r)}function q(t,n,r){let i=F;e(i,n!=null,`${t} must be a float32 buffer band`);let a=p(n,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);e(i,a.storage!=null,`${t} must be a float32 buffer band`);let o=p(a.storage,[`kind`,`values`]);return e(i,a.format===`float32`&&o.kind===`buffer`,`${t} must be a float32 buffer band`),e(i,typeof a.id==`string`&&a.id.length>0,`${t}.id must be a nonempty string`),K(`${t}.storage.values`,o.values,`float32`,r),a.validity!==void 0&&K(`${t}.validity`,a.validity,`uint32`,r),a.scale!==void 0&&d(i,`${t}.scale`,a.scale),a.offset!==void 0&&d(i,`${t}.offset`,a.offset),a.noDataValue!==void 0&&!Number.isNaN(a.noDataValue)&&d(i,`${t}.noDataValue`,a.noDataValue),Object.freeze({...a,storage:o})}function J(e){return{hasValidity:!!e.validity,scale:e.scale??1,offset:e.offset??0,noDataValue:e.noDataValue}}function Y(e){return[e.seeds,...e.ribbonSeeds?[e.ribbonSeeds]:[],...C(e.velocityX),...C(e.velocityY),e.parameters]}function X(e){return[e.positions,e.times,e.validity]}function Z(e){return[...X(e),e.traceDiagnostics,e.status.approximation,...e.lastAcceptedState?[e.lastAcceptedState]:[],...e.ribbonGeometry?[e.ribbonGeometry]:[]]}var Q=[`pathline`,`streakline`,`ribbon`],$=[0,1,3],me=[.45,1.55,.85],he=[.07,0,-.06],ge=[-1,-.5,0,.5,1],_e=32,ve=24;function ye(e){return[.5*e+.27*Math.min(e,1),.5]}var be=M({parameters:P,rebuildOn:[`mode`],buildCache:Q.length,caption:`Move the release point through a synthetic vortex whose speed and drift vary over time.`,createInputs:({world:e})=>{let t=Math.max(16,Math.round(32*e.width)),n={width:t,height:32,affine:[e.width/t,0,0,0,-1/32,1],pixelInterpretation:`area`},r=t*32,i=new Float32Array(r*$.length),a=new Float32Array(i.length),o=new Float32Array(r);for(let s=0;s<r;s++){let c=(s%t+.5)*n.affine[0]-e.width/2,l=.5+(Math.floor(s/t)+.5)*n.affine[4];for(let[e,t]of me.entries()){let n=e*r+s;i[n]=-t*l+he[e],a[n]=t*c,e===1&&(o[s]=Math.hypot(i[n],a[n]))}}return{grid:n,velocityX:i,velocityY:a,speed:o,releaseHalfWidth:.14*Math.min(e.width,1),release:ye(e.width)}},build(e,t,r){let i=Q[r.mode],a=i===`ribbon`,o=i===`streakline`,s=o?ve:33,c=ge.length,l=c*s,u=e.allocate(`seeds`,`float32x2`,c),d=a?e.allocate(`ribbon-seeds`,`float32x2`,c):null,f=e.allocate(`timing`,`float32`,4+$.length),p=e.allocate(`positions`,a?`float32x4`:`float32x2`,l),m=e.allocate(`validity`,`uint32`,l),h=e.allocate(`approximation`,`uint32`,1),g=(t,n)=>({id:t,format:`float32`,storage:{kind:`buffer`,values:e.upload(t,`float32`,n).view}});e.graph.add(new fe({grid:t.grid,mode:i,maximumIterations:_e,releaseCount:o?ve:void 0,temporalContext:{axis:{kind:`irregular`},encoding:`float32-relative`,epoch:0n,unit:`second`},snapshotCount:$.length,parameters:f.view,seeds:u.view,ribbonSeeds:d?.view,velocityX:g(`velocity-x`,t.velocityX),velocityY:g(`velocity-y`,t.velocityY),output:{positions:p.view,times:e.allocate(`times`,`float32x2`,l).view,validity:m.view,traceDiagnostics:e.allocate(`trace-diagnostics`,`uint32x4`,o?l:c).view,lastAcceptedState:o?e.allocate(`last-accepted-state`,`float32x4`,l).view:void 0,ribbonGeometry:a?e.allocate(`ribbon-geometry`,`float32x2`,l).view:void 0,status:{approximation:h.view}}}));let _=e.upload(`snapshot-speed`,`float32`,t.speed),v=e.allocate(`segments`,`float32x4`,l*(a?3:1));return e.graph.add({getCommandNodes:e=>[n(e,{id:`draw-flow-pathlines`,operation:`draw-flow-pathlines`,bindings:[{name:`positions`,view:p.view,type:`f32`,access:`read`},{name:`validity`,view:m.view,type:`u32`,access:`read`},{name:`segments`,view:v.view,type:`f32`,access:`read_write`}],invocationCount:v.length,body:`
  let vertex = index % ${l}u;
  let segmentKind = index / ${l}u;
  let nextVertex = select(vertex + 1u, vertex, segmentKind == 2u);
  let firstComponent = positionsOffset + vertex * ${a?4:2}u + select(0u, 2u, segmentKind == 1u);
  let secondComponent = positionsOffset + nextVertex * ${a?4:2}u + select(0u, 2u, segmentKind != 0u);
  var line = vec4f(-10.0);
  if ((segmentKind == 2u || vertex % ${s}u != ${s-1}u) &&
      validity[validityOffset + vertex] != 0u && validity[validityOffset + nextVertex] != 0u) {
    line = vec4f(positions[firstComponent], positions[firstComponent + 1u],
                 positions[secondComponent], positions[secondComponent + 1u]);
  }
  let outputBase = segmentsOffset + index * 4u;
  segments[outputBase] = line.x;
  segments[outputBase + 1u] = line.y;
  segments[outputBase + 2u] = line.z;
  segments[outputBase + 3u] = line.w;`})]}),{outputs:{speed:_,seeds:u,segments:v},update:e=>{let[n,r]=t.release,{releaseHalfWidth:i}=t,a=ge.map(e=>n+e*i);u.write(Float32Array.from(a.flatMap(e=>[e,r]))),d?.write(Float32Array.from(a.flatMap(e=>[e+i/4,r]))),f.write(L({snapshotTimes:$,startTime:e.startTime,endTime:e.endTime,timeStep:.12}))}}},interaction:{kind:`place`,hint:`move the release`,rest:({world:e,toUnit:t})=>t(ye(e.width)),resolve(e,{inputs:t,world:n,values:r}){let i=t.releaseHalfWidth+t.grid.affine[0]/2,a=N(e.x,i,n.width-i-t.releaseHalfWidth/4),o=N(e.y,.12,.88),s=Math.abs(t.release[0]-a)+Math.abs(t.release[1]-o)>1e-6;return s&&(t.release=[a,o]),{rerun:s,glyphs:[{shape:`crosshair`,at:t.release}],readout:`${Q[r.mode]} · seeds (${(a/n.width).toFixed(2)}, ${o.toFixed(2)})`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.speed,columns:e.grid.width,rows:e.grid.height,smoothing:!0,range:[0,1.4],alpha:.6},{layer:`dots`,context:!0,positions:t.seeds,radius:3},{layer:`lines`,segments:t.segments,radius:2.2,color:[.05,.68,.71,.95]}]});export{be as default};