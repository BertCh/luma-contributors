import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,M as n,N as r,O as i,_ as a,j as o,v as s,w as c,x as l,y as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{d,g as f,n as p}from"./construction-snapshot-DoJVhTks.js";import{a as m,i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{l as g,p as _}from"./wgsl-common-BKrfDSni.js";import{t as v}from"./gpu-sort-DJW-ayr2.js";import{S as y,d as b,s as x,t as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as C}from"./cpu-equilibrated-solve-BLCX9fK7.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{n as E,o as D,r as O}from"./text-fVlFSh6m.js";import{H as k}from"./entry-preview-BpX85BBF.js";var A=`skyline-camera-pose`,j=2**24,M=4294967295,N=1e-12,P=1e-6,F=2**16,I={yawStart:0,yawStep:1,pitchStart:2,pitchStep:3,rollStart:4,rollStep:5,fieldOfViewStart:6,fieldOfViewStep:7,imageHeight:8,truncation:9,minimumOverlap:10,firstAzimuthIndex:11};function L(e,t){for(let n of[`yawCount`,`pitchCount`,`rollCount`,`fieldOfViewCount`])a(e,`grid.${n}`,t?.[n],1,j);let n=t.yawCount*t.pitchCount*t.rollCount*t.fieldOfViewCount;return i(e,`grid cell count`,n,M),n}function R(t,n,r,i,a,o,s,c){let l=n[r],u=n[r+1],d=Math.fround((a-1)*u),f=Math.fround(l+d);e(t,Number.isFinite(l)&&l>=o&&(c?l<s:l<=s)&&Number.isFinite(u)&&(a===1?u===0:u>0)&&(c?d<360:f<=s),`${i} must have a start in ${c?`[0, 360)`:`[${o}, ${s}]`}, a zero step for one sample or a positive step for multiple samples, and ${c?`a span below 360 degrees`:`an end at most ${s} degrees`}`)}function z(t,n,r){e(t,r?.length===12,`parameters must have 12 float32 rows`);let i=I;R(t,r,i.yawStart,`yaw`,n.yawCount,0,360,!0),R(t,r,i.pitchStart,`pitch`,n.pitchCount,-89,89,!1),R(t,r,i.rollStart,`roll`,n.rollCount,-180,180,!1),R(t,r,i.fieldOfViewStart,`horizontalFieldOfView`,n.fieldOfViewCount,1,179,!1),a(t,`imageHeight`,r[i.imageHeight],1,j);let o=r[i.truncation];l(t,`truncationPixels`,o,0,j),e(t,o>0,`truncationPixels must be in (0, ${j}]`);let s=r[i.minimumOverlap];l(t,`minimumOverlap`,s,0,1),e(t,s>0,`minimumOverlap must be in (0, 1]`)}function ee(e,t,n){let r=A;L(r,e),a(r,`imageHeight`,t.imageHeight,1,j),n!==void 0&&a(r,`azimuthCount`,n,2,j);let i=t.firstAzimuthIndex??0;a(r,`firstAzimuthIndex`,i,0,(n??1)-1);let o=new Float32Array([t.yaw?.start,t.yaw?.step,t.pitch?.start,t.pitch?.step,t.roll?.start,t.roll?.step,t.horizontalFieldOfView?.start,t.horizontalFieldOfView?.step,t.imageHeight,t.truncationPixels??4,t.minimumOverlap??.5,i]);return z(r,e,o),o}function B(e,t,n){let r=n%e.yawCount,i=Math.floor(n/e.yawCount)%e.pitchCount,a=Math.floor(n/(e.yawCount*e.pitchCount))%e.rollCount,o=Math.floor(n/(e.yawCount*e.pitchCount*e.rollCount)),s=I,c=(e,n)=>Math.fround(t[e]+Math.fround(n*t[e+1]));return{yaw:t[s.yawStart]+Math.fround(r*t[s.yawStep]),pitch:c(s.pitchStart,i),roll:c(s.rollStart,a),horizontalFieldOfView:c(s.fieldOfViewStart,o)}}function V(e,t,n){a(e,`azimuthCount`,t,2,j),a(e,`horizonAngles length`,n,2,t)}var H=I,U=`
var<workgroup> partial: array<vec3f, 64>;

fn writePartial(row: u32, value: vec3f) {
  let base = partialOutputOffset + row * 3u;
  partialOutput[base] = value.x;
  partialOutput[base + 1u] = value.y;
  partialOutput[base + 2u] = value.z;
}

fn reducePartial(lane: u32, value: vec3f) {
  partial[lane] = value;
  workgroupBarrier();
  for (var span = 32u; span > 0u; span /= 2u) {
    if (lane < span) {
      partial[lane] += partial[lane + span];
    }
    workgroupBarrier();
  }
}
`;function te(e){return`
${U}
${_}
${g}

override COLUMN_COUNT: u32;
override TILE_COUNT: u32;
override YAW_COUNT: u32;
override PITCH_COUNT: u32;
override ROLL_COUNT: u32;
override FIELD_OF_VIEW_COUNT: u32;
override AZIMUTH_COUNT: u32;
override BIN_COUNT: u32;

const RADIANS_PER_DEGREE: f32 = 0.017453292519943295;

var<workgroup> camera: Camera;

struct Camera {
  yawBin: i32,
  yawFraction: f32,
  firstAzimuthIndex: i32,
  pitchSine: f32,
  pitchCosine: f32,
  rollSine: f32,
  rollCosine: f32,
  inverseFocalLength: f32,
  halfHeight: f32,
  truncation: f32,
  ${e?`precisePitchSine: vec2f,
  precisePitchCosine: vec2f,
  preciseRollSine: vec2f,
  preciseRollCosine: vec2f,
  preciseInverseFocalLength: vec2f,
  preciseBinRadians: vec2f,`:``}
  valid: bool
}

fn validAxis(slot: u32, count: u32, minimum: f32, maximum: f32, circular: bool) -> bool {
  let start = settings[settingsOffset + slot];
  let step = settings[settingsOffset + slot + 1u];
  let span = f32(count - 1u) * step;
  let end = start + span;
  return isFiniteValue(start) && isFiniteValue(step) && start >= minimum &&
    select(start <= maximum, start < maximum, circular) &&
    select(step > 0.0, step == 0.0, count == 1u) &&
    select(end <= maximum, span < 360.0, circular);
}


// Keep the whole-degree product exact in integer arithmetic. The largest remainder
// product is 359 * 359. Split start and displacement before adding either bin phase.
fn splitYawBins(degrees: f32) -> vec2f {
  let whole = u32(floor(degrees));
  let remainder = whole * (AZIMUTH_COUNT % 360u);
  let base = whole * (AZIMUTH_COUNT / 360u) + remainder / 360u;
  ${e?`
  let numerator = sum_fp64(vec2f(f32(remainder % 360u), 0.0),
    mul_fp64(vec2f(fract(degrees), 0.0), vec2f(f32(AZIMUTH_COUNT), 0.0)));
  let offset = div_fp64(numerator, vec2f(360.0, 0.0));
  let wholeOffset = floor(offset.x);
  let phase = (offset.x - wholeOffset) + offset.y;
  let carry = floor(phase);
  return vec2f(f32(base) + wholeOffset + carry, phase - carry);
  `:`
  let offset = f32(remainder % 360u) / 360.0 +
    fract(degrees) * (f32(AZIMUTH_COUNT) / 360.0);
  return vec2f(f32(base) + floor(offset), fract(offset));`}
}

fn cameraForCell(cell: u32) -> Camera {
  let yawStart = ${H.yawStart}u;
  let pitchStart = ${H.pitchStart}u;
  let rollStart = ${H.rollStart}u;
  let fieldOfViewStart = ${H.fieldOfViewStart}u;
  let height = settings[settingsOffset + ${H.imageHeight}u];
  let truncation = settings[settingsOffset + ${H.truncation}u];
  let overlap = settings[settingsOffset + ${H.minimumOverlap}u];
  let firstAzimuthIndex = settings[settingsOffset + ${H.firstAzimuthIndex}u];
  var result: Camera;
  result.valid = validAxis(yawStart, YAW_COUNT, 0.0, 360.0, true) &&
    validAxis(pitchStart, PITCH_COUNT, -89.0, 89.0, false) &&
    validAxis(rollStart, ROLL_COUNT, -180.0, 180.0, false) &&
    validAxis(fieldOfViewStart, FIELD_OF_VIEW_COUNT, 1.0,
      179.0, false) &&
    isFiniteValue(height) && height >= 1.0 && height <= ${j}.0 &&
    floor(height) == height && isFiniteValue(truncation) && truncation > 0.0 &&
    truncation <= ${j}.0 && isFiniteValue(overlap) && overlap > 0.0 && overlap <= 1.0;
  result.valid = result.valid && isFiniteValue(firstAzimuthIndex) && firstAzimuthIndex >= 0.0 &&
    firstAzimuthIndex < f32(AZIMUTH_COUNT) && floor(firstAzimuthIndex) == firstAzimuthIndex;
  if (!result.valid) { return result; }
  result.firstAzimuthIndex = i32(firstAzimuthIndex);
  let yawIndex = cell % YAW_COUNT;
  let pitchIndex = (cell / YAW_COUNT) % PITCH_COUNT;
  let rollIndex = (cell / YAW_COUNT / PITCH_COUNT) % ROLL_COUNT;
  let fieldOfViewIndex = cell / YAW_COUNT / PITCH_COUNT / ROLL_COUNT;
  let yawOrigin = splitYawBins(settings[settingsOffset + yawStart]);
  let yawDisplacement = splitYawBins(f32(yawIndex) * settings[settingsOffset + yawStart + 1u]);
  let pitch = settings[settingsOffset + pitchStart] + f32(pitchIndex) * settings[settingsOffset + pitchStart + 1u];
  let roll = settings[settingsOffset + rollStart] + f32(rollIndex) * settings[settingsOffset + rollStart + 1u];
  let fieldOfView = settings[settingsOffset + fieldOfViewStart] +
    f32(fieldOfViewIndex) * settings[settingsOffset + fieldOfViewStart + 1u];
  let yawPhase = yawOrigin.y + yawDisplacement.y;
  result.yawBin = (i32(yawOrigin.x) + i32(yawDisplacement.x) + i32(yawPhase)) % i32(AZIMUTH_COUNT);
  result.yawFraction = fract(yawPhase);
  ${e?`
  let pitchBasis = fp64_sincos(radians_fp64(vec2f(pitch, 0.0)));
  let rollBasis = fp64_sincos(radians_fp64(vec2f(roll, 0.0)));
  result.preciseBinRadians = div_fp64(radians_fp64(vec2f(360.0, 0.0)), vec2f(f32(AZIMUTH_COUNT), 0.0));
  result.precisePitchSine = pitchBasis.sine;
  result.precisePitchCosine = pitchBasis.cosine;
  result.preciseRollSine = rollBasis.sine;
  result.preciseRollCosine = rollBasis.cosine;
  result.preciseInverseFocalLength = div_fp64(tan_fp64(radians_fp64(vec2f(fieldOfView * 0.5, 0.0))),
    vec2f(f32(COLUMN_COUNT) * 0.5, 0.0));
  result.pitchSine = pitchBasis.sine.x;
  result.pitchCosine = pitchBasis.cosine.x;
  result.rollSine = rollBasis.sine.x;
  result.rollCosine = rollBasis.cosine.x;
  result.inverseFocalLength = result.preciseInverseFocalLength.x;
  `:`
  result.pitchSine = sin(pitch * RADIANS_PER_DEGREE);
  result.pitchCosine = cos(pitch * RADIANS_PER_DEGREE);
  result.rollSine = sin(roll * RADIANS_PER_DEGREE);
  result.rollCosine = cos(roll * RADIANS_PER_DEGREE);
  result.inverseFocalLength = tan(fieldOfView * (0.5 * RADIANS_PER_DEGREE)) * (2.0 / f32(COLUMN_COUNT));`}
  result.halfHeight = 0.5 * height;
  result.truncation = truncation;
  return result;
}

fn binsPerRadian() -> f32 {
  return f32(AZIMUTH_COUNT) / 6.283185307179586;
}

fn horizonAngle(index: i32) -> f32 {
  let count = i32(AZIMUTH_COUNT);
  let offset = u32((index % count + count) % count);
  if (offset >= BIN_COUNT) { return 90.0; }
  let angle = horizon[horizonOffset + offset];
  // PointHorizonProfile writes -90 degrees when no DEM sample exists.
  if (!isFiniteValue(angle) || abs(angle) >= 90.0) { return 90.0; }
  return angle;
}

struct ColumnRay {
  direction: vec3f, // right, down, forward
  rowDerivative: vec3f,
  along: f32,
  across: f32,
}

fn phaseAtStep(ray: ColumnRay, fraction: f32, rowStep: f32) -> f32 {
  return fraction + guardedAtan2(ray.across * rowStep, 1.0 + ray.along * rowStep) * binsPerRadian();
}

fn crossingGap(ray: ColumnRay, fraction: f32, segment: i32, angles: vec2f, rowStep: f32) -> f32 {
  let direction = ray.direction + ray.rowDerivative * rowStep;
  let elevation = guardedAtan2(-direction.y, length(direction.xz));
  let phase = clamp(phaseAtStep(ray, fraction, rowStep) - f32(segment), 0.0, 1.0);
  return elevation - mix(angles.x, angles.y, phase) * RADIANS_PER_DEGREE;
}

// Only visit a bounded neighborhood. A valid crossing brackets sky above and terrain below
// on a supplied DEM segment. Otherwise the column pays the cutoff.
fn searchCrossing(ray: ColumnRay, lower: i32, fraction: f32, firstAngles: vec2f, gap: f32) -> f32 {
  let direction = sign(gap);
  let binStep = i32(sign(direction * ray.across));
  if (binStep == 0) { return camera.truncation; }
  let stepPerPixel = direction * camera.inverseFocalLength;
  var angles = firstAngles;
  var startDistance = 0.0;
  var startGap = abs(gap);
  for (var visit = 0; visit < 16; visit++) {
    let segment = visit * binStep;
    let boundary = segment + select(0, 1, binStep > 0);
    let delta = (f32(boundary) - fraction) / binsPerRadian();
    let sine = sin(delta);
    let denominator = stepPerPixel * (ray.across * cos(delta) - ray.along * sine);
    var boundaryDistance = -1.0;
    if (denominator != 0.0) { boundaryDistance = sine / denominator; }
    let reachesBoundary = abs(delta) < 3.141592653589793 &&
      boundaryDistance >= startDistance && boundaryDistance < camera.truncation;
    let endDistance = select(camera.truncation, boundaryDistance, reachesBoundary);
    let endGap = direction * crossingGap(ray, fraction, segment, angles, stepPerPixel * endDistance);
    if (endGap <= 0.0) {
      var near = startDistance;
      var far = endDistance;
      var farGap = endGap;
      for (var stepIndex = 0; stepIndex < 10; stepIndex++) {
        let middle = (near + far) * 0.5;
        let middleGap = direction * crossingGap(ray, fraction, segment, angles, stepPerPixel * middle);
        if (middleGap > 0.0) {
          near = middle;
          startGap = middleGap;
        } else {
          far = middle;
          farGap = middleGap;
        }
      }
      if (startGap == 0.0) { return near; }
      return near + (far - near) * startGap / (startGap - farGap);
    }
    if (!reachesBoundary) { break; }
    let next = lower + segment + binStep;
    angles = vec2f(horizonAngle(next), horizonAngle(next + 1));
    if (any(angles == vec2f(90.0))) { break; }
    startDistance = endDistance;
    startGap = endGap;
  }
  return camera.truncation;
}

fn columnPartial(column: u32) -> vec3f {
  if (!camera.valid || column >= COLUMN_COUNT) { return vec3f(0.0); }
  let row = skyline[skylineOffset + column];
  if (!isFiniteValue(row) || row < 0.0 || row >= 2.0 * camera.halfHeight) { return vec3f(0.0); }
  let columnOffset = 0.5 * f32(i32(column) * 2 + 1 - i32(COLUMN_COUNT));
  ${e?`
  let horizontal = mul_fp64(vec2f(columnOffset, 0.0), camera.preciseInverseFocalLength);
  let vertical = mul_fp64(sub_fp64(vec2f(row, 0.0), vec2f(camera.halfHeight, 0.0)),
    camera.preciseInverseFocalLength);
  let preciseRight = sub_fp64(mul_fp64(camera.preciseRollCosine, horizontal),
    mul_fp64(camera.preciseRollSine, vertical));
  let preciseDown = sum_fp64(mul_fp64(camera.preciseRollSine, horizontal),
    mul_fp64(camera.preciseRollCosine, vertical));
  let preciseForward = sum_fp64(mul_fp64(camera.precisePitchSine, preciseDown), camera.precisePitchCosine);
  let levelRight = preciseRight.x;
  let rayDown = sub_fp64(mul_fp64(camera.precisePitchCosine, preciseDown), camera.precisePitchSine).x;
  let rayForward = preciseForward.x;
  `:`
  let horizontal = columnOffset * camera.inverseFocalLength;
  let vertical = (row - camera.halfHeight) * camera.inverseFocalLength;
  let levelRight = camera.rollCosine * horizontal - camera.rollSine * vertical;
  let levelDown = camera.rollSine * horizontal + camera.rollCosine * vertical;
  let rayDown = camera.pitchCosine * levelDown - camera.pitchSine;
  let rayForward = camera.pitchSine * levelDown + camera.pitchCosine;`}
  let horizontalLengthSquared = levelRight * levelRight + rayForward * rayForward;
  let missing = vec3f(camera.truncation, 1.0, 0.0);
  if (horizontalLengthSquared <= ${N}) { return missing; }

  let relativeBin = guardedAtan2(levelRight, rayForward) * binsPerRadian();
  ${e?`
  // The coarse angle only picks a nearby bin. Recover the fractional displacement
  // from the small angle between its direction and the original high/low ray.
  let nearbyBin = round(relativeBin);
  let binRadians = mul_fp64(camera.preciseBinRadians, vec2f(nearbyBin, 0.0));
  let direction = fp64_sincos(binRadians);
  let cross = sub_fp64(mul_fp64(preciseRight, direction.cosine), mul_fp64(preciseForward, direction.sine));
  let along = sum_fp64(mul_fp64(preciseRight, direction.sine), mul_fp64(preciseForward, direction.cosine));
  let tangent = cross.x / along.x;
  // The cubic small-angle atan approximation preserves the local phase even if the
  // coarse atan2 picked a bin several samples away.
  let localAngle = tangent * (1.0 - tangent * tangent / 3.0);
  let phase = camera.yawFraction + localAngle * binsPerRadian();
  let wholeBin = i32(nearbyBin) + i32(floor(phase));
  `:`
  let phase = camera.yawFraction + fract(relativeBin);
  let wholeBin = i32(floor(relativeBin)) + i32(phase);`}
  var lower = camera.yawBin + wholeBin - camera.firstAzimuthIndex;
  var fraction = fract(phase);
  var angles = vec2f(horizonAngle(lower), horizonAngle(lower + 1));
  if (fraction == 0.0 && angles.x != 90.0 && angles.y == 90.0) {
    lower -= 1;
    fraction = 1.0;
    angles = vec2f(horizonAngle(lower), angles.x);
  }
  if (any(angles == vec2f(90.0))) { return missing; }
  let horizonElevation = mix(angles.x, angles.y, fraction) * RADIANS_PER_DEGREE;
  let horizontalLength = sqrt(horizontalLengthSquared);
  let elevation = guardedAtan2(-rayDown, horizontalLength);
  let rightPerRow = -camera.rollSine;
  let downPerRow = camera.pitchCosine * camera.rollCosine;
  let forwardPerRow = camera.pitchSine * camera.rollCosine;
  let horizontalPerRow = (levelRight * rightPerRow + rayForward * forwardPerRow) / horizontalLength;
  let elevationPerRow = (rayDown * horizontalPerRow - horizontalLength * downPerRow) /
    (horizontalLengthSquared + rayDown * rayDown);
  let azimuthPerRow = (rayForward * rightPerRow - levelRight * forwardPerRow) /
    horizontalLengthSquared;
  let sensitivity = elevationPerRow - (angles.y - angles.x) * RADIANS_PER_DEGREE *
    binsPerRadian() * azimuthPerRow;
  if (sensitivity >= -${P}) { return missing; }

  let gap = elevation - horizonElevation;
  let normalizedStep = gap / -sensitivity;
  let ray = ColumnRay(vec3f(levelRight, rayDown, rayForward),
    vec3f(rightPerRow, downPerRow, forwardPerRow), horizontalPerRow / horizontalLength, azimuthPerRow);
  let predictedPhase = phaseAtStep(ray, fraction, normalizedStep);
  var pixelResidual = abs(normalizedStep) / camera.inverseFocalLength;
  if (predictedPhase < 0.0 || predictedPhase > 1.0) {
    pixelResidual = searchCrossing(ray, lower, fraction, angles, gap);
  }
  return vec3f(min(pixelResidual, camera.truncation), 1.0, 1.0);
}
`}var ne=`
  if (workgroupIndex >= INVOCATION_COUNT / 64u) { return; }
  let cell = workgroupIndex / TILE_COUNT;
  let tile = workgroupIndex % TILE_COUNT;
  if (localInvocationIndex == 0u) { camera = cameraForCell(cell); }
  workgroupBarrier();
  let column = tile * 64u + localInvocationIndex;
  reducePartial(localInvocationIndex, columnPartial(column));
  if (localInvocationIndex == 0u) { writePartial(workgroupIndex, partial[0]); }
`,re=`
${U}
override INPUT_TILE_COUNT: u32;
override OUTPUT_TILE_COUNT: u32;
`,W=`
  if (workgroupIndex >= INVOCATION_COUNT / 64u) { return; }
  let cell = workgroupIndex / OUTPUT_TILE_COUNT;
  let tile = (workgroupIndex % OUTPUT_TILE_COUNT) * 64u + localInvocationIndex;
  var value = vec3f(0.0);
  if (tile < INPUT_TILE_COUNT) {
    let base = partialInputOffset + (cell * INPUT_TILE_COUNT + tile) * 3u;
    value = vec3f(partialInput[base], partialInput[base + 1u], partialInput[base + 2u]);
  }
  reducePartial(localInvocationIndex, value);
  if (localInvocationIndex == 0u) { writePartial(workgroupIndex, partial[0]); }
`,ie=`
override YAW_COUNT: u32;

// Multiply two 24-bit significands with 12-bit limbs and compare against the exact
// ceiling of observed * overlap. The counts themselves are exact float32 integers.
fn meetsSkylineOverlap(observed: u32, matched: u32, overlap: f32) -> bool {
  if (overlap == 1.0) { return matched == observed; }
  if (overlap <= 0.0000002384185791015625) { return true; } // Four matches suffice at 2^24 columns.
  let bits = bitcast<u32>(overlap);
  let shift = 150u - (bits >> 23u);
  let mantissa = (bits & 0x7fffffu) | 0x800000u;
  let low = (observed & 0xfffu) * (mantissa & 0xfffu);
  let middle = (observed >> 12u) * (mantissa & 0xfffu) +
    (observed & 0xfffu) * (mantissa >> 12u) + (low >> 12u);
  let high = (observed >> 12u) * (mantissa >> 12u) + (middle >> 12u);
  let floorProduct = high >> (shift - 24u);
  let hasRemainder = ((high & ((1u << (shift - 24u)) - 1u)) |
    (middle & 0xfffu) | (low & 0xfffu)) != 0u;
  return matched >= floorProduct + u32(hasRemainder);
}
`;function ae(e){return`
  let base = partialInputOffset + index * 3u;
  let observed = partialInput[base + 1u];
  let matched = partialInput[base + 2u];
  let overlap = settings[settingsOffset + ${H.minimumOverlap}u];
  var key = 0xffffffffu;
  if (matched >= 4.0 && meetsSkylineOverlap(u32(observed), u32(matched), overlap)) {
    let cost = partialInput[base] / observed;
    key = bitcast<u32>(cost);
    atomicMin(&yawKeys[yawKeysOffset + index % YAW_COUNT], key);
  }
  rankKeys[rankKeysOffset + index] = key;
  rankValues[rankValuesOffset + index] = index;
  ${e?`scores[scoresOffset + index] = bitcast<f32>(select(key, 0x7fc00000u, key == 0xffffffffu));`:``}
`}var oe=`
override CAPACITY: u32;
`,se=`
  let valid = sortedKeys[sortedKeysOffset + index] != 0xffffffffu;
  if (valid && index < CAPACITY) {
    candidates[candidatesOffset + index] = sortedValues[sortedValuesOffset + index];
  }
  // Exactly one writer: the first invalid rank, or the last requested rank if all are valid.
  var boundary = valid && index + 1u == INVOCATION_COUNT;
  if (!valid) {
    boundary = index == 0u;
    if (index != 0u) { boundary = sortedKeys[sortedKeysOffset + index - 1u] != 0xffffffffu; }
  }
  if (boundary) {
    let required = index + select(0u, 1u, valid);
    requiredCount[requiredCountOffset] = required;
    count[countOffset] = min(required, CAPACITY);
    overflow[overflowOffset] = select(0u, 1u, required > CAPACITY);
  }
`;function ce(e,t,n,r,i){let{grid:a,output:o}=n,s=A,c=d(e,`${t}-yaw-keys`,`uint32`,a.yawCount),l=d(e,`${t}-rank-keys`,`uint32`,r),u=d(e,`${t}-rank-values`,`uint32`,r),f=d(e,`${t}-sorted-keys`,`uint32`,r),p=d(e,`${t}-sorted-values`,`uint32`,r),m=i.map((n,i)=>d(e,`${t}-tile-partials-${i}`,`float32`,r*n*3)),h=b,g=n.azimuthCount>F,_=[S(e,{id:`${t}-initialize-yaw`,operation:s,view:c,type:`u32`,value:`0xffffffffu`}),x(e,{id:`${t}-score-columns`,operation:s,invocationCount:r*i[0]*64,workgroupSize:64,guardIndex:!1,constants:{COLUMN_COUNT:n.skylineRows.length,TILE_COUNT:i[0],YAW_COUNT:a.yawCount,PITCH_COUNT:a.pitchCount,ROLL_COUNT:a.rollCount,FIELD_OF_VIEW_COUNT:a.fieldOfViewCount,AZIMUTH_COUNT:n.azimuthCount,BIN_COUNT:n.horizonAngles.length},bindings:[h(`settings`,n.parameters),h(`skyline`,n.skylineRows),h(`horizon`,n.horizonAngles),h(`partialOutput`,m[0],`read_write`)],modules:g?[y]:[],declarations:te(g),body:ne})];for(let n=1;n<i.length;n++)_.push(x(e,{id:`${t}-merge-tiles-${n}`,operation:s,invocationCount:r*i[n]*64,workgroupSize:64,guardIndex:!1,constants:{INPUT_TILE_COUNT:i[n-1],OUTPUT_TILE_COUNT:i[n]},bindings:[h(`partialInput`,m[n-1]),h(`partialOutput`,m[n],`read_write`)],declarations:re,body:W}));_.push(x(e,{id:`${t}-rank-grid`,operation:s,invocationCount:r,constants:{YAW_COUNT:a.yawCount},bindings:[h(`partialInput`,m[m.length-1]),h(`settings`,n.parameters),h(`yawKeys`,c,`atomic`),h(`rankKeys`,l,`read_write`),h(`rankValues`,u,`read_write`),...o.scores?[h(`scores`,o.scores,`read_write`)]:[]],declarations:ie,body:ae(!!o.scores)})),_.push(...new v({id:`${t}-sort-grid`,keys:l,values:u,outputKeys:f,outputValues:p}).getCommandNodes(e));let{candidates:C}=o;return _.push(x(e,{id:`${t}-publish-shortlist`,operation:s,invocationCount:n.maximumCandidates,constants:{CAPACITY:C.ids.length},bindings:[h(`sortedKeys`,f),h(`sortedValues`,p),h(`candidates`,C.ids,`read_write`),h(`count`,C.status.count,`read_write`),h(`requiredCount`,C.status.requiredCount,`read_write`),h(`overflow`,C.status.overflow,`read_write`)],declarations:oe,body:se}),x(e,{id:`${t}-publish-yaw`,operation:s,invocationCount:a.yawCount,bindings:[h(`keys`,c),h(`costs`,o.yawCosts,`read_write`)],body:`
        let key = keys[keysOffset + index];
        costs[costsOffset + index] = bitcast<f32>(select(key, 0x7fc00000u, key == 0xffffffffu));`})),o.yawBestIds&&_.push(S(e,{id:`${t}-initialize-yaw-ids`,operation:s,view:o.yawBestIds,type:`u32`,value:`0xffffffffu`}),x(e,{id:`${t}-publish-yaw-ids`,operation:s,invocationCount:r,constants:{YAW_COUNT:a.yawCount},bindings:[h(`rankKeys`,l),h(`yawKeys`,c),h(`yawBestIds`,o.yawBestIds,`atomic`)],declarations:ie,body:`
          let yaw = index % YAW_COUNT;
          let key = rankKeys[rankKeysOffset + index];
          if (key != 0xffffffffu && key == yawKeys[yawKeysOffset + yaw]) {
            atomicMin(&yawBestIds[yawBestIdsOffset + yaw], index);
          }`})),_}var le=96,ue=5,de=256,fe=2*de*Uint32Array.BYTES_PER_ELEMENT,pe=6,me=[`count`,`requiredCount`,`overflow`],he=class{id;estimatedCommandNodeCount;props;cellCount;tileCounts;bindingViews;constructor(l){let d=p(l,[`id`,`device`,`grid`,`skylineRows`,`horizonAngles`,`azimuthCount`,`parameters`,`maximumCandidates`,`output`]),m=d.id??`skyline-camera-pose`;this.id=m;let g={id:m,contributor:A},{device:_,skylineRows:v,horizonAngles:y,azimuthCount:b,parameters:x,maximumCandidates:S}=d;e(m,!!d.grid,`grid must provide the four grid counts`);let C=p(d.grid,[`yawCount`,`pitchCount`,`rollCount`,`fieldOfViewCount`]);this.cellCount=L(m,C),e(m,!!_?.limits,`device must provide WebGPU limits`),a(m,`maximumCandidates`,S,1,this.cellCount),o(v,[`float32`],g,`skylineRows`),a(m,`skylineRows length`,v.length,4,j),o(y,[`float32`],g,`horizonAngles`),V(m,b,y.length),o(x,[`float32`],g,`parameters`),r(g,`parameters`,x,12),e(m,!!d.output,`output must provide yawCosts and candidates views`);let w=p(d.output,[`candidates`,`scores`,`yawCosts`,`yawBestIds`]);e(m,!!w.candidates,`output.candidates must provide ids and status views`);let T=p(w.candidates,[`ids`,`status`]),E=T.status;e(m,!!E,`output.candidates.status must provide count, requiredCount and overflow uint32 views`),n(m,E,me,e=>`output.candidates.status.${String(e)} is unsupported; expected count, requiredCount or overflow`);let D={ids:T.ids,status:p(E,me)};u(g,D,`output.candidates`),o(D.status.requiredCount,[`uint32`],g,`output.candidates.status.requiredCount`),a(m,`output.candidates.ids length`,D.ids.length,1,this.cellCount);let{scores:O,yawCosts:k,yawBestIds:N}=w;o(k,[`float32`],g,`output.yawCosts`),r(g,`output.yawCosts`,k,C.yawCount),N!==void 0&&(o(N,[`uint32`],g,`output.yawBestIds`),r(g,`output.yawBestIds`,N,C.yawCount)),O!==void 0&&(o(O,[`float32`],g,`output.scores`),r(g,`output.scores`,O,this.cellCount));let P={skylineRows:v,horizonAngles:y,parameters:x},F={"output.candidates.ids":D.ids,"output.candidates.status.count":D.status.count,"output.candidates.status.requiredCount":D.status.requiredCount,"output.candidates.status.overflow":D.status.overflow},I={...F,"output.yawCosts":k,"output.yawBestIds":N,"output.scores":O};c(m,I,P),h(m,I,{separateDispatches:!0}),h(m,F,{strictAlignedBindings:!0}),this.bindingViews={...P,...I};for(let[e,n]of Object.entries(this.bindingViews)){if(!n)continue;let r=f(n)*Uint32Array.BYTES_PER_ELEMENT;t(_,m,e,r+n.length*n.rowByteLength,`reduce the view length`)}let R=[Math.ceil(v.length/64)];for(;R[R.length-1]>1;)R.push(Math.ceil(R[R.length-1]/64));this.tileCounts=R;let z=this.cellCount*R[0];i(m,`grid cell count times padded skylineRows length`,z*64,M),i(m,`score workgroup count`,z,_.limits.maxComputeWorkgroupsPerDimension**3,`device.limits.maxComputeWorkgroupsPerDimension`);for(let[t,n]of[[`maxComputeWorkgroupSizeX`,de],[`maxComputeInvocationsPerWorkgroup`,de],[`maxComputeWorkgroupStorageSize`,fe],[`maxStorageBuffersPerShaderStage`,pe]])e(m,_.limits[t]>=n,`device.limits.${t} must be at least ${n}`);let ee=z*3*Float32Array.BYTES_PER_ELEMENT;t(_,m,`grid × skylineRows score scratch`,ee,`reduce the grid counts or skylineRows length`),i(m,`grid × skylineRows score scratch bytes`,ee,_.limits.maxBufferSize,`device.limits.maxBufferSize`),this.estimatedCommandNodeCount=ue+R.length-1+le+(N?2:0),s(m,this.estimatedCommandNodeCount),this.props={...d,id:m,grid:C,output:{candidates:D,yawCosts:k,yawBestIds:N,scores:O}}}getCommandNodes(t){return e(this.id,this.props.device===t.device,`device must be the target graph device`),m(t,this.id,this.bindingViews),ce(t,this.id,this.props,this.cellCount,this.tileCounts)}},G=Math.PI/180,ge=-89*G,_e=89*G;function ve(e,t){return new Float64Array([e.yaw*G,e.pitch*G,e.roll*G,Math.log(ye(t,e.horizontalFieldOfView))])}function ye(e,t){return e*.5/Math.tan(t*G*.5)}function K(e,t){return(e%t+t)%t}function be(e,t){return{yaw:K(e[0]/G,360),pitch:e[1]/G,roll:K(e[2]/G+180,360)-180,horizontalFieldOfView:2*Math.atan(t*.5/Math.exp(e[3]))/G}}function xe(e,t){let n=Math.log(ye(t,179)),r=Math.log(ye(t,1));e[1]=Math.max(ge,Math.min(_e,e[1])),e[3]=Math.max(n,Math.min(r,e[3]))}function Se(e,t,n=t.height){let[r,i,a,o]=e,s=Math.cos(a),c=Math.sin(a),l=Math.cos(i),u=Math.sin(i),d=Math.exp(-o),{width:f,height:p,horizonAngles:m,azimuthCount:h,firstAzimuthIndex:g}=t,_=h/(2*Math.PI),v=K(r,2*Math.PI)*_,y=Math.floor(v),b=v-y,x=-c,S=l*s,C=u*s,w=e=>{let t=m[K(e,h)];return Math.abs(t)<90?t*G:NaN},T=(e,t,r,i)=>{let a=(e+.5-f*.5)*d,o=(t-p*.5)*d,m=s*a-c*o,h=c*a+s*o,v=l*h-u,E=u*h+l,D=m*m+E*E;if(D<=1e-12)return NaN;let O=Math.atan2(m,E)*_,k=Math.floor(O),A=b+(O-k),j=Math.floor(A),M=y+k+j-g,N=A-j,P=w(M),F=w(M+1);if(N===0&&Number.isFinite(P)&&!Number.isFinite(F)&&(M--,N=1,F=P,P=w(M)),!(Number.isFinite(P)&&Number.isFinite(F)))return NaN;let I=Math.sqrt(D),L=D+v*v,R=Math.atan2(-v,I),z=F-P,ee=P+z*N,B=z*_,V=(m*x+E*C)/I,H=(v*V-I*S)/L,U=(E*x-m*C)/D,te=H-B*U;if(te>=-1e-6)return NaN;let ne=-1/(d*te),re=R-ee,W=re*ne;if(i){let i=V/I,a=W*d,o=N+Math.atan2(U*a,1+i*a)*_;if(o<0||o>1){if(U===0)return 1/0;let a=Math.sign(re),o=Math.sign(a*U),s=M,c=P,l=F,u=0,f=Math.abs(re);for(let p=0;p<16;p++){let p=(s+Number(o>0)-M-N)/_,h=Math.sin(p),g=h/(a*d*(U*Math.cos(p)-i*h)),y=Math.abs(p)<Math.PI&&g>=u&&g<n,b=y?g:n,D=e=>{let t=a*e*d,n=N+Math.atan2(U*t,1+i*t)*_,r=c+(l-c)*Math.min(1,Math.max(0,n-(s-M))),o=Math.atan2(-(v+S*t),Math.hypot(m+x*t,E+C*t));return a*(o-r)},O=D(b);if(O<=0){let n=u,i=b;for(let e=0;e<10;e++){let e=(n+i)*.5,t=D(e);t>0?(n=e,f=t):i=e}let o=D(i),s=a*(f>0?n+(i-n)*f/(f-o):n);return Number.isFinite(T(e,t+a*n,r,!1))?s:1/0}if(!y||(s+=o,c=w(s),l=w(s+1),!(Number.isFinite(c)&&Number.isFinite(l))))break;u=b,f=O}return 1/0}}if(r){let e=(e,t,n,r,i,a)=>{let o=(m*e+E*n)/I,s=(e*x+n*C+m*r+E*a-V*o)/I,c=2*(I*o+v*t),l=(v*o-I*t)/L,u=(E*e-m*n)/D,d=(t*V+v*s-o*S-I*i-H*c)/L,f=(n*x+E*r-e*C-m*a-U*2*I*o)/D,p=d-B*f;return(l-B*u)*ne-W*p/te};r[0]=-B*ne,r[1]=e(0,-E,v,0,-C,S),r[2]=e(-h,l*m,u*m,-s,-l*c,-u*c),r[3]=W+e(-m,-l*h,-u*h,0,0,0)}return W};return(e,t,n)=>T(e,t,n,!0)}var q=1.345,J=4.685,Ce=1e-6,we=1e-8,Te=1e-11,Ee=2,De=8,Oe=1,ke=100,Ae=2,je=1e-6;function Y(e,t,n,r){let i=Se(t,e.model,n===`huber`?Math.max(e.model.height,J*e.scale):J*e.scale),a=new Float64Array(4),o=new Float64Array(16),s=new Float64Array(4),c=0,l=0,u=0,d=0,f=0,p=Math.max(e.model.height,J*e.scale);for(let t of e.columns){let m=i(t,e.rows[t],r?a:void 0),h=Number.isFinite(m),g=(h?Math.abs(m):p)/e.scale;c+=Number(!Number.isNaN(m));let _;if(n===`huber`)_=g<=q?1:q/g,d+=g<=q?.5*g*g:q*(g-.5*q);else{let e=Math.min(1,(g/J)**2),t=1-e;_=t**2,h&&(f+=t**3),d+=J**2/6*e*(3-3*e+e**2)}if(h&&_!==0&&(l++,u+=_*m**2,r))for(let e=0;e<4;e++){let t=_*a[e];s[e]+=t*m;for(let n=e;n<4;n++){let r=t*a[n];o[n*4+e]+=r,e!==n&&(o[e*4+n]+=r)}}}return c<e.minimumMatched&&(d=1/0),{cost:d,normal:o,gradient:s,inlierCount:l,weightedSquares:u,support:f}}function Me(e){return Number.isFinite(e.cost)&&e.inlierCount>=4}function Ne(e,t,n){let r=ve(n,e.model.width),i=Y(e,r,`huber`,!0);return{index:t,state:r,phase:Number.isFinite(i.cost)?`huber`:`unusable`,fit:i,damping:.001,huberAttempts:0}}function Pe(e){return e.phase===`huber`||e.phase===`tukey`}function Fe(e,t){let n=t.phase;if(n!==`huber`&&n!==`tukey`)return;let r=t.fit.normal.slice();for(let e=0;e<4;e++){let n=e*5;r[n]+=t.damping*Math.max(1,r[n])}let{solution:i}=C(r,t.fit.gradient.map(e=>-e),0),a=!1;if(i){let r=t.state.map((e,t)=>e+i[t]);xe(r,e.model.width);let o=Math.max(...r.map((e,n)=>Math.abs(e-t.state[n]))),s=Y(e,r,n,!1),c=t.fit.cost-s.cost;c>0&&(n===`huber`||Me(s))?(a=c/Math.max(t.fit.cost,1)<=Te&&o<=Math.sqrt(we),t.state=r,t.fit=Y(e,r,n,!0),t.damping=Math.max(1e-7,t.damping/3)):(a=o<=we,t.damping*=10)}else t.damping*=10;n===`huber`?(t.huberAttempts++,(a||t.huberAttempts===De)&&(t.fit=Y(e,t.state,`tukey`,!0),t.phase=Me(t.fit)?`tukey`:`unusable`,t.damping=.001)):a&&(t.phase=`converged`)}function Ie(e,t){let{inlierCount:n}=t.fit;if(n<8)return 1;let r=Se(t.seed.state,e.model,J*e.scale),i=new Float64Array(e.columns.length),a=0;for(let[t,n]of e.columns.entries()){let o=r(n,e.rows[n],void 0),s=Math.abs(o)<J*e.scale;i[t]=s?o:NaN,s&&(a+=o)}let o=a/n,s=0;for(let e of i)Number.isFinite(e)&&(s+=(e-o)**2);if(!(s>0))return 1;let c=1,l=Math.min(ke,Math.floor(n/2));for(let t=1;t<=l;t++){let n=0,r=0,a=1;for(let[s,c]of e.columns.entries()){let l=c+t;for(;a<e.columns.length&&e.columns[a]<l;)a++;if(a===e.columns.length)break;e.columns[a]===l&&Number.isFinite(i[s])&&Number.isFinite(i[a])&&(r++,n+=(i[s]-o)*(i[a]-o))}if(r===0)continue;let l=n/s;if(l<.05)break;c+=2*l}return Math.min(c,n/5)}function Le(e,t){let{fit:n,pose:r}=t;if(n.inlierCount<=4)return null;let i=n.weightedSquares*Ie(e,t)/(n.inlierCount-4),a=[1,1,1,-Math.sin(r.horizontalFieldOfView*G)],o=new Float64Array(16);for(let e=0;e<4;e++){let t=new Float64Array(4);t[e]=1;let{solution:r}=C(n.normal,t,je);if(!r)return null;for(let t=0;t<4;t++)o[t*4+e]=r[t]*i*a[t]*a[e]/G**2}return o}function Re(e,t){return Math.abs(K(e-t+180,360)-180)}function ze(e,t,n){let{yawCosts:r,grid:i,parameters:a}=e,o=B(i,a,t).yaw,s=1/0,c=0,l=0,u=0;for(let[e,t]of r.entries()){if(!Number.isFinite(t)||t<0)continue;let r=B(i,a,e).yaw;if(Re(r,o)<=n){s=Math.min(s,t);continue}c++;let d=t-l;l+=d/c,u+=d*(t-l)}return c>=Ae&&u>0&&Number.isFinite(s)?(l-s)/Math.sqrt(u/c):NaN}function Be(t,n){let{candidates:i,grid:o,parameters:s,yawCosts:c,yawBestIds:l}=t,u=Array.from(i.ids.subarray(0,i.count));if(!l||!u.length)return u;let d=A,f=o.yawCount;r(d,`yawBestIds`,l,f);let p=s[I.yawStart+1],m=f*p>=360-p*.5,h=e=>{if(!m&&(e<0||e>=f))return 1/0;let t=c[(e+f)%f];return Number.isFinite(t)&&t>=0?t:1/0},g=0;if(m){for(;g<f&&h(g)===h(g-1);)g++;if(g===f)return u}let _=[],v=g+f;for(let t=g;t<v;){let r=h(t),i=t+1;for(;i<v&&h(i)===r;)i++;if(Number.isFinite(r)&&r<h(t-1)&&r<h(i)){let c=n;for(let r=t;r<i;r++){let t=r%f,i=l[t];a(d,`yawBestIds[${t}]`,i,0,n-1),e(d,i%f===t,`yawBestIds[${t}] must reference a cell at the same yaw`),c=Math.min(c,i)}_.push({index:c,cost:r,yaw:B(o,s,c).yaw})}t=i}_.sort((e,t)=>e.cost-t.cost||e.index-t.index);let y=[];for(let e of _)if(y.every(t=>Re(e.yaw,t.yaw)>Oe)&&(y.push(e),y.length===u.length))break;return Array.from(new Set([...y.map(e=>e.index),...u])).slice(0,u.length)}function Ve(e,t){if(e.seed.phase!==`converged`)return NaN;let n=0;for(let r of t)r.seed.phase===`converged`&&Re(r.pose.yaw,e.pose.yaw)>Oe&&(n=Math.max(n,r.fit.support));return Math.min(1,n/e.fit.support)}function He(e){let t=A,{grid:n,parameters:i,skylineRows:o,horizonAngles:s,azimuthCount:c,candidates:u,maximumIterations:d=64,residualScalePixels:f=1,sidelobeExclusionDegrees:p=8}=e,m=L(t,n);z(t,n,i),a(t,`skylineRows length`,o.length,4,j),V(t,c,s.length);let h=i[I.firstAzimuthIndex];a(t,`firstAzimuthIndex`,h,0,c-1),r(t,`yawCosts`,e.yawCosts,n.yawCount),a(t,`candidates.count`,u.count,0,Math.min(u.ids.length,m)),a(t,`candidates.overflow`,u.overflow,0,1),a(t,`maximumIterations`,d,0),l(t,`residualScalePixels`,f,Ce,j),l(t,`sidelobeExclusionDegrees`,p,0,180);for(let e=0;e<u.count;e++)a(t,`candidates.ids[${e}]`,u.ids[e],0,m-1);let g=i[I.imageHeight],_=[];for(let[e,t]of o.entries())Number.isFinite(t)&&t>=0&&t<g&&_.push(e);let v={model:{width:o.length,height:g,horizonAngles:s,azimuthCount:c,firstAzimuthIndex:h},columns:_,rows:o,minimumMatched:Math.max(4,Math.ceil(i[I.minimumOverlap]*_.length)),scale:f},y=Be(e,m),b=Math.min(y.length,Math.max(1,Math.floor(d/Ee))),x=0,S=0,C=[],w=()=>{let e=y[x++],t=Ne(v,e,B(n,i,e));return C.push(t),t},T=Array.from({length:b},w);for(;T.length&&S<d;){let e=[];for(let t of T){if(S===d)break;Pe(t)&&(Fe(v,t),S++),Pe(t)?e.push(t):x<y.length&&S<d&&e.push(w())}T=e}let E=[];for(let e of C){if(e.phase===`unusable`)continue;let t=e.phase===`huber`?Y(v,e.state,`tukey`,!0):e.fit;Me(t)&&E.push({seed:e,pose:be(e.state,o.length),fit:t})}E.sort((e,t)=>e.fit.cost-t.fit.cost);let D=E[0],O=S===d&&(x<y.length||C.some(Pe)),k={iterationCount:S,converged:Number(!!D&&!O),iterationLimitReached:Number(O),candidateOverflow:u.overflow};if(!D)return{pose:null,confidence:{score:0,peakToSidelobeRatio:NaN,modeRatio:NaN,inlierFraction:0,covariance:null},status:k};let M=Le(v,D),N=D.fit.inlierCount/_.length,P=ze(e,D.seed.index,p),F=O?NaN:Ve(D,E),R=0;if(M&&Number.isFinite(F)&&Number.isFinite(P)){let e=Math.sqrt(Math.max(M[0],M[5],M[10],M[15],0));R=Math.min(1,Math.max(0,P/6))*(1-F)*N/(1+e)}return{pose:D.pose,confidence:{peakToSidelobeRatio:P,modeRatio:F,score:R,inlierFraction:N,covariance:M},status:k}}var Ue=129,X=87,Z=720,We=644,Ge=153,Ke=4,Q={yawCount:51,pitchCount:3,rollCount:3,fieldOfViewCount:3},qe=-50,Je=2,Ye=[qe-Je/2,qe+(Q.yawCount-.5)*Je],Xe=[0,14],Ze=[.09,.23,.93,.58],$=Math.PI/180;function Qe({truncationPixels:e,minimumOverlap:t}){return ee(Q,{imageHeight:X,yaw:{start:310,step:Je},pitch:{start:2,step:2.5},roll:{start:-5,step:3},horizontalFieldOfView:{start:54,step:6},truncationPixels:e,minimumOverlap:t,firstAzimuthIndex:We},Z)}function $e(e,t,n){let r=e.pitch*$,i=e.roll*$,a=Ue/(2*Math.tan(e.horizontalFieldOfView*$/2)),o=new Float32Array(Ue).fill(NaN),s=t.length===Z?t.length:t.length-1,c;for(let l=0;l<=s*8;l++){let s=l/8,u=Math.floor(s),d=s-u,f=(t[u%t.length]*(1-d)+t[(u+1)%t.length]*d)*$,p=((n+s)*360/Z-e.yaw)*$,m=Math.cos(f)*Math.sin(p),h=Math.cos(f)*Math.cos(p),g=Math.sin(f),_=h*Math.sin(r)-g*Math.cos(r),v=h*Math.cos(r)+g*Math.sin(r);if(v<=1e-6){c=void 0;continue}let y=Ue/2+a*(m*Math.cos(i)+_*Math.sin(i))/v,b=X/2+a*(_*Math.cos(i)-m*Math.sin(i))/v;if(c){let[e,t]=c,n=Math.max(0,Math.ceil(Math.min(e,y)-.5)),r=Math.min(128,Math.floor(Math.max(e,y)-.5));for(let i=n;i<=r;i++){let n=y===e?0:(i+.5-e)/(y-e),r=t+(b-t)*n;(!Number.isFinite(o[i])||r<o[i])&&(o[i]=r)}}c=[y,b]}return o}function et(e,t){let n=[],r=e=>t*(.09+.84*(e+.5)/Ue),i=e=>.96-e*.31/X,a=e=>e>=0&&e<X;for(let t=1;t<e.length;t++)a(e[t-1])&&a(e[t])&&n.push(r(t-1),i(e[t-1]),r(t),i(e[t]));return Float32Array.from(n)}var tt=w({parameters:k,caption:`Match a synthetic photo skyline to a cropped terrain horizon. The bars show the lowest GPU cost at each yaw. Gaps mark yaws with insufficient overlap.`,createInputs({world:e}){let t=Float32Array.from({length:Z},(e,t)=>{let n=t*2*Math.PI/Z;return 5+4*Math.sin(3*n+.2)+2.3*Math.sin(13*n+1)+1.1*Math.cos(31*n-.5)+.45*Math.sin(47*n+.9)}),n=$e({yaw:359.4,pitch:4.7,roll:-2.3,horizontalFieldOfView:61.5},t,0);for(let e=0;e<n.length;e++)n[e]+=.11*Math.sin(e*2.25)+.05*Math.cos(e*1.71),e>=88&&e<106&&(n[e]-=18);return n[4]=NaN,n[124]=X,{skylineRows:n,horizonAngles:Float32Array.from({length:Ge},(e,n)=>t[(We+n)%Z]),width:e.width}},build(e,{skylineRows:t,horizonAngles:n,width:r}){let i=e.allocate(`settings`,`float32`,12),a=e.allocate(`yaw-costs`,`float32`,Q.yawCount),o=e.allocate(`yaw-best-ids`,`uint32`,Q.yawCount),s=e.allocate(`candidate-ids`,`uint32`,Ke),c=e.allocate(`candidate-count`,`uint32`,1),l=e.allocate(`candidate-overflow`,`uint32`,1);return e.graph.add(new he({device:e.device,grid:Q,skylineRows:e.upload(`photo-rows`,`float32`,t).view,horizonAngles:e.upload(`dem-horizon`,`float32`,n).view,azimuthCount:Z,maximumCandidates:Ke,parameters:i.view,output:{yawCosts:a.view,yawBestIds:o.view,candidates:{ids:s.view,status:{count:c.view,requiredCount:e.allocate(`required-count`,`uint32`,1).view,overflow:l.view}}}})),{outputs:{yawCosts:a,yawBestIds:o,candidateIds:s,count:c,overflow:l,observed:e.upload(`photo-skyline`,`float32x4`,et(t,r))},update:e=>i.write(Qe(e))}},async afterRun({inputs:e,outputs:t,values:n,upload:r}){let[i,a,o,s,c]=await Promise.all([t.yawCosts.buffer.readAsync(),t.yawBestIds.buffer.readAsync(),t.candidateIds.buffer.readAsync(),t.count.buffer.readAsync(),t.overflow.buffer.readAsync()]),{pose:l}=He({grid:Q,parameters:Qe(n),skylineRows:e.skylineRows,horizonAngles:e.horizonAngles,azimuthCount:Z,yawCosts:new Float32Array(i.buffer,i.byteOffset,Q.yawCount),yawBestIds:new Uint32Array(a.buffer,a.byteOffset,Q.yawCount),candidates:{ids:new Uint32Array(o.buffer,o.byteOffset,Ke),count:new Uint32Array(s.buffer,s.byteOffset,1)[0],overflow:new Uint32Array(c.buffer,c.byteOffset,1)[0]}});if(!l)return null;let u=et($e(l,e.horizonAngles,We),e.width);return u.length?r(`fitted-skyline`,`float32x4`,u):null},interaction:T(k,{kind:`pad`,hint:`adjust match tolerance`,x:`truncationPixels`,y:`minimumOverlap`,decorate:({truncationPixels:e,minimumOverlap:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`${e} px cutoff · ${Math.round(t*100)}% overlap`})}),draw:({outputs:e,extra:t,world:n,theme:r})=>{let i=E({rectangle:D(n,Ze),x:{range:Ye,ticks:[-40,0,40],title:`Yaw (°)`},y:{range:Xe,ticks:[0,7,14],title:`Cost (px)`}}),a=O({corner:`top-left`,panel:!1,entries:[{label:`Photo skyline`,swatch:r.ink},...t?[{label:`Terrain fit`,swatch:0}]:[]]});return[{layer:`lines`,segments:e.observed,color:[...r.ink,.8],context:!0},...t?[{layer:`lines`,segments:t,color:[...r.categories[0],1]}]:[],{layer:`text`,...a},{layer:`text`,...i.grid},{layer:`chart`,kind:`bars`,values:e.yawCosts,range:Xe,rectangle:Ze,color:[...r.categories[1],1]},{layer:`text`,...i}]}});export{tt as default};