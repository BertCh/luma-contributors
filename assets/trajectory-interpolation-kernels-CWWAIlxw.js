import{l as e}from"./wgsl-common-BKrfDSni.js";import{s as t,u as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as r}from"./time-words-C7J95AWO.js";import{t as i}from"./geodesic-wgsl-BfTTZBab.js";import{t as a}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as o}from"./trajectory-word-gap-wgsl-CRRBQJm3.js";import{t as s}from"./trajectory-common-pdQAJP1C.js";var c={empty:0,active:1,beforeStart:2,afterEnd:3,gap:4};function l(e,t=new Float32Array(4)){if(s(t,4,`Trajectory playhead`),typeof e.playhead==`bigint`)throw Error(`Float32 playheads must be numbers, not bigints`);let n=u(e);if(!Number.isFinite(Math.fround(e.playhead)))throw Error(`Trajectory playhead must be finite`);return t.set([e.playhead,n,0,0]),t}function u(e){let t=e.maximumGap??0;if(!Number.isFinite(Math.fround(t))||t<0)throw Error(`Playhead maximumGap must be finite and non-negative`);return t}var d=`GPUTrajectoryPlayhead`,f=`GPUTrajectoryResample`,p=`
const NO_ROW: u32 = 0xffffffffu;
const STATUS_EMPTY: u32 = ${c.empty}u;
const STATUS_ACTIVE: u32 = ${c.active}u;
const STATUS_BEFORE_START: u32 = ${c.beforeStart}u;
const STATUS_AFTER_END: u32 = ${c.afterEnd}u;
const STATUS_GAP: u32 = ${c.gap}u;
`;function m(t){if(t===void 0)return`
fn interpolatePosition(a: vec2<f32>, b: vec2<f32>, fraction: f32) -> vec2<f32> {
  return select(a + (b - a) * fraction, b, fraction >= 1.0);
}

fn getSegmentLength(a: vec2<f32>, b: vec2<f32>) -> f32 {
  return length(b - a);
}

${e}
fn getSegmentHeading(a: vec2<f32>, b: vec2<f32>) -> f32 {
  let delta = b - a;
  // delta.x is -0.0 for a due north or south step from x = +0 to x = -0.
  return select(0.0, guardedAtan2(delta.y, delta.x), delta.x != 0.0 || delta.y != 0.0);
}
`;let r=n(t);return`${i}
fn interpolatePosition(a: vec2<f32>, b: vec2<f32>, fraction: f32) -> vec2<f32> {
  if (fraction >= 1.0) {
    // b shifted by whole turns to continue the longitude of a (exactly b without a shift).
    return vec2<f32>(b.x - 360.0 * round((b.x - a.x) / 360.0), b.y);
  }
  if (fraction <= 0.0) {
    return a;
  }
  return geodesicInterpolate(a, b, geodesicCentralAngle(a, b), fraction);
}

fn getSegmentLength(a: vec2<f32>, b: vec2<f32>) -> f32 {
  return geodesicHaversineDistance(a, b, ${r});
}

fn getSegmentHeading(a: vec2<f32>, b: vec2<f32>) -> f32 {
  // Planar convention (counterclockwise from east) of the initial bearing: pi / 2 - bearing, wrapped.
  let bearing = geodesicInitialBearingDegrees(a, b) * GEODESIC_DEGREES_TO_RADIANS;
  // sin(bearing) is -0.0 for a bearing of -0.0 (due north with a longitude step of -0.0).
  return select(0.0, guardedAtan2(cos(bearing), sin(bearing)), geodesicCentralAngle(a, b) > 0.0);
}
${e}
`}function h(e){return{name:`timestamps`,view:e,type:e.format===`uint32x2`?`u32`:`f32`,access:`read`}}function g(e){return e?`${r}
fn getTimeWords(row: u32) -> vec2<u32> {
  return vec2<u32>(timestamps[timestampsOffset + 2u * row], timestamps[timestampsOffset + 2u * row + 1u]);
}

fn getRowTimeDifference(a: u32, b: u32) -> f32 {
  return timeWordsDifferenceToF32(getTimeWords(a), getTimeWords(b));
}
`:`
fn getRowTimeDifference(a: u32, b: u32) -> f32 {
  return timestamps[timestampsOffset + a] - timestamps[timestampsOffset + b];
}
`}function _(e){return e?`
fn getPlayheadWords() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}

fn getPlayheadFraction() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 2u]);
}

fn getPlayheadMaxGap() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 3u]);
}

fn isRowAfterPlayhead(row: u32) -> bool {
  return !isTimeWordsAtLeast(getPlayheadWords(), getPlayheadFraction(), getTimeWords(row), 0.0);
}

fn isRowBeforePlayhead(row: u32) -> bool {
  return !isTimeWordsAtLeast(getTimeWords(row), 0.0, getPlayheadWords(), getPlayheadFraction());
}

fn getPlayheadElapsed(row: u32) -> f32 {
  return timeWordsDifference(getPlayheadWords(), getPlayheadFraction(), getTimeWords(row), 0.0);
}
`:`
fn getPlayheadMaxGap() -> f32 {
  return parameters[parametersOffset + 1u];
}

fn isRowAfterPlayhead(row: u32) -> bool {
  return timestamps[timestampsOffset + row] > parameters[parametersOffset];
}

fn isRowBeforePlayhead(row: u32) -> bool {
  return timestamps[timestampsOffset + row] < parameters[parametersOffset];
}

fn getPlayheadElapsed(row: u32) -> f32 {
  return parameters[parametersOffset] - timestamps[timestampsOffset + row];
}
`}function v(e){return e?`
fn getClockOffset(firstRow: u32) -> f32 {
  let start = vec2<u32>(clockParameters[clockParametersOffset], clockParameters[clockParametersOffset + 1u]);
  return timeWordsDifference(start, bitcast<f32>(clockParameters[clockParametersOffset + 2u]), getTimeWords(firstRow), 0.0);
}

fn getClockStep() -> f32 {
  return bitcast<f32>(clockParameters[clockParametersOffset + 3u]);
}
`:`
fn getClockOffset(firstRow: u32) -> f32 {
  return clockParameters[clockParametersOffset] - timestamps[timestampsOffset + firstRow];
}

fn getClockStep() -> f32 {
  return clockParameters[clockParametersOffset + 1u];
}
`}var y=`
  let trackStart = min(trackOffsets[trackOffsetsOffset + track], ROW_COUNT);
  let trackEnd = clamp(trackOffsets[trackOffsetsOffset + track + 1u], trackStart, ROW_COUNT);`;function b(e,n){let r=n.timestamps.format===`uint32x2`;return t(e,{id:n.id,operation:d,variant:r?`bracket-words`:`bracket`,bindings:[h(n.timestamps),{name:`trackOffsets`,view:n.trackOffsets,type:`u32`,access:`read`},{name:`parameters`,view:n.parameters,type:r?`u32`:`f32`,access:`read`},{name:`bracket`,view:n.bracket,type:`u32`,access:`read_write`}],invocationCount:n.trackCount,declarations:`const ROW_COUNT: u32 = ${n.rowCount}u;
const BRACKET_STRIDE: u32 = 5u;
${p}
${g(r)}
${_(r)}`,body:`let track = index;
  ${y}
  var status = STATUS_EMPTY;
  var segmentRow = NO_ROW;
  var nextRow = NO_ROW;
  var fraction = 0.0;
  var duration = 0.0;
  if (trackEnd > trackStart) {
    let lastRow = trackEnd - 1u;
    let lastSegmentRow = select(trackStart, lastRow - 1u, lastRow > trackStart);
    if (isRowAfterPlayhead(trackStart)) {
      status = STATUS_BEFORE_START;
      segmentRow = trackStart;
      nextRow = min(trackStart + 1u, lastRow);
    } else if (isRowBeforePlayhead(lastRow)) {
      status = STATUS_AFTER_END;
      segmentRow = lastSegmentRow;
      nextRow = lastRow;
      fraction = 1.0;
    } else {
      // t[trackStart] <= playhead <= t[lastRow]: first row in (trackStart, trackEnd) after it.
      var low = trackStart + 1u;
      var high = trackEnd;
      loop {
        if (low >= high) {
          break;
        }
        let middle = (low + high) / 2u;
        if (isRowAfterPlayhead(middle)) {
          high = middle;
        } else {
          low = middle + 1u;
        }
      }
      status = STATUS_ACTIVE;
      if (low == trackEnd) {
        // The playhead equals the last sample time.
        segmentRow = lastSegmentRow;
        nextRow = lastRow;
        fraction = 1.0;
      } else {
        // t[low - 1] <= playhead < t[low], so the interval is strictly positive.
        segmentRow = low - 1u;
        nextRow = low;
        let interval = getRowTimeDifference(nextRow, segmentRow);
        fraction = clamp(getPlayheadElapsed(segmentRow) / interval, 0.0, 1.0);
        let maxGap = getPlayheadMaxGap();
        if (maxGap > 0.0 && interval > maxGap && isRowBeforePlayhead(segmentRow)) {
          status = STATUS_GAP;
          fraction = 0.0;
        }
      }
    }
    duration = getRowTimeDifference(nextRow, segmentRow);
  }
  let base = bracketOffset + BRACKET_STRIDE * track;
  bracket[base] = segmentRow;
  bracket[base + 1u] = nextRow;
  bracket[base + 2u] = status;
  bracket[base + 3u] = bitcast<u32>(fraction);
  bracket[base + 4u] = bitcast<u32>(duration);`})}function x(e,n){let r=[{name:`bracket`,view:n.bracket,type:`u32`,access:`read`},{name:`positions`,view:n.positions,type:`f32`,access:`read`}],i=(e,t,n)=>{t&&r.push({name:e,view:t,type:`f32`,access:n})},a=!!(n.elevations&&n.currentElevations);return i(`elevations`,a?n.elevations:void 0,`read`),i(`currentPositions`,n.currentPositions,`read_write`),i(`currentElevations`,a?n.currentElevations:void 0,`read_write`),i(`headings`,n.headings,`read_write`),i(`speeds`,n.speeds,`read_write`),t(e,{id:n.id,operation:d,variant:`geometry`,bindings:r,invocationCount:n.trackCount,declarations:`const BRACKET_STRIDE: u32 = 5u;
${p}
${m(n.geodesicRadius)}
fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`,body:`let base = bracketOffset + BRACKET_STRIDE * index;
  let segmentRow = bracket[base];
  let nextRow = bracket[base + 1u];
  let status = bracket[base + 2u];
  let fraction = bitcast<f32>(bracket[base + 3u]);
  let duration = bitcast<f32>(bracket[base + 4u]);
  var position = vec2<f32>(0.0, 0.0);
  var elevation = 0.0;
  var heading = 0.0;
  var speed = 0.0;
  if (status != STATUS_EMPTY) {
    let startPosition = getPosition(segmentRow);
    let endPosition = getPosition(nextRow);
    position = interpolatePosition(startPosition, endPosition, fraction);
    ${a?`let startElevation = elevations[elevationsOffset + segmentRow];
    let endElevation = elevations[elevationsOffset + nextRow];
    elevation = select(
      startElevation + (endElevation - startElevation) * fraction,
      endElevation,
      fraction >= 1.0
    );`:``}
    heading = getSegmentHeading(startPosition, endPosition);
    if (status == STATUS_ACTIVE && duration > 0.0) {
      speed = getSegmentLength(startPosition, endPosition) / duration;
    }
  }
  ${n.currentPositions?`currentPositions[currentPositionsOffset + 2u * index] = position.x;
  currentPositions[currentPositionsOffset + 2u * index + 1u] = position.y;`:``}
  ${a?`currentElevations[currentElevationsOffset + index] = elevation;`:``}
  ${n.headings?`headings[headingsOffset + index] = heading;`:``}
  ${n.speeds?`speeds[speedsOffset + index] = speed;`:``}
  _ = elevation;`})}function S(e,n){let r=[{name:`bracket`,view:n.bracket,type:`u32`,access:`read`}],i=[];for(let[e,t,a,o]of[[`status`,n.status,`u32`,`trackStatus`],[`segmentRows`,n.segmentRows,`u32`,`trackSegmentRow`],[`segmentFractions`,n.segmentFractions,`f32`,`trackFraction`],[`activeFlags`,n.activeFlags,`u32`,`select(0u, 1u, trackStatus == STATUS_ACTIVE)`],[`trackIndices`,n.trackIndices,`u32`,`index`]])t&&(r.push({name:e,view:t,type:a,access:`read_write`}),i.push(`${e}[${e}Offset + index] = ${o};`));return t(e,{id:n.id,operation:d,variant:`columns`,bindings:r,invocationCount:n.trackCount,declarations:`const BRACKET_STRIDE: u32 = 5u;
${p}`,body:`let base = bracketOffset + BRACKET_STRIDE * index;
  let trackSegmentRow = bracket[base];
  let trackStatus = bracket[base + 2u];
  let trackFraction = bitcast<f32>(bracket[base + 3u]);
  _ = trackSegmentRow;
  _ = trackFraction;
  _ = trackStatus;
  ${i.join(`
  `)}`})}function C(e,n){return t(e,{id:n.id,operation:f,variant:`arc-length`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`trackOffsets`,view:n.trackOffsets,type:`u32`,access:`read`},{name:`cumulativeLengths`,view:n.cumulativeLengths,type:`f32`,access:`read_write`}],invocationCount:n.trackCount,declarations:`const ROW_COUNT: u32 = ${n.rowCount}u;
${a}
${m(n.geodesicRadius)}
fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`,body:`let track = index;
  ${y}
  if (trackEnd > trackStart) {
    // Neumaier-compensated running sum, as the line family's prefix (line-segmentize-kernels.ts):
    // a plain f32 sum of 86,400 equal steps of 13.9 ends 1,051 short of 1,200,960. The correction
    // is read off the integer significands; the float form is removed by fast-math compilers.
    var sum = 0.0;
    var compensation = 0.0;
    cumulativeLengths[cumulativeLengthsOffset + trackStart] = 0.0;
    for (var row = trackStart + 1u; row < trackEnd; row++) {
      let segmentLength = getSegmentLength(getPosition(row - 1u), getPosition(row));
      let nextSum = sum + segmentLength;
      compensation = compensation + getAdditionRoundingError(sum, segmentLength, nextSum);
      sum = nextSum;
      cumulativeLengths[cumulativeLengthsOffset + row] = sum + compensation;
    }
  }`})}function w(e,n){return t(e,{id:n.id,operation:f,variant:`clock-times`,bindings:[{name:`trackOffsets`,view:n.trackOffsets,type:`u32`,access:`read`},{name:`clockParameters`,view:n.clock,type:n.isWordMode?`u32`:`f32`,access:`read`},{name:`sampleTimes`,view:n.sampleTimes,type:`f32`,access:`read_write`}],invocationCount:n.trackCount*n.sampleCount,declarations:`const ROW_COUNT: u32 = ${n.rowCount}u;
const SAMPLE_COUNT: u32 = ${n.sampleCount}u;
fn getClockStep() -> f32 {
  return ${n.isWordMode?`bitcast<f32>(clockParameters[clockParametersOffset + 3u])`:`clockParameters[clockParametersOffset + 1u]`};
}`,body:`let track = index / SAMPLE_COUNT;
  let sampleIndex = index - track * SAMPLE_COUNT;
  ${y}
  sampleTimes[sampleTimesOffset + index] = select(0.0, f32(sampleIndex) * getClockStep(), trackEnd > trackStart);`})}function T(e,n){let r=!!n.cumulativeLengths,i=!!n.clock,a=n.timestamps,s=a?.format===`uint32x2`,c=!!(n.elevations&&n.sampleElevations),l=[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`trackOffsets`,view:n.trackOffsets,type:`u32`,access:`read`}];a&&l.push(h(a)),n.clock&&l.push({name:`clockParameters`,view:n.clock,type:s?`u32`:`f32`,access:`read`}),n.maximumGap&&l.push({name:`maximumGap`,view:n.maximumGap,type:s?`u32`:`f32`,access:`read`}),n.cumulativeLengths&&l.push({name:`cumulativeLengths`,view:n.cumulativeLengths,type:`f32`,access:`read`}),c&&n.elevations&&n.sampleElevations&&l.push({name:`elevations`,view:n.elevations,type:`f32`,access:`read`},{name:`sampleElevations`,view:n.sampleElevations,type:`f32`,access:`read_write`}),l.push({name:`samples`,view:n.samples,type:`f32`,access:`read_write`}),n.sampleTimes&&l.push({name:`sampleTimes`,view:n.sampleTimes,type:`f32`,access:`read_write`});let u=r?`fn getProgress(row: u32, firstRow: u32) -> f32 {
  _ = firstRow;
  return cumulativeLengths[cumulativeLengthsOffset + row];
}`:`fn getProgress(row: u32, firstRow: u32) -> f32 {
  return getRowTimeDifference(row, firstRow);
}`,d=n.sampleTimes?i?`time = f32(sampleIndex) * clockStep;`:r?`let startTime = getRowTimeDifference(row0, trackStart);
    let endTime = getRowTimeDifference(row1, trackStart);
    time = select(startTime + (endTime - startTime) * fraction, endTime, fraction >= 1.0);`:`time = targetProgress;`:``,p=s?`exceedsTrajectoryWordGap(getTimeWords(row0), getTimeWords(row1), gapLimit)`:`gapLimit > 0.0 && getRowTimeDifference(row1, row0) > gapLimit`;return t(e,{id:n.id,operation:f,variant:i?`${s?`clock-words`:`clock`}${n.maximumGap?`-gap`:``}`:r?`arc-length`:n.maximumGap?`time-gap`:`time`,bindings:l,invocationCount:n.trackCount*n.sampleCount,declarations:`const ROW_COUNT: u32 = ${n.rowCount}u;
const SAMPLE_COUNT: u32 = ${n.sampleCount}u;
${a?g(s):``}
${s&&n.maximumGap?o:``}
${i?v(s):``}
${m(n.geodesicRadius)}
${u}
fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`,body:`let track = index / SAMPLE_COUNT;
  let sampleIndex = index - track * SAMPLE_COUNT;
  ${y}
  var position = vec2<f32>(0.0, 0.0);
  var elevation = 0.0;
  var time = 0.0;
  ${i?`let clockStep = getClockStep();
  var isAbsent = trackEnd <= trackStart;`:n.maximumGap?`var isAbsent = false;`:``}
  if (trackEnd > trackStart) {
    let lastRow = trackEnd - 1u;
    let total = getProgress(lastRow, trackStart);
    var targetProgress = 0.0;
    ${i?`targetProgress = getClockOffset(trackStart) + f32(sampleIndex) * clockStep;
    isAbsent = !(targetProgress >= 0.0 && targetProgress <= total);`:``}
    if (${i?`false`:`SAMPLE_COUNT > 1u`}) {
      targetProgress = select(
        total * (f32(sampleIndex) / f32(SAMPLE_COUNT - 1u)),
        total,
        sampleIndex == SAMPLE_COUNT - 1u
      );
    }
    var low = trackStart + 1u;
    var high = trackEnd;
    loop {
      if (low >= high) {
        break;
      }
      let middle = (low + high) / 2u;
      if (getProgress(middle, trackStart) > targetProgress) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    // Past the last row: the end of the last segment, so a great-circle track keeps its longitude
    // continuous across the antimeridian (planar: exactly the last row).
    var row0 = select(lastRow, lastRow - 1u, lastRow > trackStart);
    var row1 = lastRow;
    var fraction = 1.0;
    if (low < trackEnd) {
      row0 = low - 1u;
      row1 = low;
      let startProgress = getProgress(row0, trackStart);
      fraction = clamp(
        (targetProgress - startProgress) / (getProgress(row1, trackStart) - startProgress),
        0.0,
        1.0
      );
      ${n.maximumGap?`// Strictly inside a bracketing interval longer than the limit: absent (the fixes are kept).
      let gapLimit = maximumGap[maximumGapOffset];
      if (${p} && targetProgress > startProgress) {
        isAbsent = true;
      }`:``}
    }
    let startPosition = getPosition(row0);
    let endPosition = getPosition(row1);
    position = interpolatePosition(startPosition, endPosition, fraction);
    ${c?`let startElevation = elevations[elevationsOffset + row0];
    let endElevation = elevations[elevationsOffset + row1];
    elevation = select(
      startElevation + (endElevation - startElevation) * fraction,
      endElevation,
      fraction >= 1.0
    );`:``}
    ${d}
  }
  ${i||n.maximumGap?`if (isAbsent) {
    // A runtime expression keeps the quiet-NaN bit pattern out of const evaluation.
    position = vec2<f32>(bitcast<f32>(0x7fc00000u | (index & 0u)));
    elevation = position.x;
  }`:``}
  samples[samplesOffset + 2u * index] = position.x;
  samples[samplesOffset + 2u * index + 1u] = position.y;
  ${c?`sampleElevations[sampleElevationsOffset + index] = elevation;`:``}
  ${n.sampleTimes?`sampleTimes[sampleTimesOffset + index] = time;`:``}
  _ = elevation;
  _ = time;`})}export{x as a,S as i,b as n,T as o,w as r,l as s,C as t};