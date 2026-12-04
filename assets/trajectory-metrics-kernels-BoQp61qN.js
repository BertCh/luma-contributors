import{n as e}from"./sorted-segment-sums-CXGMYNg_.js";import{s as t,u as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as r}from"./wgsl-common-BKrfDSni.js";import{t as i}from"./time-words-C7J95AWO.js";import{t as a}from"./geodesic-wgsl-BfTTZBab.js";var o=`GPUTrajectoryMetrics`,s=8;function c(e){return e.timestamps.format===`uint32x2`?`words`:e.timestampsLow?`double-single`:`float32`}function l(e){let t=[{name:`timestamps`,view:e.timestamps,type:e.timestamps.format===`uint32x2`?`u32`:`f32`,access:`read`}];return e.timestampsLow&&t.push({name:`timestampsLow`,view:e.timestampsLow,type:`f32`,access:`read`}),t}function u(e){switch(e){case`words`:return`${i}
fn getTimeWords(row: u32) -> vec2<u32> {
  return vec2<u32>(timestamps[timestampsOffset + 2u * row], timestamps[timestampsOffset + 2u * row + 1u]);
}

fn timeDifferenceRows(a: u32, b: u32) -> f32 {
  return timeWordsDifferenceToF32(getTimeWords(a), getTimeWords(b));
}

fn isTimeNonDecreasing(a: u32, b: u32) -> bool {
  return timeWordsCompare(getTimeWords(a), getTimeWords(b)) >= 0i;
}
`;case`double-single`:return`
fn timeDifferenceRows(a: u32, b: u32) -> f32 {
  return (timestamps[timestampsOffset + a] - timestamps[timestampsOffset + b]) +
    (timestampsLow[timestampsLowOffset + a] - timestampsLow[timestampsLowOffset + b]);
}

fn isTimeNonDecreasing(a: u32, b: u32) -> bool {
  let aHigh = timestamps[timestampsOffset + a];
  let bHigh = timestamps[timestampsOffset + b];
  return aHigh > bHigh ||
    (aHigh == bHigh && timestampsLow[timestampsLowOffset + a] >= timestampsLow[timestampsLowOffset + b]);
}
`;default:return`
fn timeDifferenceRows(a: u32, b: u32) -> f32 {
  return timestamps[timestampsOffset + a] - timestamps[timestampsOffset + b];
}

fn isTimeNonDecreasing(a: u32, b: u32) -> bool {
  return timestamps[timestampsOffset + a] >= timestamps[timestampsOffset + b];
}
`}}function d(e){return`
const TRACK_COUNT: u32 = ${e}u;
const NO_TRACK: u32 = 0xffffffffu;

fn findTrack(row: u32) -> u32 {
  var low = 0u;
  var high = TRACK_COUNT;
  loop {
    if (low >= high) {
      break;
    }
    let middle = (low + high) / 2u;
    if (trackOffsets[trackOffsetsOffset + middle] <= row) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low == 0u || row >= trackOffsets[trackOffsetsOffset + TRACK_COUNT]) {
    return NO_TRACK;
  }
  return low - 1u;
}`}function f(e=!0,t){let r=`${t===void 0?`
fn getStepDistance(row: u32) -> f32 {
  let deltaX = positions[positionsOffset + 2u * row] - positions[positionsOffset + 2u * (row - 1u)];
  let deltaY = positions[positionsOffset + 2u * row + 1u] - positions[positionsOffset + 2u * (row - 1u) + 1u];
  let magnitude = max(abs(deltaX), abs(deltaY));
  // Above 2^63 the sum of two squares can overflow. Below 2^-63 even the
  // larger square can be subnormal. Scale by exact powers of two in those ranges.
  var scale: f32;
  if (magnitude > ${n(2**63)}) {
    scale = ${n(2**-65)};
  } else if (magnitude > 0.0 && magnitude < ${n(2**-63)}) {
    scale = ${n(2**86)};
  } else {
    return sqrt(deltaX * deltaX + deltaY * deltaY);
  }
  let scaledX = deltaX * scale;
  let scaledY = deltaY * scale;
  return sqrt(scaledX * scaledX + scaledY * scaledY) / scale;
}
`:`${a}
fn getStepPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn getStepDistance(row: u32) -> f32 {
  return geodesicHaversineDistance(getStepPosition(row - 1u), getStepPosition(row), ${n(t)});
}
`}

fn getStepDuration(row: u32) -> f32 {
  return timeDifferenceRows(row, row - 1u);
}
`;return e?`${r}
fn isSlowStep(row: u32) -> bool {
  let stepDuration = getStepDuration(row);
  let stepDistance = getStepDistance(row);
  return isTimeNonDecreasing(row, row - 1u) &&
    (stepDistance == 0.0 || stepDistance < parameters[parametersOffset] * stepDuration);
}`:r}function p(e,t){let n=!!(t.runStartFlags&&t.runEndFlags&&t.parameters);if(3+ +!!t.timestampsLow+(n?3:0)+ +!!t.stepDistances+ +!!t.stepSpeeds<=s||!n)return[m(e,t)];let{runStartFlags:r,runEndFlags:i,parameters:a,...o}=t,c=[];return(t.stepDistances||t.stepSpeeds)&&c.push(m(e,o)),c.push(m(e,{id:`${t.id}-runs`,positions:t.positions,timestamps:t.timestamps,timestampsLow:t.timestampsLow,trackOffsets:t.trackOffsets,parameters:a,geodesicRadius:t.geodesicRadius,runStartFlags:r,runEndFlags:i})),c}function m(e,n){let r=n.trackOffsets.length-1,i=!!(n.runStartFlags&&n.runEndFlags&&n.parameters),a=[{name:`positions`,view:n.positions,type:`f32`,access:`read`},...l(n),{name:`trackOffsets`,view:n.trackOffsets,type:`u32`,access:`read`}];return i&&a.push({name:`parameters`,view:n.parameters,type:`f32`,access:`read`}),n.stepDistances&&a.push({name:`stepDistances`,view:n.stepDistances,type:`f32`,access:`read_write`}),n.stepSpeeds&&a.push({name:`stepSpeeds`,view:n.stepSpeeds,type:`f32`,access:`read_write`}),i&&a.push({name:`runStartFlags`,view:n.runStartFlags,type:`u32`,access:`read_write`},{name:`runEndFlags`,view:n.runEndFlags,type:`u32`,access:`read_write`}),t(e,{id:n.id,operation:o,variant:`steps`,bindings:a,invocationCount:n.positions.length,declarations:`${d(r)}
${u(c(n))}
${f(i,n.geodesicRadius)}`,body:`
  var stepDistance = 0.0;
  var stepSpeed = 0.0;
  var runStart = 0u;
  var runEnd = 0u;
  let track = findTrack(index);
  if (track != NO_TRACK) {
    let trackStart = trackOffsets[trackOffsetsOffset + track];
    let trackEnd = trackOffsets[trackOffsetsOffset + track + 1u];
    if (index > trackStart) {
      stepDistance = getStepDistance(index);
      let stepDuration = getStepDuration(index);
      if (stepDuration > 0.0) {
        stepSpeed = stepDistance / stepDuration;
      }
      ${i?`if (isSlowStep(index)) {
        let previousSlow = index - 1u > trackStart && isSlowStep(index - 1u);
        let nextSlow = index + 1u < trackEnd && isSlowStep(index + 1u);
        runStart = select(1u, 0u, previousSlow);
        runEnd = select(1u, 0u, nextSlow);
      }`:``}
    }
  }
  ${n.stepDistances?`stepDistances[stepDistancesOffset + index] = stepDistance;`:``}
  ${n.stepSpeeds?`stepSpeeds[stepSpeedsOffset + index] = stepSpeed;`:``}
  ${i?`runStartFlags[runStartFlagsOffset + index] = runStart;
  runEndFlags[runEndFlagsOffset + index] = runEnd;`:``}`})}function h(e,n){let i=n.trackOffsets.length-1,a=[{name:`positions`,view:n.positions,type:`f32`,access:`read`},...l(n),{name:`trackOffsets`,view:n.trackOffsets,type:`u32`,access:`read`}];for(let[e,t]of[[`stepSpeeds`,n.stepSpeeds],[`stepHeadings`,n.stepHeadings],[`stepAccelerations`,n.stepAccelerations]])t&&a.push({name:e,view:t,type:`f32`,access:`read_write`});return t(e,{id:n.id,operation:o,variant:`step-columns`,bindings:a,invocationCount:n.positions.length,declarations:`${d(i)}
${u(c(n))}
${f(!1,n.geodesicRadius)}
${r}

fn getStepSpeed(row: u32) -> f32 {
  let duration = getStepDuration(row);
  if (duration > 0.0) {
    return getStepDistance(row) / duration;
  }
  return 0.0;
}`,body:`
  var speed = 0.0;
  var heading = 0.0;
  var acceleration = 0.0;
  let track = findTrack(index);
  if (track != NO_TRACK) {
    let trackStart = trackOffsets[trackOffsetsOffset + track];
    if (index > trackStart) {
      speed = getStepSpeed(index);
      ${n.geodesicRadius===void 0?`let deltaX = positions[positionsOffset + 2u * index] - positions[positionsOffset + 2u * (index - 1u)];
      let deltaY = positions[positionsOffset + 2u * index + 1u] - positions[positionsOffset + 2u * (index - 1u) + 1u];
      if (deltaX != 0.0 || deltaY != 0.0) {
        // deltaX is -0.0 for a due north or south step from x = +0 to x = -0 (FX-17).
        heading = guardedAtan2(deltaY, deltaX);
      }`:`if (getStepDistance(index) > 0.0) {
        // The planar convention (counterclockwise from east) applied to the initial bearing
        // (clockwise from north): atan2(cos(bearing), sin(bearing)) = pi / 2 - bearing, wrapped.
        let bearing = geodesicInitialBearingDegrees(getStepPosition(index - 1u), getStepPosition(index)) * GEODESIC_DEGREES_TO_RADIANS;
        // sin(bearing) is -0.0 for a bearing of -0.0 (due north with a longitude step of -0.0).
        heading = guardedAtan2(cos(bearing), sin(bearing));
      }`}
      let duration = getStepDuration(index);
      if (index - 1u > trackStart && duration > 0.0) {
        acceleration = (speed - getStepSpeed(index - 1u)) / duration;
      }
    }
  }
  ${n.stepSpeeds?`stepSpeeds[stepSpeedsOffset + index] = speed;`:``}
  ${n.stepHeadings?`stepHeadings[stepHeadingsOffset + index] = heading;`:``}
  ${n.stepAccelerations?`stepAccelerations[stepAccelerationsOffset + index] = acceleration;`:``}`})}function g(e,n){let r=n.trackOffsets.length-1,i=[...l(n),{name:`trackOffsets`,view:n.trackOffsets,type:`u32`,access:`read`}];return n.averageSpeeds&&n.trackLengths&&i.push({name:`trackLengths`,view:n.trackLengths,type:`f32`,access:`read`}),n.trackDurations&&i.push({name:`trackDurations`,view:n.trackDurations,type:`f32`,access:`read_write`}),n.averageSpeeds&&i.push({name:`averageSpeeds`,view:n.averageSpeeds,type:`f32`,access:`read_write`}),t(e,{id:n.id,operation:o,variant:`finalize`,bindings:i,invocationCount:r,declarations:u(c(n)),body:`
  let trackStart = trackOffsets[trackOffsetsOffset + index];
  let trackEnd = trackOffsets[trackOffsetsOffset + index + 1u];
  var trackDuration = 0.0;
  if (trackEnd >= trackStart + 2u) {
    trackDuration = timeDifferenceRows(trackEnd - 1u, trackStart);
  }
  ${n.trackDurations?`trackDurations[trackDurationsOffset + index] = trackDuration;`:``}
  ${n.averageSpeeds?`var averageSpeed = 0.0;
  if (trackDuration > 0.0) {
    averageSpeed = trackLengths[trackLengthsOffset + index] / trackDuration;
  }
  averageSpeeds[averageSpeedsOffset + index] = averageSpeed;`:``}`})}function _(e,n){return t(e,{id:n.id,operation:o,variant:`row-ids`,bindings:[{name:`rowIds`,view:n.rowIds,type:`u32`,access:`read_write`},{name:`runIndices`,view:n.runIndices,type:`u32`,access:`read_write`}],invocationCount:Math.max(n.rowCount,n.runCapacity),declarations:`const ROW_COUNT: u32 = ${n.rowCount}u;
const RUN_CAPACITY: u32 = ${n.runCapacity}u;`,body:`
  if (index < ROW_COUNT) {
    rowIds[rowIdsOffset + index] = index;
  }
  if (index < RUN_CAPACITY) {
    runIndices[runIndicesOffset + index] = index;
  }`})}function v(e,n){let r=l(n),i=u(c(n)),a=[{name:`runStarts`,view:n.runStarts,type:`u32`,access:`read`},{name:`runEnds`,view:n.runEnds,type:`u32`,access:`read`},{name:`runCountIn`,view:n.runCount,type:`u32`,access:`read`}],f=[{name:`trackOffsets`,view:n.trackOffsets,type:`u32`,access:`read`}],p=[{name:`qualifyFlags`,view:n.qualifyFlags,type:`u32`,access:`read_write`},{name:`runTracks`,view:n.runTracks,type:`u32`,access:`read_write`}],m=[{name:`parameters`,view:n.parameters,type:`f32`,access:`read`}],h=`
  var flag = 0u;
  if (index < runCountIn[runCountInOffset]) {
    let firstStepRow = runStarts[runStartsOffset + index];
    let lastStepRow = runEnds[runEndsOffset + index];
    if (timeDifferenceRows(lastStepRow, firstStepRow - 1u) >= parameters[parametersOffset + 1u]) {
      flag = 1u;
    }
  }`,g={operation:o,invocationCount:n.runCapacity},_=d(n.trackOffsets.length-1),v=[...a,...r,...m,...f,...p];return v.length<=s?[t(e,{...g,id:n.id,variant:`qualify`,bindings:v,declarations:`${_}\n${i}`,body:`${h}
  var track = NO_TRACK;
  if (flag == 1u) {
    track = findTrack(runStarts[runStartsOffset + index]);
  }
  qualifyFlags[qualifyFlagsOffset + index] = flag;
  runTracks[runTracksOffset + index] = track;`})]:[t(e,{...g,id:n.id,variant:`qualify`,bindings:[...a,...r,...m,p[0]],declarations:i,body:`${h}
  qualifyFlags[qualifyFlagsOffset + index] = flag;`}),t(e,{...g,id:`${n.id}-tracks`,variant:`qualify-tracks`,bindings:[a[0],a[2],...f,{name:`qualifyFlags`,view:n.qualifyFlags,type:`u32`,access:`read`},p[1]],declarations:_,body:`
  var track = NO_TRACK;
  if (index < runCountIn[runCountInOffset] && qualifyFlags[qualifyFlagsOffset + index] == 1u) {
    track = findTrack(runStarts[runStartsOffset + index]);
  }
  runTracks[runTracksOffset + index] = track;`})]}function y(e,n){return t(e,{id:n.id,operation:o,variant:`centroid-offsets`,bindings:[{name:`runStarts`,view:n.runStarts,type:`u32`,access:`read`},{name:`runEnds`,view:n.runEnds,type:`u32`,access:`read`},{name:`runCountIn`,view:n.runCount,type:`u32`,access:`read`},{name:`centroidOffsets`,view:n.centroidOffsets,type:`u32`,access:`read_write`}],invocationCount:n.runCapacity,declarations:`const ROW_COUNT: u32 = ${n.rowCount}u;
const RUN_CAPACITY: u32 = ${n.runCapacity}u;`,body:`
  var segmentStart = ROW_COUNT;
  var segmentEnd = ROW_COUNT;
  if (index < runCountIn[runCountInOffset]) {
    segmentStart = runStarts[runStartsOffset + index] - 1u;
    segmentEnd = runEnds[runEndsOffset + index] + 1u;
  }
  centroidOffsets[centroidOffsetsOffset + 2u * index] = segmentStart;
  centroidOffsets[centroidOffsetsOffset + 2u * index + 1u] = segmentEnd;
  if (index == 0u) {
    centroidOffsets[centroidOffsetsOffset + 2u * RUN_CAPACITY] = ROW_COUNT;
  }`})}function b(e,n){return t(e,{id:n.id,operation:o,variant:`split-positions`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`xs`,view:n.xs,type:`f32`,access:`read_write`},{name:`ys`,view:n.ys,type:`f32`,access:`read_write`}],invocationCount:n.positions.length,body:`
  xs[xsOffset + index] = positions[positionsOffset + 2u * index];
  ys[ysOffset + index] = positions[positionsOffset + 2u * index + 1u];`})}function x(e,n){let r=[],i=[{name:`stopTotalIn`,view:n.stopTotal,type:`u32`,access:`read`},{name:`qualifiedRuns`,view:n.qualifiedRuns,type:`u32`,access:`read`},{name:`runStarts`,view:n.runStarts,type:`u32`,access:`read`},{name:`runEnds`,view:n.runEnds,type:`u32`,access:`read`}],a=`const CAPACITY: u32 = ${n.capacity}u;`,s=`
  let count = min(stopTotalIn[stopTotalInOffset], CAPACITY);
  let isStop = index < count;
  var run = 0u;
  if (isStop) {
    run = qualifiedRuns[qualifiedRunsOffset + index];
  }`,d=[{name:`stopTotalIn`,view:n.stopTotal,type:`u32`,access:`read`},{name:`qualifiedRuns`,view:n.qualifiedRuns,type:`u32`,access:`read`},{name:`runTracks`,view:n.runTracks,type:`u32`,access:`read`},{name:`idsOut`,view:n.ids,type:`u32`,access:`read_write`}];return n.startRows&&d.push({name:`runStarts`,view:n.runStarts,type:`u32`,access:`read`}),n.endRows&&d.push({name:`runEnds`,view:n.runEnds,type:`u32`,access:`read`}),n.startRows&&d.push({name:`startRowsOut`,view:n.startRows,type:`u32`,access:`read_write`}),n.endRows&&d.push({name:`endRowsOut`,view:n.endRows,type:`u32`,access:`read_write`}),r.push(t(e,{id:n.id,operation:o,variant:`stop-gather`,bindings:d,invocationCount:n.capacity,declarations:a,body:`${s}
  idsOut[idsOutOffset + index] = select(0xffffffffu, runTracks[runTracksOffset + run], isStop);
  ${n.startRows?`startRowsOut[startRowsOutOffset + index] = select(0xffffffffu, runStarts[runStartsOffset + run] - 1u, isStop);`:``}
  ${n.endRows?`endRowsOut[endRowsOutOffset + index] = select(0xffffffffu, runEnds[runEndsOffset + run], isStop);`:``}`})),n.durations&&r.push(t(e,{id:`${n.id}-durations`,operation:o,variant:`stop-durations`,bindings:[...i,...l(n),{name:`durationsOut`,view:n.durations,type:`f32`,access:`read_write`}],invocationCount:n.capacity,declarations:`${a}
${u(c(n))}`,body:`${s}
  var stopDuration = 0.0;
  if (isStop) {
    stopDuration = timeDifferenceRows(runEnds[runEndsOffset + run], runStarts[runStartsOffset + run] - 1u);
  }
  durationsOut[durationsOutOffset + index] = stopDuration;`})),n.centroids&&n.sumsX&&n.sumsY&&r.push(t(e,{id:`${n.id}-centroids`,operation:o,variant:`stop-centroids`,bindings:[...i,{name:`sumsX`,view:n.sumsX,type:`f32`,access:`read`},{name:`sumsY`,view:n.sumsY,type:`f32`,access:`read`},{name:`centroidsOut`,view:n.centroids,type:`f32`,access:`read_write`}],invocationCount:n.capacity,declarations:a,body:`${s}
  var centroid = vec2<f32>(0.0, 0.0);
  if (isStop) {
    let rowCount = f32(runEnds[runEndsOffset + run] - runStarts[runStartsOffset + run] + 2u);
    centroid = vec2<f32>(sumsX[sumsXOffset + 2u * run], sumsY[sumsYOffset + 2u * run]) / rowCount;
  }
  centroidsOut[centroidsOutOffset + 2u * index] = centroid.x;
  centroidsOut[centroidsOutOffset + 2u * index + 1u] = centroid.y;`})),r}function S(t,n){return[e(t,{id:n.id,operation:o,segmentCount:n.output.length,input:n.input,segmentOffsets:n.segmentOffsets,output:n.output,reduction:n.operation})]}export{b as a,x as c,l as d,c as f,_ as i,S as l,g as n,h as o,u as p,v as r,p as s,y as t,d as u};