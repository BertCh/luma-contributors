import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,o as n}from"./prediction-covariance-DcPzDAd4.js";import{t as r}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{d as i,g as a,h as o}from"./construction-snapshot-DoJVhTks.js";import{n as s,t as c}from"./temporal-context-xddVhAJD.js";import{b as l,s as u}from"./spatial-context-DmS4L1rK.js";import{C as d,D as f,F as p,_ as m,j as h,u as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as y,s as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as x,t as S}from"./graph-chunk-groups-Dy8Uitqd.js";import{s as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as w}from"./gpu-prediction-utils-C-tbUrS-.js";import{p as T,r as ee}from"./wgsl-common-BKrfDSni.js";import{n as te}from"./equilibrated-solve-wgsl-BSumuJHj.js";import{t as ne}from"./gpu-reduction-3lRYdrui.js";import{n as re}from"./point-neighbor-grid-index-VRPoS6gn.js";import{n as ie}from"./define-run-CmSjKmXo.js";import{c as E}from"./pointer-overlay-BrluZLp7.js";import{r as ae}from"./rain-BPTWkQeX.js";import{a as D,n as oe,o as O,t as k}from"./surface-DkZ_rHAp.js";import{$r as A}from"./entry-preview-BpX85BBF.js";function se(t,n){let r=new Map;for(let[e,t]of Object.entries(n))for(let[n,i]of g(t).entries()){if(i.length===0)continue;let t=i.buffer.defaultBuffer?p(i.buffer.defaultBuffer):i.buffer,a=r.get(t)??[];a.push({name:`output.${e} chunk ${n}`,offset:i.byteOffset,end:i.byteOffset+i.length*i.rowByteLength}),r.set(t,a)}for(let n of r.values()){n.sort((e,t)=>e.offset-t.offset);for(let r=1;r<n.length;r++){let i=n[r-1],a=n[r];e(t,i.end<=a.offset,`${i.name} and ${a.name} byte ranges must not overlap`)}}}var j=32,ce=3,le=1e-5,ue=2**-62,M=`${w({observations:4})}
fn isUsableObservation(row: u32) -> bool {
  let observation = read_observations(row);
  return observation.w > 0.0 && isFiniteValue(observation.x) && isFiniteValue(observation.y) && observation.y >= 0.0;
}`;function N(e){return`
const GRID_SIDE: u32 = ${e}u;
const EXTENT_OFFSET: u32 = ${j}u;
const CELL_SLACK: f32 = ${ce}.0;
const RELATIVE_SLACK: f32 = ${le};
const MINIMUM_PRUNABLE_DISTANCE: f32 = ${ue};
fn getAxisMinimum(axis: u32) -> f32 { return params[paramsOffset + EXTENT_OFFSET + axis * 2u]; }
fn getAxisWidth(axis: u32) -> f32 { return params[paramsOffset + EXTENT_OFFSET + axis * 2u + 1u] - getAxisMinimum(axis); }
fn getAxisScale(axis: u32) -> f32 { return select(1.0, params[paramsOffset + 26u], axis == 2u); }
fn getAxisLastCell(axis: u32) -> u32 {
  let width = getAxisWidth(axis);
  return select(0u, GRID_SIDE - 1u, isFiniteValue(width) && width > 0.0 && getAxisScale(axis) > 0.0);
}
fn getAxisCell(value: f32, axis: u32) -> u32 {
  if (getAxisLastCell(axis) == 0u) { return 0u; }
  // Scaling the numerator and denominator by searchAnisotropy cancels. Keep the raw ratio
  // to avoid overflow/underflow; bounds and pruning below use the scaled metric.
  let coordinate = (value - getAxisMinimum(axis)) / getAxisWidth(axis);
  return u32(floor(clamp(coordinate, 0.0, 1.0) * f32(GRID_SIDE - 1u)));
}
fn getAxisSlack(value: f32, axis: u32) -> f32 {
  return CELL_SLACK * getAxisWidth(axis) / f32(GRID_SIDE - 1u) + RELATIVE_SLACK * max(abs(value), max(abs(getAxisMinimum(axis)), abs(getAxisMinimum(axis) + getAxisWidth(axis))));
}
fn getAxisGap(value: f32, axis: u32, firstCell: u32, lastCell: u32) -> f32 {
  if (getAxisLastCell(axis) == 0u) { return 0.0; }
  let minimum = getAxisMinimum(axis);
  let extent = getAxisWidth(axis) / f32(GRID_SIDE - 1u);
  let lower = minimum + f32(firstCell) * extent;
  let upper = minimum + f32(lastCell + 1u) * extent;
  return max(0.0, max(lower - value, value - upper) - getAxisSlack(value, axis)) * getAxisScale(axis);
}
fn getOutsideGap(value: f32, axis: u32, firstCell: u32, lastCell: u32) -> f32 {
  let extent = getAxisWidth(axis) / f32(GRID_SIDE - 1u);
  var gap = 3.402823466e38;
  if (firstCell > 0u) { gap = min(gap, value - (getAxisMinimum(axis) + f32(firstCell) * extent)); }
  if (lastCell < getAxisLastCell(axis)) { gap = min(gap, getAxisMinimum(axis) + f32(lastCell + 1u) * extent - value); }
  if (firstCell == 0u && lastCell == getAxisLastCell(axis)) { return 3.402823466e38; }
  return max(0.0, gap - getAxisSlack(value, axis)) * getAxisScale(axis);
}`}function de(e,t){let n=t===`octant`?`var searchThreshold = 0.0;
      for (var octant = 0u; octant < 8u; octant++) {
        if (octantCounts[octant] < NEIGHBORS_PER_OCTANT) { searchThreshold = 3.402823466e38; break; }
        searchThreshold = max(searchThreshold, candidateDistance[octant * NEIGHBORS_PER_OCTANT + NEIGHBORS_PER_OCTANT - 1u]);
      }`:`var searchThreshold = 3.402823466e38;
      if (candidateCount == CANDIDATE_CAPACITY) { searchThreshold = candidateDistance[candidateCount - 1u]; }`;return`
let queryPoint = vec3<f32>(queryPosition, queryTime);
let centerCell = vec3<i32>(i32(getAxisCell(queryPoint.x, 0u)), i32(getAxisCell(queryPoint.y, 1u)), i32(getAxisCell(queryPoint.z, 2u)));
let lastCell = vec3<i32>(i32(getAxisLastCell(0u)), i32(getAxisLastCell(1u)), i32(getAxisLastCell(2u)));
let lastRing = max(max(max(centerCell.x, lastCell.x - centerCell.x), max(centerCell.y, lastCell.y - centerCell.y)), max(centerCell.z, lastCell.z - centerCell.z));
for (var ring = 0; ring <= lastRing; ring++) {
  let firstCell = max(centerCell - vec3<i32>(ring), vec3<i32>(0));
  let finalCell = min(centerCell + vec3<i32>(ring), lastCell);
  ${n}
  for (var cellTime = firstCell.z; cellTime <= finalCell.z; cellTime++) {
    for (var cellRow = firstCell.y; cellRow <= finalCell.y; cellRow++) {
      let edgePlane = abs(cellTime - centerCell.z) == ring || abs(cellRow - centerCell.y) == ring;
      for (var side = 0u; side < 2u; side++) {
        var firstColumn = firstCell.x;
        var finalColumn = finalCell.x;
        if (edgePlane) {
          if (side == 1u) { continue; }
        } else {
          let column = select(centerCell.x - ring, centerCell.x + ring, side == 1u);
          if (column < firstCell.x || column > finalCell.x) { continue; }
          firstColumn = column;
          finalColumn = column;
        }
        for (var cellColumn = firstColumn; cellColumn <= finalColumn; cellColumn++) {
        let gapX = getAxisGap(queryPoint.x, 0u, u32(cellColumn), u32(cellColumn));
        let gapY = getAxisGap(queryPoint.y, 1u, u32(cellRow), u32(cellRow));
        let gapTime = getAxisGap(queryPoint.z, 2u, u32(cellTime), u32(cellTime));
        if (max(max(gapX, gapY), gapTime) > max(searchThreshold * (1.0 + RELATIVE_SLACK), MINIMUM_PRUNABLE_DISTANCE)) { continue; }
        if (max(gapX, gapY) > max(searchRadius, MINIMUM_PRUNABLE_DISTANCE) || gapTime > max(maximumTimeLag * searchAnisotropy, MINIMUM_PRUNABLE_DISTANCE)) { continue; }
        let cell = u32(cellColumn) + GRID_SIDE * (u32(cellRow) + GRID_SIDE * u32(cellTime));
        let firstSlot = cellOffsets[cellOffsetsOffset + cell];
        let finalSlot = cellOffsets[cellOffsetsOffset + cell + 1u];
        for (var indexSlot = firstSlot; indexSlot < finalSlot; indexSlot++) {
          let sample = sortedRows[sortedRowsOffset + indexSlot];
          ${e}
        }
        }
      }
    }
  }
  ${n.replaceAll(`searchThreshold`,`finalThreshold`)}
  let outsideGap = min(min(getOutsideGap(queryPoint.x, 0u, u32(firstCell.x), u32(finalCell.x)), getOutsideGap(queryPoint.y, 1u, u32(firstCell.y), u32(finalCell.y))), getOutsideGap(queryPoint.z, 2u, u32(firstCell.z), u32(finalCell.z)));
  if (outsideGap > max(finalThreshold * (1.0 + RELATIVE_SLACK), MINIMUM_PRUNABLE_DISTANCE)) { break; }
}`}function P(e,t,n,r,a,o){let s=n.length,c=[],l=i(e,`${t}-cell-keys`,`uint32`,s);for(let o=0;o<3;o++){let u=i(e,`${t}-axis-${o}`,`float32`,s),d=e.createDataView(a.buffer,{format:`float32`,byteOffset:a.byteOffset+(j+o*2)*Float32Array.BYTES_PER_ELEMENT,length:2});c.push(C(e,{id:`${t}-extract-${o}`,operation:`GPUSpaceTimeKriging`,bindings:[{name:`geometry`,view:n,type:`f32`,access:`read`},{name:`observations`,view:r,type:`f32`,access:`read`},{name:`coordinates`,view:u,type:`f32`,access:`read_write`},{name:`validity`,view:l,type:`u32`,access:`read_write`}],invocationCount:s,declarations:`${T}\n${M}`,body:`let point = vec3<f32>(geometry[index * 3u], geometry[index * 3u + 1u], geometry[index * 3u + 2u]);
let usable = isUsableObservation(index) && isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z);
coordinates[index] = select(0.0, point[${o}u], usable);
validity[index] = select(0u, 1u, usable);`})),c.push(...new ne({id:`${t}-reduce-${o}`,input:u,mask:l,output:d,operation:`extent`}).getCommandNodes(e))}let u=i(e,`${t}-source-rows`,`uint32`,s);c.push(C(e,{id:`${t}-keys`,operation:`GPUSpaceTimeKriging`,bindings:[{name:`geometry`,view:n,type:`f32`,access:`read`},{name:`observations`,view:r,type:`f32`,access:`read`},{name:`params`,view:a,type:`f32`,access:`read`},{name:`cellKeys`,view:l,type:`u32`,access:`read_write`},{name:`sourceRows`,view:u,type:`u32`,access:`read_write`}],invocationCount:s,declarations:`${T}\n${M}\n${N(o)}`,body:`let point = vec3<f32>(geometry[index * 3u], geometry[index * 3u + 1u], geometry[index * 3u + 2u]);
sourceRows[index] = index;
var key = GRID_SIDE * GRID_SIDE * GRID_SIDE;
if (isUsableObservation(index) && isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z)) {
  key = getAxisCell(point.x, 0u) + GRID_SIDE * (getAxisCell(point.y, 1u) + GRID_SIDE * getAxisCell(point.z, 2u));
}
cellKeys[index] = key;`}));let d=re(e,{id:`${t}-grid`,rowCount:s,cellKeys:l,sourceRows:u,cellCount:o**3});return c.push(...d.nodes),{nodes:c,cellOffsets:d.cellOffsets,sortedRows:d.sortedRows}}function F(e,t,r,i,a,o,s,c,l,u){let{props:d,neighborCount:f,neighborSearch:p,neighborsPerOctant:m,stagedCandidateCount:h,gridSide:g}=t,_=!!u,v=+(d.mode===`ordinary`),y=p===`octant`?8*m:p===`staged`?h:f,b=[{name:`geometry`,view:a,type:`f32`,access:`read`},{name:`observations`,view:d.observations,type:`f32`,access:`read`},{name:`queryGeometry`,view:o,type:`f32`,access:`read`},{name:`params`,view:s,type:`f32`,access:`read`},...u?[{name:`cellOffsets`,view:u.cellOffsets,type:`u32`,access:`read`},{name:`sortedRows`,view:u.sortedRows,type:`u32`,access:`read`}]:[],{name:`results`,view:c,type:`f32`,access:`read_write`},{name:`statuses`,view:l,type:`u32`,access:`read_write`}],x=`  let observation = read_observations(sample);
  let position = read_positions(sample);
  let sampleTime = geometry[sample * 3u + 2u];
  if (!(observation.w > 0.0) || !isFiniteValue(observation.x) || !isFiniteValue(observation.y) || observation.y < 0.0 || !isFiniteValue(position.x) || !isFiniteValue(position.y) || !isFiniteValue(sampleTime)) { continue; }
  let spatialLag = distance(position, queryPosition);
  let timeLag = abs(sampleTime - queryTime);
  if (!(spatialLag <= searchRadius) || !(timeLag <= maximumTimeLag)) { continue; }
  let scaledTime = searchAnisotropy * timeLag;
  let metric = sqrt(spatialLag * spatialLag + scaledTime * scaledTime);
  ${p===`octant`?`let offset = position - queryPosition;
  let octant = select(0u, 1u, offset.x < 0.0) + select(0u, 2u, offset.y < 0.0) + select(0u, 4u, sampleTime < queryTime);
  octantCounts[octant] = insertCandidate(octant * NEIGHBORS_PER_OCTANT, NEIGHBORS_PER_OCTANT, octantCounts[octant], sample, metric);`:`candidateCount = insertCandidate(0u, CANDIDATE_CAPACITY, candidateCount, sample, metric);`}`,C=p===`octant`?`var cursors: array<u32, 8>;
for (var slot = 0u; slot < NEIGHBOR_COUNT; slot++) {
  var chosen = 8u;
  for (var octant = 0u; octant < 8u; octant++) {
    if (cursors[octant] >= octantCounts[octant]) { continue; }
    if (chosen == 8u) { chosen = octant; continue; }
    let current = octant * NEIGHBORS_PER_OCTANT + cursors[octant];
    let best = chosen * NEIGHBORS_PER_OCTANT + cursors[chosen];
    if (candidateDistance[current] < candidateDistance[best] || (candidateDistance[current] == candidateDistance[best] && candidateRow[current] < candidateRow[best])) { chosen = octant; }
  }
  if (chosen == 8u) { break; }
  neighbors[retained] = candidateRow[chosen * NEIGHBORS_PER_OCTANT + cursors[chosen]];
  cursors[chosen] += 1u;
  retained += 1u;
}`:p===`staged`?`var selectedCovariance: array<f32, ${f}>;
for (var slot = 0u; slot < candidateCount; slot++) {
  let sample = candidateRow[slot];
  let position = read_positions(sample);
  let sampleTime = geometry[sample * 3u + 2u];
  let covarianceValue = spaceTimeCovariance(distance(position, queryPosition), abs(sampleTime - queryTime), all(position == queryPosition), sampleTime == queryTime);
  if (!isFiniteValue(covarianceValue)) { return; }
  var insertion = retained;
  for (var other = 0u; other < retained; other++) { if (covarianceValue > selectedCovariance[other]) { insertion = other; break; } }
  if (insertion >= NEIGHBOR_COUNT) { continue; }
  var shift = min(retained, NEIGHBOR_COUNT - 1u);
  loop { if (shift <= insertion) { break; } selectedCovariance[shift] = selectedCovariance[shift - 1u]; neighbors[shift] = neighbors[shift - 1u]; shift--; }
  selectedCovariance[insertion] = covarianceValue; neighbors[insertion] = sample; retained = min(retained + 1u, NEIGHBOR_COUNT);
}`:`for (var slot = 0u; slot < candidateCount; slot++) { neighbors[slot] = candidateRow[slot]; retained += 1u; }`;return S(e,{id:r,operation:`GPUSpaceTimeKriging`,variant:`${d.mode}-${p}`,bindings:b,invocationCount:i,workgroupSize:32,declarations:`${w({observations:4},[`results`])}
${ee}
${T}
${te(f+v)}
${n()}
const NEIGHBOR_COUNT: u32 = ${f}u;
const DRIFT_COUNT: u32 = ${v}u;
fn read_positions(row: u32) -> vec2<f32> { return vec2<f32>(geometry[row * 3u], geometry[row * 3u + 1u]); }
fn read_queries(row: u32) -> vec2<f32> { return vec2<f32>(queryGeometry[row * 3u], queryGeometry[row * 3u + 1u]); }
${_?N(g):``}
const CANDIDATE_CAPACITY: u32 = ${y}u;
${p===`octant`?`const NEIGHBORS_PER_OCTANT: u32 = ${m}u;`:``}
var<private> candidateDistance: array<f32, ${y}>;
var<private> candidateRow: array<u32, ${y}>;
fn insertCandidate(base: u32, capacity: u32, count: u32, row: u32, metric: f32) -> u32 {
  var insertion = count;
  for (var slot = 0u; slot < count; slot++) { if (metric < candidateDistance[base + slot] || (metric == candidateDistance[base + slot] && row < candidateRow[base + slot])) { insertion = slot; break; } }
  if (insertion >= capacity) { return count; }
  var shift = min(count, capacity - 1u);
  loop { if (shift <= insertion) { break; } candidateDistance[base + shift] = candidateDistance[base + shift - 1u]; candidateRow[base + shift] = candidateRow[base + shift - 1u]; shift--; }
  candidateDistance[base + insertion] = metric; candidateRow[base + insertion] = row;
  return min(count + 1u, capacity);
}`,body:`
if (index >= arrayLength(&queryGeometry) / 3u) { return; }
write_results(index, vec4<f32>(getNaN(), getNaN(), 0.0, 0.0));
statuses[statusesOffset + index] = 1u;
if (!loadSpaceTimeCovariance()) { return; }
let covarianceScale = params[paramsOffset];
let searchRadius = params[paramsOffset + 24u];
let maximumTimeLag = params[paramsOffset + 25u];
let searchAnisotropy = params[paramsOffset + 26u];
let queryPosition = read_queries(index);
let queryTime = queryGeometry[index * 3u + 2u];
if (!isFiniteValue(queryPosition.x) || !isFiniteValue(queryPosition.y) || !isFiniteValue(queryTime)) { return; }
var candidateCount = 0u;
${p===`octant`?`var octantCounts: array<u32, 8>;`:``}
${_?de(x,p):`for (var sample = 0u; sample < arrayLength(&geometry) / 3u; sample++) { ${x} }`}
var neighbors: array<u32, ${f}>;
var retained = 0u;
${C}
if (retained == 0u || retained < DRIFT_COUNT) { return; }
var crossValues: array<f32, ${f}>;
for (var row = 0u; row < retained; row++) {
  let position = read_positions(neighbors[row]);
  let observation = read_observations(neighbors[row]);
  let sampleTime = geometry[neighbors[row] * 3u + 2u];
  for (var column = 0u; column < retained; column++) {
    let otherPosition = read_positions(neighbors[column]);
    let otherTime = geometry[neighbors[column] * 3u + 2u];
    matrix[row * SYSTEM_CAPACITY + column] = spaceTimeCovariance(distance(position, otherPosition), abs(sampleTime - otherTime), all(position == otherPosition), sampleTime == otherTime) / covarianceScale;
  }
  matrix[row * SYSTEM_CAPACITY + row] += observation.y / covarianceScale;
  let crossValue = spaceTimeCovariance(distance(position, queryPosition), abs(sampleTime - queryTime), all(position == queryPosition), sampleTime == queryTime);
  crossValues[row] = crossValue; right[row] = crossValue / covarianceScale;
  for (var column = 0u; column < DRIFT_COUNT; column++) {
    matrix[row * SYSTEM_CAPACITY + retained + column] = 1.0;
    matrix[(retained + column) * SYSTEM_CAPACITY + row] = 1.0;
  }
}
for (var column = 0u; column < DRIFT_COUNT; column++) {
  right[retained + column] = 1.0;
  for (var other = 0u; other < DRIFT_COUNT; other++) { matrix[(retained + column) * SYSTEM_CAPACITY + retained + other] = 0.0; }
}
statuses[statusesOffset + index] = 2u;
if (!solveSystem(retained + DRIFT_COUNT)) { results[resultsOffset + index * 4u + 2u] = pivotRatio; return; }
let mean = params[paramsOffset + 27u];
var prediction = ${v?`0.0`:`mean`};
var variance = spaceTimeCovariance(0.0, 0.0, true, true);
let varianceScale = max(variance, 1e-20);
for (var row = 0u; row < retained; row++) {
  let observation = read_observations(neighbors[row]);
  prediction += solution[row] * (observation.x ${v?``:`- mean`});
  variance -= solution[row] * crossValues[row];
}
for (var column = 0u; column < DRIFT_COUNT; column++) { variance -= solution[retained + column] * covarianceScale; }
if (!isFiniteValue(prediction) || !isFiniteValue(variance) || variance < -1e-4 * varianceScale) { return; }
write_results(index, vec4<f32>(prediction, max(variance, 0.0), pivotRatio, f32(retained)));
statuses[statusesOffset + index] = 0u;`})}var I=32,L=1048576,R=1073741808,z=64,B=8,V=2,H=128,fe=16,pe=512,U=64,me=5,he=1073741808,ge=[`id`,`mode`,`neighborCount`,`neighborSearch`,`neighborsPerOctant`,`observations`,`output`,`parameters`,`positions`,`queries`,`queryTemporalContext`,`queryTimes`,`sampleIndex`,`spatialContext`,`stagedCandidateCount`,`temporalContext`,`times`],_e=[`values`,`status`],ve=class{id;props;neighborCount;neighborSearch;neighborsPerOctant;stagedCandidateCount;queryCount;temporalContext;sampleIndex;gridSide;estimatedCommandNodeCount;queryChunks;constructor(t){let n=r(t,ge,_e);this.props=n,this.id=n.id??`space-time-kriging`;let{id:i}=this;l(i,n.spatialContext,{...u,measure:`distance`});let a={encodings:[`float32-relative`]};this.temporalContext=s(i,n.temporalContext,a),n.queryTemporalContext&&(s(i,n.queryTemporalContext,a),c(i,n.temporalContext,n.queryTemporalContext)),this.neighborCount=n.neighborCount??16,this.neighborSearch=n.neighborSearch??`metric`,this.neighborsPerOctant=n.neighborsPerOctant??Math.ceil(this.neighborCount/8),this.stagedCandidateCount=n.stagedCandidateCount??2*this.neighborCount,this.queryCount=n.queries.length,e(i,[`auto`,`brute-force`,`grid`].includes(n.sampleIndex??`auto`),`sampleIndex must be 'auto', 'brute-force' or 'grid'`),this.sampleIndex=n.sampleIndex===`grid`||(n.sampleIndex??`auto`)===`auto`&&n.positions.length>4096?`grid`:`brute-force`,m(i,`positions.length`,n.positions.length,1,this.sampleIndex===`grid`?R:L),m(i,`neighborCount`,this.neighborCount,1,I),m(i,`queryCount`,this.queryCount,0),m(i,`neighborsPerOctant`,this.neighborsPerOctant,1,B),m(i,`stagedCandidateCount`,this.stagedCandidateCount,this.neighborCount,z),e(i,[`metric`,`octant`,`staged`].includes(this.neighborSearch),`neighborSearch must be 'metric', 'octant' or 'staged'`),e(i,[`simple`,`ordinary`].includes(n.mode),`mode must be 'simple' or 'ordinary'`),e(i,n.times.length===n.positions.length,`times.length must equal positions.length`),e(i,n.observations.length===n.positions.length,`observations.length must equal positions.length`),m(i,`parameters.length`,n.parameters.length,28),h(n.positions,[`float32x2`],`${i} positions`),h(n.times,[`float32`],`${i} times`),h(n.observations,[`float32x4`],`${i} observations`),h(n.parameters,[`float32`],`${i} parameters`);let o=g(n.queryTimes),d=g(n.output.values),f=g(n.output.status),p=g(n.queries);e(i,o.length===p.length&&d.length===p.length&&f.length===p.length,`queryTimes and output chunk counts must match queries`),this.queryChunks=p.map((t,n)=>{let r={queries:t,queryTimes:o[n],values:d[n],status:f[n]};return m(i,`queries chunk ${n} length`,t.length,0,he),e(i,r.queryTimes.length===t.length,`queryTimes chunk lengths must match queries`),e(i,r.values.length>=t.length&&r.status.length>=t.length,`output chunk capacities must cover queries`),e(i,n===p.length-1||r.values.length===t.length&&r.status.length===t.length,`non-final output chunk lengths must match queries; spare capacity is allowed only in the final chunk`),h(r.queries,[`float32x2`],`${i} queries`),h(r.queryTimes,[`float32`],`${i} queryTimes`),h(r.values,[`float32x4`],`${i} output.values`),h(r.status,[`uint32`],`${i} output.status`),r}),e(i,p.reduce((e,t)=>e+t.length,0)===this.queryCount,`queries.length must equal its chunk total`),v(i,[n.output.values,n.output.status],[n.positions,n.times,n.observations,n.queries,n.queryTimes,n.parameters]),se(i,n.output),this.gridSide=Math.max(V,Math.min(H,Math.ceil(Math.cbrt(n.positions.length/fe))));let y=this.queryChunks.filter(e=>e.queries.length>0).length;this.estimatedCommandNodeCount=y===0?0:4*y+3+(this.sampleIndex===`grid`?pe:0),_(i,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:r}=this;f(n,t,[r.positions,r.times,r.observations,r.parameters,r.queries,r.queryTimes,r.output.values,r.output.status]),y(t,n,{positions:r.positions,times:r.times,observations:r.observations,parameters:r.parameters});let s=this.queryChunks.filter(e=>e.queries.length>0);for(let e of s)y(t,n,e);let c=Math.max(0,...s.map(e=>e.queries.length)),l=r.positions.length,u=this.gridSide**3,p=[[`sample geometry`,l*12],[`query geometry`,c*12],[`query values`,c*16],[`query status`,c*4],[`private parameters`,160],[`chunk parameter slot`,20],...this.sampleIndex===`grid`?[[`axis coordinates, keys, sorted keys and row IDs`,l*4],[`small bitonic sort scratch`,l<=256?2**Math.ceil(Math.log2(l))*4:0],[`extent reduction partials`,Math.ceil(l/256)*8],[`cell counts and offsets`,(u+1)*4],[`radix sort histograms`,Math.ceil(l/256)*16*4]]:[]];for(let[e,r]of p)d(t.device,n,String(e),Math.max(Number(r),4),`reduce sample count or query chunk length`);if(m(n,`chunk parameter buffer byteLength`,s.length*U*4,0,t.device.limits.maxBufferSize),e(n,t.device.limits.maxStorageBuffersPerShaderStage>=(this.sampleIndex===`grid`?8:6),`sampleIndex ${this.sampleIndex} requires at least ${this.sampleIndex===`grid`?8:6} storage bindings`),x(t,n,this.sampleIndex===`grid`?8:6,32),s.length===0)return[];let h=i(t,`${n}-geometry`,`float32x3`,l),g=i(t,`${n}-parameters`,`float32`,40),_=[C(t,{id:`${n}-pack-samples`,operation:`GPUSpaceTimeKriging`,invocationCount:l,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},{name:`times`,view:r.times,type:`f32`,access:`read`},{name:`geometry`,view:h,type:`f32`,access:`read_write`}],body:`geometry[index * 3u] = positions[positionsOffset + index * 2u]; geometry[index * 3u + 1u] = positions[positionsOffset + index * 2u + 1u]; geometry[index * 3u + 2u] = times[timesOffset + index];`}),C(t,{id:`${n}-pack-parameters`,operation:`GPUSpaceTimeKriging`,invocationCount:28,bindings:[{name:`sourceParameters`,view:r.parameters,type:`f32`,access:`read`},{name:`params`,view:g,type:`f32`,access:`read_write`}],body:`params[index] = sourceParameters[sourceParametersOffset + index];`})],v=this.sampleIndex===`grid`?P(t,n,h,r.observations,g,this.gridSide):void 0;v&&_.push(...v.nodes);let w=new Uint32Array(s.length*U);for(let[e,t]of s.entries())w.set([t.queries.length,a(t.queries),a(t.queryTimes),a(t.values),a(t.status)],e*U);let T=b(t,`${n}-chunks`,w);_.push(...T.nodes);for(let[e,r]of s.entries()){let a=`${n}-chunk-${e}`,s=t.createDataView(T.parameters.buffer,{format:`uint32`,length:me,byteOffset:e*U*4}),c=i(t,`${a}-geometry`,`float32x3`,r.queries.length),l=i(t,`${a}-values`,`float32x4`,r.queries.length),u=i(t,`${a}-status`,`uint32`,r.queries.length),d=(e,n)=>{let r=o(e);return t.createDataView(e.buffer,{format:n,byteOffset:r.offset,length:r.size/4})};_.push(S(t,{id:`${a}-pack`,operation:`GPUSpaceTimeKriging`,invocationCount:r.queries.length,workgroupSize:32,bindings:[{name:`queries`,view:d(r.queries,`float32`),type:`f32`,access:`read`},{name:`queryTimes`,view:d(r.queryTimes,`float32`),type:`f32`,access:`read`},{name:`chunkParameters`,view:s,type:`u32`,access:`read`},{name:`queryGeometry`,view:c,type:`f32`,access:`read_write`}],body:`if (index >= chunkParameters[0u]) { return; }
queryGeometry[index * 3u] = queries[chunkParameters[1u] + index * 2u];
queryGeometry[index * 3u + 1u] = queries[chunkParameters[1u] + index * 2u + 1u];
queryGeometry[index * 3u + 2u] = queryTimes[chunkParameters[2u] + index];`})),_.push(F(t,this,`${a}-predict`,r.queries.length,h,c,g,l,u,v));for(let[e,n,i,o,c]of[[`values`,l,r.values,4,3],[`status`,u,r.status,1,4]]){let l=e===`values`?`f32`:`u32`;_.push(S(t,{id:`${a}-publish-${e}`,operation:`GPUSpaceTimeKriging`,invocationCount:r.queries.length,workgroupSize:32,bindings:[{name:`sourceValues`,view:n,type:l,access:`read`},{name:`chunkParameters`,view:s,type:`u32`,access:`read`},{name:`outputValues`,view:d(i,e===`values`?`float32`:`uint32`),type:l,access:`read_write`}],body:`if (index >= chunkParameters[0u]) { return; }
for (var component = 0u; component < ${o}u; component++) { outputValues[chunkParameters[${c}u] + index * ${o}u + component] = sourceValues[index * ${o}u + component]; }`}))}}return _}},W=300,ye=16,G=44,K=40,q=32,J=20,Y=86400,be=.1,xe=.05,Se=.5/Y,Ce={unit:`second`,epoch:0n,encoding:`float32-relative`,axis:{kind:`irregular`}},X={parameter:A[0]},Z={parameter:A[1],logarithmic:!0},Q=.95;function $(e){return{type:`separable`,sill:1,spatial:{model:`exponential`,nugget:.1,sill:.9,range:e.spatialRange},temporal:{model:`exponential`,nugget:.050000000000000044,sill:Q,range:e.temporalRange*Y}}}function we({random:e,world:t}){let n=ae(e,t,W),r={...n.panel,y0:.5},i={x0:n.panel.x0,y0:.08,x1:n.panel.x0+.36*n.mapWidth,y1:.44},a={...n,panel:r},o={x0:0,y0:0,x1:t.width,y1:1},s={x0:0,y0:0,x1:a.mapWidth,y1:1},c=new Float32Array(3520);for(let e=0;e<1760;e++)c[e*2]=(e%G+.5)*(a.mapWidth/G),c[e*2+1]=(Math.floor(e/G)+.5)/K;let l=new Float32Array(W*2*4),u=new Float32Array(W*4),d=new Float32Array(W*2),f=[];for(let e=0;e<W;e++)for(let t=0;t<2;t++){let n=t===0?a.previousResiduals[e]:a.residuals[e],r=t*W+e;l.set([n,xe,0,+!!Number.isFinite(n)],r*4),u.set([a.positions[e*2],a.positions[e*2+1]],r*2),d[r]=t*Y,Number.isFinite(n)&&f.push(Math.abs(n))}f.sort((e,t)=>e-t);let p=k(a.panel,q,J),m=k(i,G,K),h=new Float32Array(640);for(let e=0;e<h.length;e++){let t=X.parameter.min+(e%q+.5)/q*(X.parameter.max-X.parameter.min),n=(Math.floor(e/q)+.5)/J,{min:r,max:i}=Z.parameter,a=r*(i/r)**+n,o=Math.min(Math.abs(t),Math.abs(t-1));h[e]=o===0?1:Q*Math.exp(-3*o/a)}return{...a,mapMesh:k(s,G,K),varianceMesh:m,padRectangle:o,varianceRectangle:i,panelMesh:p,correlation:h,queries:c,observations:l,samplePositions:u,times:d,amplitude:f[Math.floor(f.length*.7)]??1}}function Te(e,n){let r=1760,i=e.allocate(`query-times`,`float32`,r),a=e.allocate(`parameters`,`float32`,28),o=e.allocate(`predictions`,`float32x4`,r);return e.graph.add(new ve({temporalContext:Ce,positions:e.upload(`sample-positions`,`float32x2`,n.samplePositions).view,times:e.upload(`sample-times`,`float32`,n.times).view,observations:e.upload(`observations`,`float32x4`,n.observations).view,queries:e.upload(`queries`,`float32x2`,n.queries).view,queryTimes:i.view,mode:`simple`,parameters:a.view,neighborCount:ye,neighborSearch:`metric`,output:{values:o.view,status:e.allocate(`status`,`uint32`,r).view}})),{outputs:{predictions:o,stationPositions:e.upload(`station-positions`,`float32x2`,n.positions),previousValues:e.upload(`previous-residuals`,`float32`,n.previousResiduals),currentValues:e.upload(`residuals`,`float32`,n.residuals),mapPositions:e.upload(`map-positions`,`float32x2`,n.mapMesh.positions),mapIndices:e.upload(`map-indices`,`uint32`,n.mapMesh.indices),mapOwners:e.upload(`map-owners`,`uint32`,n.mapMesh.owners),panelPositions:e.upload(`panel-positions`,`float32x2`,n.panelMesh.positions),panelIndices:e.upload(`panel-indices`,`uint32`,n.panelMesh.indices),variancePositions:e.upload(`variance-positions`,`float32x2`,n.varianceMesh.positions),varianceIndices:e.upload(`variance-indices`,`uint32`,n.varianceMesh.indices),varianceOwners:e.upload(`variance-owners`,`uint32`,n.varianceMesh.owners),panelOwners:e.upload(`panel-owners`,`uint32`,n.panelMesh.owners),correlation:e.upload(`correlation`,`float32`,n.correlation)},update:e=>{i.write(new Float32Array(r).fill(e.queryTime*Y)),a.write(t({covariance:$(e),searchAnisotropy:Se,mean:0}))}}}var Ee=ie({parameters:A,caption:`Space-time kriging of Helene log rainfall residuals (Carolinas, two days) at a query time; right: temporal correlation over (queryTime, temporalRange).`,createInputs:we,build:Te,async afterRun({outputs:e,upload:t}){let n=await e.predictions.buffer.readAsync(),r=new Float32Array(n.buffer,n.byteOffset,7040);return{prediction:t(`prediction`,`float32`,Float32Array.from({length:1760},(e,t)=>r[t*4])),variance:t(`variance`,`float32`,Float32Array.from({length:1760},(e,t)=>r[t*4+1]))}},interaction:oe({hint:`query time and temporal range`,rectangle:({inputs:e})=>e.padRectangle,x:X,y:Z,decorate(e,{inputs:t}){let{panel:n}=t,r=e=>{let t=O(n,X,Z,e,Z.parameter.min);return{shape:`line`,from:t,to:[t[0],n.y1],dashed:!0}},i=e.queryTime<.5?0:1;return{glyphs:[D(n),D(t.varianceRectangle),r(0),r(1),{shape:`crosshair`,at:O(n,X,Z,e.queryTime,e.temporalRange)}],spotlight:null,readout:`queryTime ${E(e.queryTime,2)} d · range ${E(e.temporalRange,1)} d · day ${i}`}}}),draw:({inputs:e,outputs:t,values:n,extra:r})=>[{layer:`polygons`,context:!0,positions:t.panelPositions,indices:t.panelIndices,owners:t.panelOwners,values:t.correlation,triangleCount:e.panelMesh.triangleCount,ramp:`sequential`,range:[0,1]},...r?[{layer:`polygons`,positions:t.mapPositions,indices:t.mapIndices,owners:t.mapOwners,values:r.prediction,triangleCount:e.mapMesh.triangleCount,ramp:`diverging`,range:[-e.amplitude,e.amplitude]},{layer:`polygons`,positions:t.variancePositions,indices:t.varianceIndices,owners:t.varianceOwners,values:r.variance,triangleCount:e.varianceMesh.triangleCount,ramp:`sequential`,range:[be,1]}]:[],{layer:`dots`,context:!0,positions:t.stationPositions,values:n.queryTime<.5?t.previousValues:t.currentValues,ramp:`diverging`,range:[-e.amplitude,e.amplitude],radius:4.5}]});export{Ee as default};