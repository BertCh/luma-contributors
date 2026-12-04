import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./pointcloud-norm-comparison-wgsl-DglO8EwC.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{N as a,T as o,_ as s,j as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as u,c as d,o as f,r as p,t as m}from"./pointcloud-grid-index-Q_wrDRH7.js";import{a as h,i as g,n as _}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{a as v}from"./pointcloud-limits-D7Eoz48I.js";import{a as y,t as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as x}from"./pointcloud-neighbor-capacity-Bw3OWR4O.js";import{u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";function C(e){return w(`gpu-pointcloud-neighborhoods`,e),new Float32Array([e.radius,e.radius**2,...e.supportBounds?.minimum??[0,0,0],...e.supportBounds?.maximum??[0,0,0],+!!e.supportBounds])}function w(t,n){l(t,`radius`,n.radius),e(t,n.radius>0&&Math.fround(n.radius**2)>0&&Number.isFinite(Math.fround(n.radius**2)),`radius must be positive with a finite nonzero float32 square`),n.supportBounds&&e(t,n.supportBounds.minimum.every((e,t)=>Number.isFinite(Math.fround(e))&&Math.fround(e)<Math.fround(n.supportBounds.maximum[t]))&&n.supportBounds.maximum.every(e=>Number.isFinite(Math.fround(e))),`supportBounds must hold finite float32 minimum values below the maximum values`)}var T=[`gridParameters`,`parameters`,`id`,`positions`,`queryRows`,`supportBounds`,`radius`,`capacity`,`strategy`,`grid`,`output`],E=[`indices`,`squaredDistances`,`counts`,`status`],D=[`origin`,`cellSize`,`dimensions`],O=[`minimum`,`maximum`],k=class{id;props;neighbors;constructor(t){let n=i(t,T),r=n.grid&&i(n.grid,D),l=n.supportBounds&&i(n.supportBounds,O),u=Object.freeze({...n,...r&&{grid:Object.freeze({...r,origin:Object.freeze([...r.origin]),dimensions:Object.freeze([...r.dimensions])})},...l&&{supportBounds:Object.freeze({minimum:Object.freeze([...l.minimum]),maximum:Object.freeze([...l.maximum])})},...n.output&&{output:i(n.output,E)}});this.id=u.id??`gpu-pointcloud-neighborhoods`,o(this.id,u,{positions:{required:!0,viewType:`data`,formats:[`float32x3`]},queryRows:{required:!1,viewType:`data`,formats:[`uint32`]},"output.indices":{required:!0,viewType:`data`,formats:[`uint32`]},"output.squaredDistances":{required:!0,viewType:`data`,formats:[`float32`]},"output.counts":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status":{required:!1,viewType:`data`,formats:[`uint32`]}}),e(this.id,u.output!==void 0&&u.output!==null,`output must be given`);let p=u.queryRows?.length??u.positions.length,m=u.strategy===`cooperative-wide`,h=m?256:64,_=u.capacity??x(this.id,p,u.output.indices.length,h);this.props=Object.freeze({...u,capacity:_}),d(this.id,u.gridParameters),e(this.id,!u.gridParameters||!!u.grid,`gridParameters requires grid`),e(this.id,u.strategy===void 0||u.strategy===`serial`||u.strategy===`cooperative`||m,`strategy must be 'serial', 'cooperative' or 'cooperative-wide'`),s(this.id,`capacity`,_,1,h),m&&s(this.id,`query count x capacity`,p*_,0,b),w(this.id,u);for(let[e,t,n]of[[`positions`,u.positions,`float32x3`],[`queryRows`,u.queryRows,`uint32`],[`indices`,u.output.indices,`uint32`],[`squaredDistances`,u.output.squaredDistances,`float32`],[`counts`,u.output.counts,`uint32`],[`status`,u.output.status,`uint32`],[`parameters`,u.parameters,`float32`]])t&&c(t,[n],`${this.id} ${e}`);u.parameters&&a(this.id,`parameters`,u.parameters,9);let y={positions:u.positions,queryRows:u.queryRows,parameters:u.parameters,gridParameters:u.gridParameters},S={indices:u.output.indices,squaredDistances:u.output.squaredDistances,counts:u.output.counts,status:u.output.status};g(this.id,y,S,u.parameters||u.gridParameters?[{inputs:u.gridParameters?{}:y,outputs:{indices:u.output.indices,squaredDistances:u.output.squaredDistances,counts:u.output.counts}},...u.output.status?[{inputs:{...y,counts:u.output.counts},outputs:{status:u.output.status}}]:[]]:[{inputs:y,outputs:S}]),u.gridParameters&&s(this.id,`runtime-grid packed neighbor words`,p*(2*_+1),0,b),a(this.id,`indices`,u.output.indices,p*_),a(this.id,`squaredDistances`,u.output.squaredDistances,u.output.indices.length),a(this.id,`counts`,u.output.counts,p),u.output.status&&a(this.id,`status`,u.output.status,p),u.supportBounds&&e(this.id,!!u.output.status,`supportBounds requires a status view`),e(this.id,!u.parameters||!!u.output.status,`parameters requires a status view (runtime supportBounds report status bit 4 there)`),u.grid?(f(this.id,`grid`,u.grid),e(this.id,Number.isFinite(Math.fround(u.radius/u.grid.cellSize)),`radius divided by grid.cellSize must be finite in float32`)):e(this.id,p*u.positions.length<=v,`queries x positions is ${p*u.positions.length}, above the ${v} limit of a search without an index; pass grid`);let{status:C}=u.output;if(C){let e=u.queryRows?Object.freeze({kind:`explicit`,queryRows:u.queryRows}):Object.freeze({kind:`identity`});this.neighbors=Object.freeze({...u.output,status:C,positions:u.positions,capacity:_,radius:u.parameters??u.radius,queryOrder:e})}}get outputNeighbors(){return e(this.id,this.neighbors!==void 0,`outputNeighbors requires output.status`),this.neighbors}getCommandNodes(e){let{positions:n,radius:i,capacity:a,grid:o,output:{indices:s,squaredDistances:c,counts:l,status:d}}=this.props,f=this.props.parameters,g=this.props.gridParameters,v=!!(f||g);y(e,this.id,{positions:n,indices:s,squaredDistances:c,counts:l,status:d,parameters:f,gridParameters:g,queryRows:this.props.queryRows}),o&&u(e,this.id,n,o.dimensions,g),g&&h(e,this.id,{"runtime-grid neighborhood scratch":l.length*(2*a+1)*4});let b=f?`readParameters(0u)`:S(i),x=f?`readParameters(1u)`:S(i*i),C=[],w=g?r(e,`${this.id}-packed-neighbors`,`uint32`,l.length*(2*a+1)):void 0,T=this.props.strategy===`cooperative`||this.props.strategy===`cooperative-wide`,E=Math.min(128,2**Math.floor(Math.log2(1024/a))),D={},O=``,k=``,M=m,N=T?`for (var candidateRound = 0u; candidateRound < ${Math.ceil(n.length/E)}u; candidateRound++) {
    let candidate = candidateRound * ${E}u + localInvocationIndex;
    if (candidate >= ${n.length}u) { continue; }`:`for (var candidate = 0u; candidate < ${n.length}u; candidate++) {`,P=`}`;if(o){let t=p(e,`${this.id}-grid`,n,o,!1,`north`,g,!0);C.push(...t.nodes),D={sortedIndices:t.sortedIndices,cellOffsets:t.offsets},O=t.declarations,k=`let coordinate=${t.getCoordinate()};`,M+=` && (${t.inside})`;let r=f||g?`i32(min(ceil(getScaledQuotient(${b},${g?`readGridParameters(3u)`:Math.fround(o.cellSize)},1.0,0))+1.0,${Math.max(...o.dimensions)}.0))`:Math.min(Math.ceil(i/o.cellSize)+1,Math.max(...o.dimensions));N=`let center=vec3i(floor(coordinate));
let lower=max(center-vec3i(${r}),vec3i(0));
let upper=min(center+vec3i(${r}),vec3i(${o.dimensions.map(e=>e-1).join(`,`)}));
for (var depth=lower.z; depth<=upper.z; depth++) {
 for (var row=lower.y; row<=upper.y; row++) {
  for (var column=lower.x; column<=upper.x; column++) {
   let cell=(u32(depth)*${o.dimensions[1]}u+u32(row))*${o.dimensions[0]}u+u32(column);
   ${T?`let cellBegin = readCellOffsets(cell);
   let cellLength = readCellOffsets(cell + 1u) - cellBegin;
   let candidateRounds = cellLength / ${E}u + u32(cellLength % ${E}u != 0u);
   for (var candidateRound = 0u; candidateRound < candidateRounds; candidateRound++) {
    let relativeSlot = candidateRound * ${E}u + localInvocationIndex;
    if (relativeSlot >= cellLength) { continue; }
    let slotIndex = cellBegin + relativeSlot;`:`for (var slotIndex=readCellOffsets(cell); slotIndex<readCellOffsets(cell+1u); slotIndex++) {`}
    let candidate=readSortedIndices(slotIndex);`,P=`} } } }`}return C.push(..._(e,{id:this.id,length:l.length,...T?{cooperative:{workgroupSize:E,declarations:`var<workgroup> retainedIds: array<u32, ${E*a}>;
var<workgroup> retainedDistances: array<f32, ${E*a}>;
var<workgroup> supportCounts: array<u32, ${E}>;`}}:{},inputs:{positions:n,...f?{parameters:f}:{},...g?{gridParameters:g}:{},...D,...this.props.queryRows?{queryRows:this.props.queryRows}:{}},outputs:w?{packedNeighbors:w}:{indices:s,squaredDistances:c,counts:l,...!v&&d?{status:d}:{}},modules:[t],declarations:`${O}${A()}
${!v&&this.props.supportBounds?j():``}
${w?`
fn writeIndices(row: u32, value: u32) { writePackedNeighbors((row / ${a}u) * ${2*a+1}u + row % ${a}u, value); }
fn writeSquaredDistances(row: u32, value: f32) { writePackedNeighbors((row / ${a}u) * ${2*a+1}u + ${a}u + row % ${a}u, bitcast<u32>(value)); }
fn writeCounts(row: u32, value: u32) { writePackedNeighbors(row * ${2*a+1}u + ${2*a}u, value); }`:``}`,body:`
var nearestIds: array<u32, ${a}>;
var nearestDistances: array<f32, ${a}>;
for (var slot = 0u; slot < ${a}u; slot++) {
  nearestIds[slot] = 0xffffffffu; nearestDistances[slot] = bitcast<f32>(0x7f7fffffu);
}
let queryRow = ${this.props.queryRows?`readQueryRows(index)`:`index`};
let position = readPositions(min(queryRow,${Math.max(n.length-1,0)}u));
var count = 0u;
${k}
let validQuery = queryRow < ${n.length}u && (${M});
if (validQuery) {
  ${N}
    if (candidate == queryRow) { continue; }
    let candidatePosition = readPositions(candidate);
    if (!all((bitcast<vec3u>(candidatePosition) & vec3u(0x7fffffffu)) < vec3u(0x7f800000u))) { continue; }
    let difference = candidatePosition - position;
    // An overflowing coordinate difference is larger than every legal finite-radius search.
    if (!all((bitcast<vec3u>(difference) & vec3u(0x7fffffffu)) < vec3u(0x7f800000u))) { continue; }
    let distanceSquared = dot(difference, difference);
    if (pointCloudNormKeysSeparated(distanceSquared, ${x})) {
      if (distanceSquared > ${x}) { continue; }
    } else if (comparePointCloudNorms(candidatePosition, position, vec3f(${b}, 0.0, 0.0), vec3f(0.0)) > 0) { continue; }
    count++;
    ${T?`// Count every radius match before rejecting a noncompetitive candidate.
    if (!pointCloudNeighborBefore(candidate, distanceSquared, nearestIds[${a-1}u], nearestDistances[${a-1}u], position)) { continue; }`:``}
    var insertion = ${a}u;
    for (var slot = 0u; slot < ${a}u; slot++) {
      if (pointCloudNeighborBefore(candidate, distanceSquared, nearestIds[slot], nearestDistances[slot], position)) {
        insertion = slot; break;
      }
    }
    if (insertion < ${a}u) {
      for (var slot = ${a-1}u; slot > insertion; slot--) {
        nearestIds[slot] = nearestIds[slot - 1u]; nearestDistances[slot] = nearestDistances[slot - 1u];
      }
      nearestIds[insertion] = candidate; nearestDistances[insertion] = distanceSquared;
    }
  ${P}
}
${T?`
for (var slot = 0u; slot < ${a}u; slot++) {
  retainedIds[localInvocationIndex * ${a}u + slot] = nearestIds[slot];
  retainedDistances[localInvocationIndex * ${a}u + slot] = nearestDistances[slot];
}
supportCounts[localInvocationIndex] = count;
workgroupBarrier();
for (var mergeStride = 1u; mergeStride < ${E}u; mergeStride *= 2u) {
  if (localInvocationIndex % (mergeStride * 2u) == 0u) {
    let firstStart = localInvocationIndex * ${a}u;
    let secondStart = (localInvocationIndex + mergeStride) * ${a}u;
    var firstSlot = 0u;
    var secondSlot = 0u;
    // Read complete inputs into lane-private output before writing shared storage in place.
    for (var slot = 0u; slot < ${a}u; slot++) {
      let firstDistance = retainedDistances[firstStart + min(firstSlot, ${a-1}u)];
      let firstId = retainedIds[firstStart + min(firstSlot, ${a-1}u)];
      let secondDistance = retainedDistances[secondStart + min(secondSlot, ${a-1}u)];
      let secondId = retainedIds[secondStart + min(secondSlot, ${a-1}u)];
      let takeFirst = secondSlot == ${a}u ||
        (firstSlot < ${a}u && (firstId == secondId || pointCloudNeighborBefore(firstId, firstDistance, secondId, secondDistance, position)));
      nearestIds[slot] = select(secondId, firstId, takeFirst);
      nearestDistances[slot] = select(secondDistance, firstDistance, takeFirst);
      firstSlot += u32(takeFirst);
      secondSlot += u32(!takeFirst);
    }
    for (var slot = 0u; slot < ${a}u; slot++) {
      retainedIds[firstStart + slot] = nearestIds[slot];
      retainedDistances[firstStart + slot] = nearestDistances[slot];
    }
    supportCounts[localInvocationIndex] += supportCounts[localInvocationIndex + mergeStride];
  }
  workgroupBarrier();
}
if (localInvocationIndex != 0u) { return; }
count = supportCounts[0];
`:``}
writeCounts(index, count);
${!v&&d?`if (queryRow >= ${n.length}u) { writeStatus(index, 1u); }
else { writeStatus(index,select(1u,0u,validQuery)|select(0u,2u,count>${a}u)${this.props.supportBounds?`|select(4u,0u,pointCloudSupportContainsSphere(position, vec3f(${this.props.supportBounds.minimum.map(S).join(`,`)}), vec3f(${this.props.supportBounds.maximum.map(S).join(`,`)}), ${b}))`:``}); }`:``}
for (var slot = 0u; slot < ${a}u; slot++) {
  writeIndices(index * ${a}u + slot, nearestIds[slot]);
  writeSquaredDistances(index * ${a}u + slot, nearestDistances[slot]);
}`})),w&&C.push(..._(e,{id:`${this.id}-unpack`,length:l.length,inputs:{packedNeighbors:w},outputs:{indices:s,squaredDistances:c,counts:l},body:`let base = index * ${2*a+1}u;
writeCounts(index, readPackedNeighbors(base + ${2*a}u));
for (var slot = 0u; slot < ${a}u; slot++) {
  writeIndices(index * ${a}u + slot, readPackedNeighbors(base + slot));
  writeSquaredDistances(index * ${a}u + slot, bitcast<f32>(readPackedNeighbors(base + ${a}u + slot)));
}`})),v&&d&&C.push(..._(e,{id:`${this.id}-status`,length:l.length,inputs:{positions:n,counts:l,...f?{parameters:f}:{},...g?{gridParameters:g}:{},...this.props.queryRows?{queryRows:this.props.queryRows}:{}},outputs:{status:d},modules:[t],declarations:O+j(),body:`let queryRow = ${this.props.queryRows?`readQueryRows(index)`:`index`};
let position = readPositions(min(queryRow,${Math.max(n.length-1,0)}u));
${k}
let validQuery = queryRow < ${n.length}u && (${M});
if (queryRow >= ${n.length}u) { writeStatus(index, 1u); return; }
${f?`let lower = vec3f(readParameters(2u), readParameters(3u), readParameters(4u));
let upper = vec3f(readParameters(5u), readParameters(6u), readParameters(7u));
let supported = readParameters(8u) == 0.0 || pointCloudSupportContainsSphere(position, lower, upper, ${b});`:`let supported = ${this.props.supportBounds?`pointCloudSupportContainsSphere(position, vec3f(${this.props.supportBounds.minimum.map(S).join(`,`)}), vec3f(${this.props.supportBounds.maximum.map(S).join(`,`)}), ${b})`:`true`};`}
writeStatus(index, select(1u, 0u, validQuery) | select(0u, 2u, readCounts(index) > ${a}u) | select(4u, 0u, supported));`})),C}};function A(){return`
${n}
fn pointCloudNeighborBefore(firstId: u32, firstDistance: f32, secondId: u32, secondDistance: f32, query: vec3f) -> bool {
  if (firstId == 0xffffffffu) { return false; }
  if (secondId == 0xffffffffu) { return true; }
  if (pointCloudNormKeysSeparated(firstDistance, secondDistance)) { return firstDistance < secondDistance; }
  let comparison = comparePointCloudNorms(readPositions(firstId), query, readPositions(secondId), query);
  return comparison < 0 || (comparison == 0 && firstId < secondId);
}`}function j(){return`
fn pointCloudMarginContainsRadius(maximum: f32, minimum: f32, radius: f32) -> bool {
  let margin = maximum - minimum;
  // This separated case also handles a positive overflowing margin without fp64 overflow.
  if (margin >= radius * 2.0) { return true; }
  if (margin < 0.0) { return false; }
  let exactMargin = sub_fp64(vec2f(maximum, 0.0), vec2f(minimum, 0.0));
  return exactMargin.x > radius || (exactMargin.x == radius && exactMargin.y >= 0.0);
}
fn pointCloudSupportContainsSphere(position: vec3f, lower: vec3f, upper: vec3f, radius: f32) -> bool {
  for (var axis = 0u; axis < 3u; axis++) {
    if (!pointCloudMarginContainsRadius(position[axis], lower[axis], radius) ||
        !pointCloudMarginContainsRadius(upper[axis], position[axis], radius)) { return false; }
  }
  return true;
}`}export{C as n,k as t};