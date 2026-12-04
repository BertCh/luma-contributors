import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,N as a,O as o,_ as s,j as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{_ as d,d as f,g as p,n as m,t as h,u as g}from"./voxelization-kernels-TXSgzFnu.js";import{b as _}from"./spatial-context-DmS4L1rK.js";import{d as v,n as y,r as b}from"./construction-snapshot-DoJVhTks.js";import{i as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as S}from"./raster-storage-preflight-7PdhsIKy.js";import{n as C}from"./define-run-CmSjKmXo.js";import{qs as w}from"./entry-preview-BpX85BBF.js";var T=1024,E=4194304,D=1048576,O=33554432;function k(e={}){let t=`getGPUVolumeOccupancyFusionParameterValues`,{freeLogOdds:n=-.5,occupiedLogOdds:r=1,maximumLogOdds:i=4}=e,a=1/T;return u(t,`freeLogOdds`,n,-1,-.0009765625),u(t,`occupiedLogOdds`,r,a,1),u(t,`maximumLogOdds`,i,a,32),Uint32Array.from([-n,r,i],e=>Math.round(e*T))}var A=`
${d}

override MAXIMUM_CELL_VISITS: u32;
const NO_CROSSING_AXIS: u32 = 3u;

struct OccupancyRay {
  start: vec3f,
  endpoint: vec3f,
  gridOrigin: vec3f,
  voxelSize: f32,
  direction: vec3i,
}

fn compareCrossings(ray: OccupancyRay, first: vec2u, second: vec2u) -> i32 {
  if (first.x == second.x) {
    return (i32(first.y) - i32(second.y)) * ray.direction[first.x];
  }
  let axes = vec2u(first.x, second.x);
  let start = vec2f(ray.start[axes.x], ray.start[axes.y]);
  let endpoint = vec2f(ray.endpoint[axes.x], ray.endpoint[axes.y]);
  let origin = vec2f(ray.gridOrigin[axes.x], ray.gridOrigin[axes.y]);
  let planes = vec2f(f32(first.y), f32(second.y));
  // The crossing-time numerator is (plane - start) cross (endpoint - start).
  // The shared orientation evaluates the reversed cross product. Both axes move,
  // so the sign of their direction product accounts for the two denominators.
  let signOrder = ray.direction[axes.x] * ray.direction[axes.y];
  let orientation = orientVoxelGridProjection(start, endpoint, origin, ray.voxelSize, planes);
  return -signOrder * orientation;
}

fn compareRayPlane(ray: OccupancyRay, position: vec3f, crossing: vec2u) -> i32 {
  let axis = crossing.x;
  return compareVoxelPlane(position[axis], ray.gridOrigin[axis], ray.voxelSize, f32(crossing.y));
}

fn getEntryCrossing(ray: OccupancyRay, dimensions: vec3u) -> vec2u {
  var entry = vec2u(NO_CROSSING_AXIS, 0u);
  for (var axis = 0u; axis < 3u; axis++) {
    let direction = ray.direction[axis];
    if (direction == 0) { continue; }
    let crossing = vec2u(axis, select(0u, dimensions[axis], direction < 0));
    if (compareRayPlane(ray, ray.start, crossing) * direction < 0) {
      if (entry.x == NO_CROSSING_AXIS || compareCrossings(ray, crossing, entry) > 0) {
        entry = crossing;
      }
    }
  }
  return entry;
}

// Count the integer planes at or below the point infinitesimally after entry.
// For a negative component, an exact equality belongs to the cell below that plane.
fn getInitialRayCell(ray: OccupancyRay, entry: vec2u, axis: u32, dimension: u32) -> i32 {
  let direction = ray.direction[axis];
  var low = 0u;
  var high = dimension + 1u;
  for (var search = 0u; search < 14u; search++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let plane = vec2u(axis, middle);
    var precedesCell = false;
    if (entry.x == NO_CROSSING_AXIS || direction == 0) {
      let order = compareRayPlane(ray, ray.start, plane);
      precedesCell = order > 0 || (order == 0 && direction >= 0);
    } else {
      let order = compareCrossings(ray, plane, entry);
      precedesCell = select(order > 0, order <= 0, direction > 0);
    }
    if (precedesCell) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return i32(low) - 1;
}

fn isInsideOccupancyGrid(cell: vec3i, dimensions: vec3u) -> bool {
  return all(cell >= vec3i(0)) && all(cell < vec3i(dimensions));
}

fn recordRayEvidence(ray: OccupancyRay, dimensions: vec3u, hitCell: vec3i) {
  // The hit is independent of whether the segment has positive length in the grid:
  // a surface exactly on an entering lower face still belongs to the grid.
  if (isInsideOccupancyGrid(hitCell, dimensions)) {
    let hitWord = 2u * getVolumeIndex(vec3u(hitCell)) + 1u;
    atomicAdd(&evidence[evidenceOffset + hitWord], 1u);
  }

  let entry = getEntryCrossing(ray, dimensions);
  if (entry.x != NO_CROSSING_AXIS &&
      compareRayPlane(ray, ray.endpoint, entry) * ray.direction[entry.x] <= 0) {
    return;
  }
  var cell = vec3i(
    getInitialRayCell(ray, entry, 0u, dimensions.x),
    getInitialRayCell(ray, entry, 1u, dimensions.y),
    getInitialRayCell(ray, entry, 2u, dimensions.z)
  );
  // Each iteration visits a unique in-grid cell and then crosses at least one plane.
  // contract-allow: single-invocation MAXIMUM_CELL_VISITS is width + height + depth - 2,
  // with each axis capped at 8192 and the frame's worst-case visits capped at 33554432.
  for (var visit = 0u; visit < MAXIMUM_CELL_VISITS; visit++) {
    if (!isInsideOccupancyGrid(cell, dimensions) || all(cell == hitCell)) { return; }
    let freeWord = 2u * getVolumeIndex(vec3u(cell));
    atomicAdd(&evidence[evidenceOffset + freeWord], 1u);
    let nextPlanes = vec3u(cell + max(ray.direction, vec3i(0)));
    var exitCrossing = vec2u(NO_CROSSING_AXIS, 0u);
    for (var axis = 0u; axis < 3u; axis++) {
      if (ray.direction[axis] == 0) { continue; }
      let crossing = vec2u(axis, nextPlanes[axis]);
      if (exitCrossing.x == NO_CROSSING_AXIS || compareCrossings(ray, crossing, exitCrossing) < 0) {
        exitCrossing = crossing;
      }
    }
    if (compareRayPlane(ray, ray.endpoint, exitCrossing) * ray.direction[exitCrossing.x] <= 0) {
      return;
    }
    for (var axis = 0u; axis < 3u; axis++) {
      if (ray.direction[axis] == 0) { continue; }
      if (compareCrossings(ray, vec2u(axis, nextPlanes[axis]), exitCrossing) == 0) {
        cell[axis] += ray.direction[axis];
      }
    }
  }
}
`,j=`GPUVolumeOccupancyFusion`,M=1*T,N=32*T;function P(e,i,a,o,s){let{grid:c,parameters:l,origins:u,endpoints:d,mask:f,hits:p,reset:_,output:y}=a,{logOdds:b,validity:x,status:S}=y,C=v(e,`${i}-evidence`,`uint32`,o*2),w=v(e,`${i}-diagnostics`,`uint32`,2),T=[n(e,{id:`${i}-prepare`,operation:j,invocationCount:1,bindings:[t(`parameters`,c.parameters),t(`settings`,l),t(`diagnostics`,w,`read_write`)],declarations:m,body:`
let voxelSizeBits = bitcast<u32>(getVoxelSize());
let gridValid = isFinitePosition(getOrigin()) &&
  voxelSizeBits >= 0x00800000u && voxelSizeBits < 0x7f800000u;
let evidenceMagnitudes = vec2u(settings[settingsOffset], settings[settingsOffset + 1u]);
let saturation = settings[settingsOffset + 2u];
let settingsValid = all(evidenceMagnitudes > vec2u(0u)) &&
  all(evidenceMagnitudes <= vec2u(${M}u)) &&
  saturation > 0u && saturation <= ${N}u;
diagnostics[diagnosticsOffset] = 0u;
diagnostics[diagnosticsOffset + 1u] = select(1u, 0u, gridValid && settingsValid);
`}),r(e,{id:`${i}-clear-evidence`,operation:j,view:C,type:`u32`,value:`0u`})];return u.length>0&&T.push(n(e,{id:`${i}-traverse`,operation:j,invocationCount:u.length,bindings:[t(`origins`,u),t(`endpoints`,d),...f?[t(`rayMask`,f)]:[],...p?[t(`hits`,p)]:[],t(`parameters`,c.parameters),t(`diagnostics`,w,`atomic`),t(`evidence`,C,`atomic`)],constants:{...g(c),MAXIMUM_CELL_VISITS:s},declarations:`${m}
${h}
${A}`,body:`
if (atomicLoad(&diagnostics[diagnosticsOffset + 1u]) != 0u) { return; }
${f?`if (rayMask[rayMaskOffset + index] == 0u) { return; }`:``}
let originWord = originsOffset + index * 3u;
let endpointWord = endpointsOffset + index * 3u;
let start = vec3f(origins[originWord], origins[originWord + 1u], origins[originWord + 2u]);
let endpoint = vec3f(endpoints[endpointWord], endpoints[endpointWord + 1u], endpoints[endpointWord + 2u]);
if (!isFinitePosition(start) || !isFinitePosition(endpoint)) {
  atomicAdd(&diagnostics[diagnosticsOffset], 1u);
  return;
}
let direction = vec3i(
  compareVoxelCoordinates(endpoint.x, start.x),
  compareVoxelCoordinates(endpoint.y, start.y),
  compareVoxelCoordinates(endpoint.z, start.z)
);
if (all(direction == vec3i(0))) {
  atomicAdd(&diagnostics[diagnosticsOffset], 1u);
  return;
}
let origin = getOrigin();
let voxelSize = getVoxelSize();
let dimensions = vec3u(WIDTH, HEIGHT, DEPTH);
var hitCell = vec3i(-1);
${p?`if (hits[hitsOffset + index] != 0u) {`:`{`}
  hitCell = vec3i(
    getPointVoxelAxis(endpoint.x, origin.x, voxelSize, WIDTH),
    getPointVoxelAxis(endpoint.y, origin.y, voxelSize, HEIGHT),
    getPointVoxelAxis(endpoint.z, origin.z, voxelSize, DEPTH)
  );
}
recordRayEvidence(OccupancyRay(start, endpoint, origin, voxelSize, direction), dimensions, hitCell);
`})),T.push(n(e,{id:`${i}-integrate`,operation:j,invocationCount:o,bindings:[t(`evidence`,C),t(`diagnostics`,w),t(`settings`,l),t(`logOdds`,b,`read_write`),t(`validity`,x,`read_write`)],body:`
if (diagnostics[diagnosticsOffset + 1u] != 0u) { return; }
let freeCount = evidence[evidenceOffset + index * 2u];
let hitCount = evidence[evidenceOffset + index * 2u + 1u];
let oddsWord = logOddsOffset + index;
let validityWord = validityOffset + index;
if ((freeCount | hitCount) == 0u) {
  ${_?`logOdds[oddsWord] = 0; validity[validityWord] = 0u;`:``}
  return;
}
var previous = 0;
${_?``:`if (validity[validityWord] != 0u) {
  previous = clamp(logOdds[oddsWord], -${N}, ${N});
}`}
let freeEvidence = i32(freeCount * settings[settingsOffset]);
let occupiedEvidence = i32(hitCount * settings[settingsOffset + 1u]);
let bound = i32(settings[settingsOffset + 2u]);
logOdds[oddsWord] = clamp(previous + occupiedEvidence - freeEvidence, -bound, bound);
validity[validityWord] = 1u;
`}),n(e,{id:`${i}-status`,operation:j,invocationCount:1,bindings:[t(`diagnostics`,w),t(`invalidCount`,S.invalidCount,`read_write`),t(`invalidParameters`,S.invalidParameters,`read_write`),t(`complete`,S.complete,`read_write`)],body:`
let rejected = diagnostics[diagnosticsOffset];
let badParameters = diagnostics[diagnosticsOffset + 1u];
invalidCount[invalidCountOffset] = rejected;
invalidParameters[invalidParametersOffset] = badParameters;
complete[completeOffset] = select(1u, 0u, (rejected | badParameters) != 0u);
`})),T}var F=[`invalidCount`,`invalidParameters`,`complete`],I=class{id;spatialContext;cellCount;configuration;views;maximumCellVisitsPerRay;constructor(t){let n=y(t,[`id`,`spatialContext`,`grid`,`origins`,`endpoints`,`hits`,`mask`,`parameters`,`reset`,`output`]),r=n.id??`volume-occupancy-fusion`;this.id=r,this.spatialContext=_(r,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`none`,`native`]}),e(r,n.grid!=null,`grid must be given`);let{dimensions:i,parameters:a}=y(n.grid,[`dimensions`,`parameters`]);e(r,i?.length===3,`grid.dimensions must have exactly 3 axes`);let c=Object.freeze([i[0],i[1],i[2]]);for(let[e,t]of c.entries())s(r,`grid.dimensions[${e}]`,t,1,f);let[u,d,p]=c;this.cellCount=u*d*p,o(r,`grid cell count`,this.cellCount,E),this.maximumCellVisitsPerRay=u+d+p-2,L(r,`grid.parameters`,a,`float32`,4);let{origins:m,endpoints:h,hits:g,mask:v,parameters:S,reset:C=!1}=n;L(r,`origins`,m,`float32x3`),o(r,`origins.length`,m.length,D),L(r,`endpoints`,h,`float32x3`,m.length),g!==void 0&&L(r,`hits`,g,`uint32`,m.length),v!==void 0&&L(r,`mask`,v,`uint32`,m.length),o(r,`origins.length * (grid width + height + depth - 2)`,m.length*this.maximumCellVisitsPerRay,O),L(r,`parameters`,S,`uint32`,3),e(r,typeof C==`boolean`,`reset must be a boolean`),e(r,n.output!=null,`output must be given`);let{logOdds:w,validity:T,status:k}=y(n.output,[`logOdds`,`validity`,`status`]);e(r,k!=null,`output.status must be given`);let A=b(r,k,F);L(r,`output.logOdds`,w,`sint32`,this.cellCount),L(r,`output.validity`,T,`uint32`,this.cellCount),e(r,!w.buffer.transient,`output.logOdds must use an imported nontransient buffer for replay`),e(r,!T.buffer.transient,`output.validity must use an imported nontransient buffer for replay`);for(let e of F)L(r,`output.status.${e}`,A[e],`uint32`,1);let j={"grid.parameters":a,origins:m,endpoints:h,hits:g,mask:v,parameters:S},M={"output.logOdds":w,"output.validity":T,"output.status.invalidCount":A.invalidCount,"output.status.invalidParameters":A.invalidParameters,"output.status.complete":A.complete};l(r,M,j),x(r,M),this.views=[...Object.values(j),...Object.values(M)],this.configuration={origins:m,endpoints:h,hits:g,mask:v,parameters:S,reset:C,grid:{dimensions:c,parameters:a},output:{logOdds:w,validity:T,status:A}}}getCommandNodes(e){let{id:t,configuration:n,cellCount:r,maximumCellVisitsPerRay:a}=this;return i(t,e,this.views),S(e,t,this.views.filter(e=>e&&e.length>0),{evidence:r*8,diagnostics:8}),o(t,`occupancy fusion storage binding count`,n.origins.length>0?5+Number(!!n.mask)+Number(!!n.hits):5,e.device.limits.maxStorageBuffersPerShaderStage,`device maxStorageBuffersPerShaderStage`),P(e,t,n,r,a)}};function L(e,t,n,r,i){c(n,[r],`${e} ${t}`,e),i!==void 0&&a(e,t,n,i)}var R=[40,24,3],[z,B,V]=R,H=1,U=z*B,W=15.5,G=[.5,.75],K=8;function q(e,t){let n=Math.min(z-5,Math.max(4,Math.floor(e*z))),r=Math.min(11,Math.max(2,Math.floor((1-t)*B)));return[n+.5,r+.5]}var J=C({parameters:w,caption:`Move a synthetic range sensor across a horizontal voxel slice. Rays stop at two wall sections or continue through the gap. Stronger evidence gives a deeper color.`,createInputs:({world:e})=>{let t=[],n=[];for(let e=4;e<z-4;e++){let r=e>=17&&e<=22;for(let i of[.25,.75])t.push(e+i,W,1.5),n.push(+!r)}return{targets:Float32Array.from(t),hits:Uint32Array.from(n),sensor:q(...G),worldWidth:e.width}},build(e,t){let r=t.hits.length,i=e.allocate(`origins`,`float32x3`,r),a=e.allocate(`endpoints`,`float32x3`,r),o=e.upload(`hits`,`uint32`,t.hits),s=e.upload(`grid-placement`,`float32`,p({origin:[0,0,0],voxelSize:1})),c=e.allocate(`evidence-parameters`,`uint32`,3),l=e.allocate(`log-odds`,`sint32`,U*V),u=e.allocate(`validity`,`uint32`,U*V);e.graph.add(new I({grid:{dimensions:R,parameters:s.view},origins:i.view,endpoints:a.view,hits:o.view,parameters:c.view,reset:!0,output:{logOdds:l.view,validity:u.view,status:{invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,invalidParameters:e.allocate(`invalid-parameters`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}}));let d=e.allocate(`slice-colors`,`float32x4`,U);e.graph.add({getCommandNodes:e=>[n(e,{id:`display-occupancy-slice`,operation:`VolumeOccupancyFusionDisplay`,invocationCount:U,bindings:[{name:`logOdds`,view:l.view,type:`i32`,access:`read`},{name:`validity`,view:u.view,type:`u32`,access:`read`},{name:`colors`,view:d.view,type:`f32`,access:`read_write`}],body:`
let column = index % ${z}u;
let row = ${B-1}u - index / ${z}u;
let voxel = column + row * ${z}u + ${H*U}u;
let odds = f32(logOdds[logOddsOffset + voxel]) / ${T}.0;
let shade = select(vec3f(0.05, 0.55, 0.65), vec3f(0.91, 0.37, 0.02), odds >= 0.0);
let strength = 0.25 + 0.75 * min(abs(odds) / 2.0, 1.0);
let opacity = select(0.0, strength, validity[validityOffset + voxel] != 0u);
let color = vec4f(shade * opacity, opacity);
let firstWord = colorsOffset + index * 4u;
colors[firstWord] = color.r;
colors[firstWord + 1u] = color.g;
colors[firstWord + 2u] = color.b;
colors[firstWord + 3u] = color.a;`})]});let f=new Float32Array(r*3),m=new Float32Array(t.targets),h=Math.ceil(r/K),g=new Float32Array(h*4),_=e.allocate(`sample-rays`,`float32x4`,h);return{outputs:{colors:d,lines:_},update({freeLogOdds:e,occupiedLogOdds:n}){let[o,s]=t.sensor,l=B+.5,u=(l-s)/(W-s);for(let e=0;e<r;e++){let n=e*3;f[n]=o,f[n+1]=s,f[n+2]=1.5,t.hits[e]===0&&(m[n]=o+(t.targets[n]-o)*u,m[n+1]=l)}for(let e=0;e<h;e++){let n=e*K*3;g[4*e]=o/z*t.worldWidth,g[4*e+1]=s/B,g[4*e+2]=m[n]/z*t.worldWidth,g[4*e+3]=m[n+1]/B}i.write(f),a.write(m),_.write(g),c.write(k({freeLogOdds:e,occupiedLogOdds:n}))}}},interaction:{kind:`place`,hint:`move the sensor`,rest:G,resolve(e,{inputs:t,world:n}){let r=q(e.unitX,e.unitY),i=r[0]!==t.sensor[0]||r[1]!==t.sensor[1];return t.sensor=r,{rerun:i,glyphs:[{shape:`crosshair`,at:[r[0]/z*n.width,r[1]/B]}],readout:`Sensor cell (${Math.floor(r[0])}, ${Math.floor(r[1])})`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.lines,alpha:.45},{layer:`image`,colors:e.colors,columns:z,rows:B,smoothing:!1}]});export{J as default};