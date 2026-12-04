import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t,u as n}from"./raster-grid-004g_EJ0.js";import{D as r,N as i,O as a,_ as o,j as s,l as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as u,b as d,c as f,d as p,h as m,i as h,l as g,m as _,p as v,r as y}from"./raster-band-utils-CSuUYOxG.js";import{n as b,r as x,t as S}from"./raster-grid-utils-CJiC51Z9.js";import{d as C,n as w,r as T}from"./construction-snapshot-DoJVhTks.js";import{p as ee}from"./wgsl-common-BKrfDSni.js";import{s as E,u as te}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as D}from"./walking-model-wgsl-B31klx9L.js";import{a as O,n as k}from"./raster-grid-metadata-DO6MhI3g.js";import{t as A}from"./gpu-raster-DyQ7IG51.js";import{r as j}from"./raster-storage-preflight-7PdhsIKy.js";import{t as M}from"./raster-view-validation-CV1Y_wvR.js";import{t as N}from"./raster-band-CkYV6eRc.js";import{t as P}from"./gpu-raster-grid-Czdi1kaA.js";import{n as F}from"./define-run-CmSjKmXo.js";import{M as I,N as L,V as R}from"./pointer-overlay-BrluZLp7.js";import{lt as z}from"./entry-preview-BpX85BBF.js";var B={cellSizeIndex:0,northEdgeIndex:2,basePace:4,gradeSensitivity:5,preferredGrade:6,maximumSlope:7,maximumStepHeight:8,roughnessWeight:9,surfaceClasses:10},V=B.surfaceClasses+256,H=Object.freeze({pedestrian:Object.freeze({speedKilometresPerHour:6,gradeSensitivity:3.5,preferredGrade:-.05}),wheelchair:Object.freeze({speedKilometresPerHour:4,maximumSlope:.0833,maximumStepHeight:.02}),vehicle:Object.freeze({speedKilometresPerHour:12,maximumSlope:.3}),robot:Object.freeze({speedKilometresPerHour:3,maximumStepHeight:.15})});function U(n,r,i=new Float32Array(V)){let a=`getGPUTerrainTraversabilityCostParameterValues`;g(a,i,V),O(a,r),_(a,r);let{northEdge:s,southEdge:c}=t(r);l(a,`grid.affine row 0 edge`,s),l(a,`grid.affine last row edge`,c);let u=n.profile??`pedestrian`;e(a,typeof u!=`string`||Object.hasOwn(H,u),`profile must be pedestrian, wheelchair, vehicle, robot, or a custom profile`);let d=typeof u==`string`?H[u]:u,f=d.speedKilometresPerHour,p=3.6/f;l(a,`profile.speedKilometresPerHour`,f,0),e(a,Math.fround(f)>0&&Math.fround(p)>0&&Number.isFinite(Math.fround(p)),`profile.speedKilometresPerHour must be positive and yield positive finite float32 seconds per metre`);let m=d.gradeSensitivity??0,h=d.preferredGrade??0,v=d.roughnessWeight??0;l(a,`profile.gradeSensitivity`,m,0),l(a,`profile.preferredGrade`,h),l(a,`profile.roughnessWeight`,v,0);let{maximumSlope:y,maximumStepHeight:b}=d;y!==void 0&&l(a,`profile.maximumSlope`,y,0),b!==void 0&&l(a,`profile.maximumStepHeight`,b,0);let S=n.classMultipliers??[],C=S.length;o(a,`classMultipliers.length`,C,0,256);let w=new Float32Array(C);for(let t=0;t<C;t++){let n=S[t];n!==null&&(l(a,`classMultipliers[${t}]`,n,0),e(a,Math.fround(n)>0,`classMultipliers[${t}] must be positive after float32 conversion or null for impassable`),w[t]=n)}let T=B;return x(i,r),i.set([p,m,h,y??-1,b??-1,v],T.basePace),i.fill(0,T.surfaceClasses,V),i.set(w,T.surfaceClasses),i}var W=Object.freeze(S.map(({columnOffset:e,rowOffset:t})=>Object.freeze([e,t]))),G=`GPUTerrainTraversabilityCost`,K=[`invalidCount`,`approximation`];function q(e,t,n,r,i){let{id:a,grid:o,parameters:s,output:c}=t,{width:l,height:u}=o,d=l*u,f=C(e,`${a}-log-factors`,`float32`,d),p=r.band.format,m=p===`float32`?`f32`:p===`uint32`?`u32`:`i32`,h={name:`elevationValues`,view:r.band.storage.values,type:m,access:`read`},g={name:`settings`,view:s,type:`f32`,access:`read`},_=i?[{name:`surfaceValues`,view:i.band.storage.values,type:`u32`,access:`read`},{name:`surfaceValidity`,view:i.band.validity,type:`u32`,access:`read`}]:[],v=t.cellSizeMode??`uniform`,y=B,x=e=>`settings[settingsOffset + ${e}u]`,S=v===`geographic`,w=`
fn validLimit(value: f32) -> bool {
  return isFiniteValue(value) && (value == -1.0 || value >= 0.0);
}
fn parametersValid() -> bool {
  let columnSize = ${x(y.cellSizeIndex)};
  let rowSize = ${x(y.cellSizeIndex+1)};
  let basePace = ${x(y.basePace)};
  let sensitivity = ${x(y.gradeSensitivity)};
  let roughnessWeight = ${x(y.roughnessWeight)};
  ${v===`uniform`?``:`
  let firstEdge = ${x(y.northEdgeIndex)};
  let lastEdge = ${x(y.northEdgeIndex+1)};
  // A short grid can round both edges to the same float32 latitude. Spacing is validated separately.
  if (!isFiniteValue(firstEdge) || !isFiniteValue(lastEdge)${S?` || abs(firstEdge) > 90.0 || abs(lastEdge) > 90.0`:``}) {
    return false;
  }`}
  return isFiniteValue(columnSize) && columnSize > 0.0 &&
    isFiniteValue(rowSize) && rowSize > 0.0 &&
    isFiniteValue(basePace) && basePace > 0.0 &&
    isFiniteValue(sensitivity) && sensitivity >= 0.0 &&
    isFiniteValue(${x(y.preferredGrade)}) &&
    isFiniteValue(roughnessWeight) && roughnessWeight >= 0.0 &&
    validLimit(${x(y.maximumSlope)}) &&
    validLimit(${x(y.maximumStepHeight)});
}`,T=b({width:l,height:u,cellSizeMode:v}),O=Math.fround(t.elevation.scale??1),k=te(O),A=O===0?`0.0`:O===1?`second - first`:`(second - first) * ${k}`,j=e=>m===`u32`?e:`(bitcast<u32>(${e}) ^ 0x80000000u)`,M=`
const CELL_COUNT: u32 = ${d}u;
${D}

fn getElevationRise(first: ${m}, second: ${m}) -> f32 {
  ${m===`f32`?`return ${A};`:`
  // Subtract native integer codes before conversion. Signed ranks preserve order across zero.
  let firstRank = ${j(`first`)};
  let secondRank = ${j(`second`)};
  if (secondRank >= firstRank) { return f32(secondRank - firstRank) * ${k}; }
  return -f32(firstRank - secondRank) * ${k};
  `}
}
fn exceedsLimit(value: f32, limit: f32) -> bool {
  return limit >= 0.0 && value > limit;
}
fn getLogPace(grade: f32) -> f32 {
  let base = log(${x(y.basePace)});
  let sensitivity = ${x(y.gradeSensitivity)};
  if (sensitivity == 0.0) { return base; }
  return base + getExponentialGradePenalty(grade, sensitivity, ${x(y.preferredGrade)});
}
// Factor out the larger exponent before taking the arithmetic mean in cost space.
fn getLogMean(first: f32, second: f32) -> f32 {
  let upper = max(first, second);
  return upper + log(0.5 + 0.5 * exp(min(first, second) - upper));
}`,N=[E(e,{id:`${a}-classify`,operation:G,variant:`cell-cost`,invocationCount:d,bindings:[h,{name:`elevationValidity`,view:r.band.validity,type:`u32`,access:`read`},g,..._,{name:`isotropicCost`,view:c.isotropicCost,type:`f32`,access:`read_write`},{name:`validity`,view:c.validity,type:`u32`,access:`read_write`},{name:`logFactors`,view:f,type:`f32`,access:`read_write`}],declarations:`
${T}
${w}
${M}
const WINDOW_RADIUS: i32 = ${n};

struct TerrainCell {
  elevation: ${m},
  valid: bool,
}

fn readElevation(position: vec2<i32>) -> TerrainCell {
  if (any(position < vec2<i32>(0)) || any(position >= vec2<i32>(i32(GRID_WIDTH), i32(GRID_HEIGHT)))) {
    return TerrainCell(${m}(0), false);
  }
  let index = u32(position.y) * GRID_WIDTH + u32(position.x);
  let value = elevationValues[elevationValuesOffset + index];
  let valid = elevationValidity[elevationValidityOffset + index] != 0u${m===`f32`?` && isFiniteValue(value)`:``};
  return TerrainCell(value, valid);
}

fn getAxisRise(position: vec2<i32>, direction: vec2<i32>, center: ${m}) -> f32 {
  let forward = readElevation(position + direction);
  let backward = readElevation(position - direction);
  if (forward.valid && backward.valid) { return 0.5 * getElevationRise(backward.elevation, forward.elevation); }
  if (forward.valid) { return getElevationRise(center, forward.elevation); }
  if (backward.valid) { return getElevationRise(backward.elevation, center); }
  return 0.0;
}

fn getClassMultiplier(index: u32) -> f32 {
  ${i?`let classIndex = surfaceValues[surfaceValuesOffset + index];
  if (surfaceValidity[surfaceValidityOffset + index] == 0u ||
      classIndex >= 256u) {
    return 0.0;
  }
  return settings[settingsOffset + ${y.surfaceClasses}u + classIndex];`:`return 1.0;`}
}

fn getWindowFactor(position: vec2<i32>, center: ${m}, axisRise: vec2<f32>) -> f32 {
  let stepLimit = ${x(y.maximumStepHeight)};
  let roughnessWeight = ${x(y.roughnessWeight)};
  if (stepLimit < 0.0 && roughnessWeight == 0.0) { return 1.0; }

  var squaredResiduals = 0.0;
  var sampleCount = 0u;
  for (var rowOffset = -WINDOW_RADIUS; rowOffset <= WINDOW_RADIUS; rowOffset++) {
    for (var columnOffset = -WINDOW_RADIUS; columnOffset <= WINDOW_RADIUS; columnOffset++) {
      let pixelOffset = vec2<i32>(columnOffset, rowOffset);
      let pixel = readElevation(position + pixelOffset);
      if (!pixel.valid) { continue; }
      if (roughnessWeight > 0.0) {
        let residual = getElevationRise(center, pixel.elevation) - dot(axisRise, vec2<f32>(pixelOffset));
        squaredResiduals += residual * residual;
        sampleCount++;
      }
      if (stepLimit >= 0.0) {
        // The first four offsets cover each undirected adjacent pair exactly once.
        for (var directionIndex = 0u; directionIndex < 4u; directionIndex++) {
          let nextOffset = pixelOffset + vec2<i32>(getD8ColumnOffset(directionIndex), getD8RowOffset(directionIndex));
          if (any(abs(nextOffset) > vec2<i32>(WINDOW_RADIUS))) { continue; }
          let neighbor = readElevation(position + nextOffset);
          if (neighbor.valid && abs(getElevationRise(pixel.elevation, neighbor.elevation)) > stepLimit) {
            return 0.0;
          }
        }
      }
    }
  }
  if (sampleCount == 0u) { return 1.0; }
  if (!isFiniteValue(squaredResiduals)) { return getQuietNaN(); }
  return 1.0 + roughnessWeight * sqrt(squaredResiduals / f32(sampleCount));
}

// Returns seconds per metre and a log endpoint factor. The two can fail independently.
fn evaluateCell(index: u32) -> vec2<f32> {
  let position = vec2<i32>(i32(index % GRID_WIDTH), i32(index / GRID_WIDTH));
  let center = readElevation(position);
  let classMultiplier = getClassMultiplier(index);
  let groundCellSize = getGroundCellSizeAtRowCoordinate(f32(position.y) + 0.5);
  let blocked = vec2<f32>(getQuietNaN());
  if (!center.valid || !isFiniteValue(classMultiplier) || classMultiplier <= 0.0 ||
      !isFiniteValue(groundCellSize.x) || !isFiniteValue(groundCellSize.y) ||
      groundCellSize.x <= 0.0 || groundCellSize.y <= 0.0) { return blocked; }
  let axisRise = vec2<f32>(
    getAxisRise(position, vec2<i32>(1, 0), center.elevation),
    getAxisRise(position, vec2<i32>(0, 1), center.elevation)
  );
  let grade = length(axisRise / groundCellSize);
  if (!isFiniteValue(grade) || exceedsLimit(grade, ${x(y.maximumSlope)})) {
    return blocked;
  }
  let windowFactor = getWindowFactor(position, center.elevation, axisRise);
  if (!isFiniteValue(windowFactor) || windowFactor <= 0.0) { return blocked; }
  let logFactor = log(classMultiplier) + log(windowFactor);
  let logCost = logFactor + getLogMean(getLogPace(grade), getLogPace(-grade));
  return vec2<f32>(exp(logCost), logFactor);
}`,body:`
  var result = vec2<f32>(getQuietNaN());
  if (parametersValid()) { result = evaluateCell(index); }
  let usable = isFiniteValue(result.x) && result.x > 0.0;
  isotropicCost[isotropicCostOffset + index] = select(getQuietNaN(), result.x, usable);
  validity[validityOffset + index] = u32(usable);
  logFactors[logFactorsOffset + index] = result.y;`}),E(e,{id:`${a}-edges`,operation:G,variant:`directed-edges`,invocationCount:d,bindings:[h,g,{name:`logFactors`,view:f,type:`f32`,access:`read`},{name:`directionalCosts`,view:c.directionalCosts,type:`f32`,access:`read_write`},{name:`impassableMask`,view:c.impassableMask,type:`u32`,access:`read_write`}],declarations:`
${T}
${M}
fn getDirectedCost(index: u32, direction: u32, logFactor: f32, barrier: f32) -> f32 {
  let neighbor = getD8Neighbor(index, direction);
  if (!isFiniteValue(logFactor) || neighbor == GRID_NONE) { return barrier; }
  let neighborLogFactor = logFactors[logFactorsOffset + neighbor];
  if (!isFiniteValue(neighborLogFactor)) { return barrier; }

  let distance = getD8Distance(direction, index / GRID_WIDTH);
  let rise = getElevationRise(
    elevationValues[elevationValuesOffset + index],
    elevationValues[elevationValuesOffset + neighbor]
  );
  if (!isFiniteValue(distance) || distance <= 0.0 || !isFiniteValue(rise)) { return barrier; }
  let grade = rise / distance;
  if (!isFiniteValue(grade) || exceedsLimit(abs(grade), ${x(y.maximumSlope)}) ||
      exceedsLimit(abs(rise), ${x(y.maximumStepHeight)})) { return barrier; }

  let logCost = getLogMean(logFactor, neighborLogFactor) + log(distance) + getLogPace(grade);
  let cost = exp(logCost);
  return select(barrier, cost, isFiniteValue(cost) && cost > 0.0);
}`,body:`
  let logFactor = logFactors[logFactorsOffset + index];
  let barrier = getInfinity();
  impassableMask[impassableMaskOffset + index] = u32(!isFiniteValue(logFactor));
  for (var directionIndex = 0u; directionIndex < ${W.length}u; directionIndex++) {
    directionalCosts[directionalCostsOffset + directionIndex * CELL_COUNT + index] =
      getDirectedCost(index, directionIndex, logFactor, barrier);
  }`})],P=c.status,F=K.flatMap(e=>{let t=P?.[e];return t?[{name:e,view:t,type:`u32`,access:`read_write`}]:[]});return F.length>0&&N.push(E(e,{id:`${a}-status`,operation:G,variant:`parameter-status`,invocationCount:1,bindings:[g,...F],declarations:`${ee}\n${w}`,body:`let valid = parametersValid();
${P?.invalidCount?`invalidCount[invalidCountOffset] = u32(!valid);`:``}
${P?.approximation?`approximation[approximationOffset] = u32(valid);`:``}`})),N}var J={"3x3":1,"5x5":2,"7x7":3},Y=8,X=Math.floor(4294967295/W.length);function Z(t){let n=w(t,[`id`,`grid`,`elevation`,`surfaceClasses`,`parameters`,`cellSizeMode`,`window`,`output`]),r=n.id??`terrain-traversability-cost`;e(r,!!n.grid?.affine,`grid.affine must contain six values`),e(r,!!n.elevation?.storage,`elevation.storage must be a raster buffer or texture`),e(r,n.surfaceClasses===void 0||!!n.surfaceClasses?.storage,`surfaceClasses.storage must be a raster buffer or texture when supplied`),e(r,!!n.output,`output must supply the four raster views`);let i=w(n.output,[`isotropicCost`,`validity`,`directionalCosts`,`impassableMask`,`status`]);return Object.freeze({...n,id:r,grid:k(n.grid),elevation:Object.freeze(f(n.elevation)),surfaceClasses:n.surfaceClasses&&Object.freeze(f(n.surfaceClasses)),output:Object.freeze({...i,status:i.status&&T(r,i.status,K)})})}function Q(t,n,r,a){e(t,[`float32`,`uint32`,`sint32`].includes(r.format),`${n}.format must be float32, uint32, or sint32`),e(t,r.storage.kind===`buffer`||r.storage.kind===`texture`,`${n}.storage.kind must be buffer or texture`),r.storage.kind===`buffer`&&(s(r.storage.values,[r.format],`${t} ${n}.storage.values`,t),i(t,`${n}.storage.values`,r.storage.values,a)),r.validity&&(s(r.validity,[`uint32`],`${t} ${n}.validity`,t),i(t,`${n}.validity`,r.validity,a)),r.scale!==void 0&&l(t,`${n}.scale`,r.scale),r.offset!==void 0&&l(t,`${n}.offset`,r.offset)}function ne(e){return e.format===`float32`&&e.storage.kind===`buffer`&&!!e.validity&&e.scale===void 0&&e.offset===void 0&&e.noDataValue===void 0}function re(e,t,n,r){let i=e.limits,o=Y;for(let[e,r]of[[`width`,n.width],[`height`,n.height]])a(t,`grid.${e} raster conversion workgroups`,Math.ceil(r/o),i.maxComputeWorkgroupsPerDimension,`maxComputeWorkgroupsPerDimension`);a(t,`raster conversion workgroup width`,o,i.maxComputeWorkgroupSizeX),a(t,`raster conversion workgroup height`,o,i.maxComputeWorkgroupSizeY),a(t,`raster conversion workgroup invocations`,o**2,i.maxComputeInvocationsPerWorkgroup),r&&a(t,`elevation raster conversion workgroup bytes`,o**2*2*Float32Array.BYTES_PER_ELEMENT,i.maxComputeWorkgroupStorageSize)}var ie=class{id;props;windowRadius;directFloatElevation;inputViews;outputViews;constructor(t){let r=Z(t),{id:o,grid:l,elevation:u,surfaceClasses:f,output:p}=r;this.id=o,this.props=r;let h=O(o,l);a(o,`grid cell count for directionalCosts`,h,X),n(o,r.cellSizeMode),v(o,l,r.cellSizeMode),_(o,l);let g=r.window??`3x3`;e(o,Object.hasOwn(J,g),`window must be 3x3, 5x5, or 7x7`),this.windowRadius=J[g],this.directFloatElevation=ne(u),Q(o,`elevation`,u,h),u.storage.kind===`texture`?d(`${o} elevation`,u,l):new A({id:`${o} elevation`,metadata:l,bands:[u]}),f&&(e(o,f.format===`uint32`,`surfaceClasses.format must be uint32`),Q(o,`surfaceClasses`,f,h),d(`${o} surfaceClasses`,f,l),m(`${o} surfaceClasses`,f,l));let b=W.length,x=[[`parameters`,r.parameters,`float32`,V],[`output.isotropicCost`,p.isotropicCost,`float32`,h],[`output.directionalCosts`,p.directionalCosts,`float32`,h*b],[`output.validity`,p.validity,`uint32`,h],[`output.impassableMask`,p.impassableMask,`uint32`,h],...K.flatMap(e=>{let t=p.status?.[e];return t===void 0?[]:[[`output.status.${e}`,t,`uint32`,1]]})];for(let[e,t,n,r]of x)s(t,[n],`${o} ${e}`,o),i(o,e,t,r);this.inputViews=[...y(u),...f?y(f):[],r.parameters],this.outputViews=c(p);let S=this.directFloatElevation?y(u):[];M(o,this.inputViews,this.outputViews,[{inputs:[r.parameters,...S],outputs:[p.isotropicCost,p.validity]},{inputs:[r.parameters,...S.slice(0,1)],outputs:[p.directionalCosts,p.impassableMask]},{inputs:[r.parameters],outputs:K.flatMap(e=>p.status?.[e]??[])}])}getCommandNodes(e){let{id:t,props:n}=this,{elevation:i,grid:o,surfaceClasses:s}=n;p(t,e,i,[]),s&&p(t,e,s,[]),r(t,e,[n.parameters,...this.outputViews]);let c=i.format===`float32`&&i.storage.kind===`buffer`&&!this.directFloatElevation;(c||i.storage.kind===`texture`||s?.storage.kind===`texture`)&&re(e.device,t,o,c),a(t,`cell classification storage bindings`,s?8:6,e.device.limits.maxStorageBuffersPerShaderStage),j(e,t,[...this.inputViews,...this.outputViews],{"canonical band and per-cell factor planes":o.width*o.height*Float32Array.BYTES_PER_ELEMENT});let l=i.format===`float32`?h(e,t,{...i,scale:void 0,offset:void 0},o,!this.directFloatElevation):u(e,`${t}-elevation`,i,o),d=s&&u(e,`${t}-surface`,s,o);return[...l.nodes,...d?.nodes??[],...q(e,n,this.windowRadius,l,d)]}},ae=[`pedestrian`,`wheelchair`,`vehicle`,`robot`],$=W,oe=F({parameters:z,caption:`A synthetic ramp and ledge show profile barriers and the cost of rough ground.`,createInputs({world:e}){let t=P({width:48,height:30,cellSize:1}),n=new Float32Array(1440),r=new Uint32Array(n.length),i=new Float32Array(n.length*2);for(let t=0;t<n.length;t++){let a=t%48,o=Math.floor(t/48),s=1.6*Math.exp(-(((a-28+4*Math.sin(o/6))/5)**2)),c=a>=37+Math.floor(3*Math.cos(o/5))?.2:0;n[t]=a*.01+.012*Math.sin(a/2+o/4)+s+c;let l=Math.abs(a-15-3*Math.sin(o/5))<1&&(o<13||o>16),u=Math.hypot((a-20)/14,(o-8)/9)<1;r[t]=l?2:Number(u),i.set(R(48,30,[0,0,e.width,e.height],a,o),t*2)}return{grid:t,elevation:n,classes:r,centers:i,index:L(i),probeCell:-1}},build(e,{grid:t,elevation:n,classes:r},i){let a=e.upload(`elevation`,`float32`,n),o=e.upload(`surface-classes`,`uint32`,r),s=e.allocate(`isotropic-cost`,`float32`,n.length),c=e.allocate(`directional-costs`,`float32`,n.length*$.length),l=e.allocate(`impassable-mask`,`uint32`,n.length),u=e.allocate(`validity`,`uint32`,n.length),d=e=>U({profile:ae[e.profile],classMultipliers:[1,e.classMultipliers,null]},t),f=e.upload(`parameters`,`float32`,d(i));return e.graph.add(new ie({grid:t,elevation:N(a.view,t,{id:`elevation`}),surfaceClasses:N(o.view,t,{id:`surface-classes`}),parameters:f.view,output:{isotropicCost:s.view,directionalCosts:c.view,impassableMask:l.view,validity:u.view}})),{outputs:{heights:a,isotropicCost:s,directionalCosts:c,impassableMask:l},update:e=>f.write(d(e))}},interaction:{kind:`probe`,hint:`inspect a move`,rest:[.22,.53],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=I(t.index,e.x,e.y,t.probeCell);t.probeCell=a;let o=[t.centers[a*2],t.centers[a*2+1]],s={shape:`dot`,at:o},c=i(n.directionalCosts);if(!c)return{glyphs:[s],readout:`Reading transition costs`};let l=e=>c[e*t.elevation.length+a],u=$.reduce((e,t,n)=>l(n)<l(e)?n:e,0);if(!Number.isFinite(l(u)))return{glyphs:[s],readout:`No passable moves`};let[d,f]=$[u],p=[o[0]+d*r.width/t.grid.width,o[1]-f*r.height/t.grid.height],m=e=>Number.isFinite(e)?`${e.toFixed(2)} s`:`blocked`;return{glyphs:[s,{shape:`arrow`,from:o,to:p}],readout:`W ${m(l(4))} · E ${m(l(0))}`}}},draw:({inputs:{grid:e},outputs:t,theme:n})=>[{layer:`raster`,context:!0,values:t.heights,columns:e.width,rows:e.height,ramp:`grey`,hillshade:.7},{layer:`raster`,values:t.isotropicCost,columns:e.width,rows:e.height,range:[.25,2.7],alpha:.9},{layer:`raster`,values:t.impassableMask,columns:e.width,rows:e.height,categories:[[0,0,0,0],n.muted]}]});export{oe as default};