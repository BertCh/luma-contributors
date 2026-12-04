import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-histogram-DnBGJTMB.js";import{h as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-raster-DyQ7IG51.js";import{b as o,s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as c,I as l,N as u,_ as d,j as f,v as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as h}from"./raster-grid-004g_EJ0.js";import{c as g,d as _,i as v,l as y,m as b,p as x,r as S,v as C}from"./raster-band-utils-CSuUYOxG.js";import{n as w,r as T}from"./raster-grid-utils-CJiC51Z9.js";import{c as E,l as D,r as ee,u as O}from"./iteration-gate-nodes-BSiTEyn-.js";import{a as k,n as A}from"./raster-grid-metadata-DO6MhI3g.js";import{a as j,i as M,n as N,r as P}from"./raster-relaxation-zYElM61H.js";import{p as F,s as I}from"./wgsl-common-BKrfDSni.js";import{a as L}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as R,r as z}from"./raster-fractional-tile-kernel-D4_JaGbn.js";import{t as B}from"./raster-band-CkYV6eRc.js";import{t as V}from"./gpu-raster-grid-Czdi1kaA.js";import{p as H}from"./inputs-whB07slW.js";import{n as U,t as W}from"./elevation-C-LlUnhk.js";import{B as G}from"./pointer-overlay-BrluZLp7.js";var K=89.95;function q(e,t){let{id:n,operation:r,width:i,height:a,cellSizeMode:c,repair:l,costs:u,tileStamps:d,settings:f,sweepAfterIteration:p}=t,m=i*a,h={...t,id:`${n}-invalidate`},{relaxation:g,resetNodes:_}=N(e,h,!1),v=o(e,`${n}-invalidated`,`float32`,m),y=[{name:`previousCosts`,view:l.previousCosts,type:`u32`,access:`read`},{name:`previousConverged`,view:l.previousConverged,type:`u32`,access:`read`},{name:`editBounds`,view:l.editBounds,type:`u32`,access:`read`},{name:`settings`,view:f,type:`f32`,access:`read`}],b=c===`geographic`?`
  let northEdge = settings[settingsOffset + 2u];
  let southEdge = settings[settingsOffset + 3u];
  if (!isFiniteValue(northEdge) || !isFiniteValue(southEdge) ||
      max(abs(northEdge), abs(southEdge)) > ${K}) { return false; }`:``,x=`
${j(i)}
${F}
const REPAIR_GRID_SIZE = vec2<u32>(${i}u, ${a}u);
const INFINITY_BITS: u32 = 0x7f800000u;

fn getEditBounds() -> vec4<u32> {
  return vec4<u32>(editBounds[editBoundsOffset], editBounds[editBoundsOffset + 1u],
    editBounds[editBoundsOffset + 2u], editBounds[editBoundsOffset + 3u]);
}

fn canReuse(bounds: vec4<u32>) -> bool {
  if (previousConverged[previousConvergedOffset] != 1u || any(bounds.xy > REPAIR_GRID_SIZE)) {
    return false;
  }
  let columnSize = settings[settingsOffset];
  let rowSize = settings[settingsOffset + 1u];
  if (!isFiniteValue(columnSize) || !isFiniteValue(rowSize) ||
      !(columnSize > 0.0 && rowSize > 0.0)) { return false; }${b}
  // Subtract only after checking the origin, so invalid rectangles cannot wrap around.
  return all(bounds.zw <= REPAIR_GRID_SIZE - bounds.xy);
}

fn isEdited(cell: u32, bounds: vec4<u32>) -> bool {
  let position = vec2<u32>(cell % REPAIR_GRID_SIZE.x, cell / REPAIR_GRID_SIZE.x);
  return all(position >= bounds.xy) && all(position - bounds.xy < bounds.zw);
}`;return[..._,s(e,{id:`${n}-invalidate-seed`,operation:r,variant:`invalidate-seed`,bindings:[...y,{name:`invalidated`,view:v,type:`u32`,access:`read_write`},{name:`tileStamps`,view:g.tileStamps,type:`atomic<u32>`,access:`read_write`}],invocationCount:m,declarations:x,body:`let bounds = getEditBounds();
  var marker = INFINITY_BITS;
  if (canReuse(bounds) && isEdited(index, bounds)) {
    if (previousCosts[previousCostsOffset + index] < INFINITY_BITS) {
      marker = 0u;
      atomicMax(&tileStamps[tileStampsOffset + getRelaxationTile(index)], 1u);
    }
  }
  invalidated[invalidatedOffset + index] = marker;`}),...P(e,{...h,relaxation:g,sweepAfterIteration:p,values:v,auxiliary:l.previousCosts,settings:f,declarations:`
fn getRelaxationCandidate(neighborValue: f32, neighborAuxiliary: f32, centerAuxiliary: f32,
                          centerRow: u32, direction: u32) -> f32 {
  let center = bitcast<u32>(centerAuxiliary);
  let neighbor = bitcast<u32>(neighborAuxiliary);
  return select(getInfinity(), neighborValue, center < 0x7f800000u && neighbor <= center);
}`}),s(e,{id:`${n}-initialize`,operation:r,variant:`repair-initialize`,bindings:[...y,{name:`invalidated`,view:v,type:`u32`,access:`read`},{name:`invalidationStatus`,view:g.state.status,type:`u32`,access:`read`},{name:`costs`,view:u,type:`u32`,access:`read_write`},{name:`tileStamps`,view:d,type:`atomic<u32>`,access:`read_write`}],invocationCount:m,declarations:x,body:`let bounds = getEditBounds();
  var cost = INFINITY_BITS;
  // An incomplete invalidation may leave stale low labels, so fall back to ordinary seeding.
  if (canReuse(bounds) && invalidationStatus[invalidationStatusOffset + 3u] == 1u) {
    let edited = isEdited(index, bounds);
    let dirty = invalidated[invalidatedOffset + index] == 0u;
    if (edited || dirty) {
      atomicMax(&tileStamps[tileStampsOffset + getRelaxationTile(index)], 1u);
    } else {
      cost = previousCosts[previousCostsOffset + index];
    }
  }
  costs[costsOffset + index] = cost;`})]}var te=4;function ne(e,t,n){let r={id:e,contributor:`GPUCostDistance`};f(t.previousCosts,[`float32`],r,`repair.previousCosts`),u(r,`repair.previousCosts`,t.previousCosts,n,`grid`),f(t.previousConverged,[`uint32`],r,`repair.previousConverged`),u(r,`repair.previousConverged`,t.previousConverged,1),f(t.editBounds,[`uint32`],r,`repair.editBounds`),u(r,`repair.editBounds`,t.editBounds,te)}var J=`GPUCostDistance`,re=512,ie=64,Y=96,ae=256,oe=4294967295,se=64,ce=5,le=[`converged`,`iterationCount`,`iterationLimitReached`],X=4294967295,Z=4294967294;function ue(e,t,n=new Float32Array(8)){return y(`getGPUCostDistanceParameterValues`,n,8),b(`getGPUCostDistanceParameterValues`,t),n.fill(0,0,8),T(n,t),n[4]=e.costLimit??1/0,n}var de=class{id;props;maximumIterations;maximumTieIterations;estimatedCommandNodeCount;constructor(t){let{output:n,continuation:o,repair:s,...c}=r(t,[`id`,`grid`,`friction`,`frictionParameters`,`parameters`,`cellSizeMode`,`sources`,`sourceCosts`,`sourceCount`,`sourceMask`,`maximumIterations`,`continuation`,`repair`,`sweepAfterIteration`,`maximumTieIterations`,`costBreaks`,`output`]),u=c.id??`cost-distance`,_=r(n,[`costs`,`settledAt`,`backLinks`,`bands`,`bandCounts`,`status`]),v={...c,grid:A(c.grid),friction:g(c.friction),continuation:o&&r(o,[`state`,`values`]),repair:s&&r(s,[`previousCosts`,`previousConverged`,`editBounds`]),output:{..._,status:_.status&&i(u,_.status,le)}};this.id=u,this.props=v,this.maximumIterations=v.maximumIterations??(v.continuation?ie:re);let{output:y}=v,w=k(u,v.grid);v.repair&&(e(u,!v.continuation,`repair requires continuation to be absent`),ne(u,v.repair,w)),m(u,`friction.scale`,v.friction.scale??1),m(u,`friction.offset`,v.friction.offset??0),new a({id:`${u} friction`,metadata:v.grid,bands:[v.friction]}),h(u,v.cellSizeMode),x(u,v.grid,v.cellSizeMode),b(u,v.grid),O(u,`maximumIterations`,this.maximumIterations),this.maximumTieIterations=v.maximumTieIterations??this.maximumIterations,O(u,`maximumTieIterations`,this.maximumTieIterations),d(u,`sweepAfterIteration`,v.sweepAfterIteration??Y,0,oe),this.estimatedCommandNodeCount=se+this.maximumIterations+Math.ceil(this.maximumIterations/4)+(v.repair?ce+this.maximumIterations+Math.ceil(this.maximumIterations/4):0)+(y.backLinks?this.maximumTieIterations+Math.ceil(this.maximumTieIterations/4):0),p(u,this.estimatedCommandNodeCount),C(u,v.parameters,8);for(let[e,t]of[[`sources`,v.sources],[`sourceCount`,v.sourceCount],[`sourceMask`,v.sourceMask],[`output.backLinks`,y.backLinks],[`output.settledAt`,y.settledAt],[`output.bands`,y.bands],[`output.bandCounts`,y.bandCounts],[`output.status.converged`,y.status?.converged],[`output.status.iterationCount`,y.status?.iterationCount],[`output.status.iterationLimitReached`,y.status?.iterationLimitReached]])t&&f(t,[`uint32`],`${u} ${e}`);for(let[e,t]of[[`sourceCosts`,v.sourceCosts],[`output.costs`,y.costs],[`costBreaks`,v.costBreaks],[`frictionParameters`,v.frictionParameters],[`continuation.values`,v.continuation?.values]])t&&f(t,[`float32`],`${u} ${e}`);if(v.continuation){if(f(v.continuation.state,[`uint32`],`${u} continuation.state`),y.backLinks)throw Error(`${u} continuation does not support output.backLinks`);if(v.continuation.values.length!==w)throw Error(`${u} continuation.values must contain one value per cell`);if(v.continuation.state.length!==M(v.grid))throw Error(`${u} continuation.state has the wrong length`);for(let[t,n]of[[`continuation.state`,v.continuation.state],[`continuation.values`,v.continuation.values],[`output.settledAt`,y.settledAt]])n&&e(u,!n.buffer.transient,`${t} must use imported persistent storage with continuation`)}let T=v.friction.storage;if(T.kind===`buffer`&&T.values.length!==w)throw Error(`${u} friction must contain one value per cell`);if(v.friction.validity&&v.friction.validity.length!==w)throw Error(`${u} friction validity must contain one value per cell`);if(!v.sources&&!v.sourceMask)throw Error(`${u} requires sources or sourceMask`);if((v.sourceCosts||v.sourceCount)&&!v.sources)throw Error(`${u} sourceCosts and sourceCount require sources`);if(v.sourceCosts&&v.sourceCosts.length!==v.sources?.length)throw Error(`${u} sourceCosts length must equal sources length`);if(v.sourceMask&&v.sourceMask.length!==w)throw Error(`${u} sourceMask must contain one value per cell`);for(let[e,t]of[[`output.costs`,y.costs],[`output.backLinks`,y.backLinks],[`output.settledAt`,y.settledAt],[`output.bands`,y.bands]])if(t&&t.length!==w)throw Error(`${u} ${e} must contain one value per cell`);for(let[e,t]of[[`sourceCount`,v.sourceCount],[`output.status.converged`,y.status?.converged],[`output.status.iterationCount`,y.status?.iterationCount],[`output.status.iterationLimitReached`,y.status?.iterationLimitReached]])if(t&&t.length!==1)throw Error(`${u} ${e} must contain exactly one row`);if(v.frictionParameters&&v.frictionParameters.length<2)throw Error(`${u} frictionParameters must contain at least 2 values`);if(!!(y.bands||y.bandCounts)!=!!v.costBreaks)throw Error(`${u} costBreaks is required exactly when output.bands or output.bandCounts is given`);if(v.costBreaks&&v.costBreaks.length<1)throw Error(`${u} costBreaks must contain at least one break`);if(y.bandCounts&&y.bandCounts.length!==v.costBreaks?.length)throw Error(`${u} output.bandCounts length must equal costBreaks length`);if(v.repair)for(let[t,n]of[[`repair.previousCosts`,v.repair.previousCosts],[`repair.previousConverged`,v.repair.previousConverged],[`repair.editBounds`,v.repair.editBounds]])e(u,l(y.costs)!==l(n),`${t} must use a separate buffer from output.costs`);z(u,{...y,continuationState:v.continuation?.state,continuationValues:v.continuation?.values},[...S(v.friction),v.parameters,v.sources,v.sourceCosts,v.sourceCount,v.sourceMask,v.costBreaks,v.frictionParameters,v.repair?.previousCosts,v.repair?.previousConverged,v.repair?.editBounds],[{writes:[v.continuation?.values??y.costs,v.continuation?.state,y.settledAt],reads:[v.parameters]},{writes:[v.continuation?.values??y.costs,v.continuation?.state],reads:[v.sources,v.sourceCosts,v.sourceCount,v.sourceMask,v.parameters]},{writes:[y.costs],reads:[v.continuation?.values]},{writes:[y.backLinks],reads:[y.costs,v.parameters]},{writes:[y.bands],reads:[y.costs,v.costBreaks]},{writes:[y.bandCounts],reads:[y.bands]},{writes:[y.bandCounts],reads:[v.continuation?.state]},{writes:[y.status?.converged,y.status?.iterationCount,y.status?.iterationLimitReached],reads:[v.continuation?.state]}])}getCommandNodes(e){let{id:r,props:i,maximumIterations:a}=this,{output:l}=i,{width:u,height:d}=i.grid,f=i.cellSizeMode??`uniform`,p=[i.repair?.previousCosts,i.repair?.previousConverged,i.repair?.editBounds];_(r,e,i.friction,[]),c(r,e,[i.parameters,i.frictionParameters,i.sources,i.sourceCosts,i.sourceCount,i.sourceMask,l.costs,l.backLinks,l.settledAt,i.costBreaks,l.bands,l.bandCounts,l.status?.converged,l.status?.iterationCount,l.status?.iterationLimitReached,i.continuation?.state,i.continuation?.values,...p]);let m=u*d,h=[...S(i.friction),i.parameters,i.frictionParameters,i.sources,i.sourceCosts,i.sourceCount,i.sourceMask,i.costBreaks,l.costs,l.backLinks,l.settledAt,l.bands,l.bandCounts,l.status?.converged,l.status?.iterationCount,l.status?.iterationLimitReached,i.continuation?.state,i.continuation?.values,...p];L(e,r,Object.fromEntries(h.map((e,t)=>[`view.${t}`,e])));for(let t of h)t&&R(e.device,r,t.buffer.id,n(t).size,`reduce the packed raster or source capacity`,t.buffer.byteLength);for(let[t,n]of[[`per-cell scratch`,m*4],[`tile stamps`,Math.ceil(u/16)*Math.ceil(d/16)*4],[`gate slots`,(Math.min(4,Math.max(a,l.backLinks?this.maximumTieIterations:0))+1)*ae]])R(e.device,r,t,n,`reduce grid dimensions`);let g=v(e,`${r}-friction`,i.friction,i.grid,!0),y=o(e,`${r}-friction-auxiliary`,`float32`,m),b=[...g.nodes,s(e,{id:`${r}-friction-prepare`,operation:J,variant:`friction-prepare`,bindings:[{name:`frictionValues`,view:g.band.storage.values,type:`f32`,access:`read`},{name:`frictionValidity`,view:g.band.validity,type:`u32`,access:`read`},{name:`auxiliary`,view:y,type:`f32`,access:`read_write`},...i.frictionParameters?[{name:`frictionParameters`,view:i.frictionParameters,type:`f32`,access:`read`}]:[]],invocationCount:m,declarations:`
${F}
${I}`,body:`${i.frictionParameters?`let value = frictionValues[frictionValuesOffset + index] * frictionParameters[frictionParametersOffset] + frictionParameters[frictionParametersOffset + 1u];`:`let value = frictionValues[frictionValuesOffset + index];`}
  let passable = frictionValidity[frictionValidityOffset + index] != 0u && isFiniteValue(value) && value >= 0.0;
  auxiliary[auxiliaryOffset + index] = select(getQuietNaN(), value, passable);`})],{continuation:x}=i,C=x?.values??l.costs,T=Math.max(i.sources?.length??0,i.sourceMask?m:0),E={id:r,operation:J,width:u,height:d,cellSizeMode:f,maximumIterations:a,continuation:x&&{state:x.state,restartShapes:[[m],[Math.max(T,1)]]}},D=i.sweepAfterIteration??Y,{relaxation:O,resetNodes:k}=N(e,E,!1),A=O.continuation?.getRestartGate(0,`${r}-initialize`);b.push(...k),i.repair?b.push(...q(e,{id:r,operation:J,width:u,height:d,cellSizeMode:f,maximumIterations:a,sweepAfterIteration:D,repair:i.repair,costs:C,tileStamps:O.tileStamps,settings:i.parameters})):b.push(s(e,{id:`${r}-initialize`,operation:J,variant:`initialize`,bindings:[{name:`costs`,view:C,type:`u32`,access:`read_write`}],invocationCount:m,body:`costs[costsOffset + index] = 0x7f800000u;`,condition:A?.condition,extraResources:A?.extraResources}));let j=!1;((i.sources?.length??0)>0||i.sourceMask)&&(b.push(this.getSeedNode(e,y,O.tileStamps,f,`costs`,{costs:C,gate:O.continuation?.getRestartGate(1,`${r}-seed`)})),j=!0),b.push(...P(e,{...E,relaxation:O,sweepAfterIteration:D,values:C,settledAt:l.settledAt,settledAtResetGate:A,auxiliary:y,settings:i.parameters,additiveEdgeCosts:!0,declarations:`
${Q}
fn getRelaxationEdgeCost(neighborAuxiliary: f32, centerAuxiliary: f32, centerRow: u32, direction: u32) -> f32 {
  return getEdgeCost(direction, centerRow, neighborAuxiliary, centerAuxiliary);
}
fn getRelaxationLimit() -> f32 { return settings[settingsOffset + 4u]; }`}));let M;if(l.backLinks?M=this.getTieNodes(e,{nodes:b,auxiliary:y,cellSizeMode:f,hasSeedNode:j,sweepAfterIteration:D,costState:O.state}):(l.status?.converged||l.status?.iterationCount||l.status?.iterationLimitReached)&&b.push(ee(e,{id:`${r}-finalize`,operation:J,state:O.state,converged:l.status?.converged,iterationCount:l.status?.iterationCount,iterationLimitReached:l.status?.iterationLimitReached})),l.backLinks&&M&&b.push(s(e,{id:`${r}-back-links`,operation:J,variant:`back-links`,bindings:[{name:`costs`,view:l.costs,type:`f32`,access:`read`},{name:`auxiliary`,view:y,type:`f32`,access:`read`},{name:`settings`,view:i.parameters,type:`f32`,access:`read`},{name:`levels`,view:M.levels,type:`f32`,access:`read`},{name:`masks`,view:M.masks,type:`f32`,access:`read`},{name:`costStatus`,view:O.state.status,type:`u32`,access:`read`},{name:`backLinks`,view:l.backLinks,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`${w({width:u,height:d,cellSizeMode:f})}
${Q}
${$}
const UNRESOLVED: u32 = ${Z}u;`,body:`let centerAuxiliary = auxiliary[auxiliaryOffset + index];
  let centerCost = costs[costsOffset + index];
  var link = GRID_NONE;
  if (!isNaNValue(centerAuxiliary) && costStatus[costStatusOffset + 3u] == 0u) {
    // The cost relaxation stopped at maxIterations: any cost may still drop and an infinite
    // cost may still become finite, so no link of a passable cell is certified.
    link = UNRESOLVED;
  } else if (!isNaNValue(centerAuxiliary) && isFiniteValue(centerCost)) {
    let strictDirection = getStrictDirection(index, centerAuxiliary, centerCost);
    if (strictDirection != GRID_NONE) {
      link = getD8Code(strictDirection);
    } else {
      // Reached across equal-cost moves (or a root source): link to the smallest direction
      // one tie level lower. Level 0 without a strict link is a root (link 0). A level the tie
      // relaxation never reached, or one with no neighbor one level lower (a budget cut it
      // short), is unresolved: link 0 would claim a source.
      let level = levels[levelsOffset + index];
      if (isFiniteValue(level) && level < 0.5) {
        link = 0u;
      } else {
        link = UNRESOLVED;
        if (isFiniteValue(level)) {
          let mask = u32(masks[masksOffset + index]);
          for (var direction = 0u; direction < 8u; direction++) {
            if (((mask >> direction) & 1u) == 0u) { continue; }
            let neighbor = getD8Neighbor(index, direction);
            if (neighbor != GRID_NONE && levels[levelsOffset + neighbor] == level - 1.0) {
              link = getD8Code(direction);
              break;
            }
          }
        }
      }
    }
  }
  backLinks[backLinksOffset + index] = link;`})),x&&b.push(s(e,{id:`${r}-publish`,operation:J,variant:`publish`,bindings:[{name:`working`,view:x.values,type:`u32`,access:`read`},{name:`costs`,view:l.costs,type:`u32`,access:`read_write`}],invocationCount:m,body:`costs[costsOffset + index] = working[workingOffset + index];`})),b.push(...this.getUnresolvedCostNodes(e,y,O.state)),i.costBreaks&&(l.bands||l.bandCounts)){let n=l.bands??o(e,`${r}-bands-scratch`,`uint32`,m);b.push(s(e,{id:`${r}-bands`,operation:J,variant:`bands`,bindings:[{name:`costs`,view:l.costs,type:`f32`,access:`read`},{name:`thresholds`,view:i.costBreaks,type:`f32`,access:`read`},{name:`bands`,view:n,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`const THRESHOLD_COUNT: u32 = ${i.costBreaks.length}u;`,body:`let cost = costs[costsOffset + index];
  var band = ${X}u;
  if ((bitcast<u32>(cost) & 0x7fffffffu) > 0x7f800000u) {
    // NaN: the cost relaxation did not converge, so the cell's band is not known yet.
    band = ${Z}u;
  } else if (bitcast<u32>(cost) < 0x7f800000u) {
    var passedCount = 0u;
    for (var thresholdIndex = 0u; thresholdIndex < THRESHOLD_COUNT; thresholdIndex++) {
      if (thresholds[thresholdsOffset + thresholdIndex] < cost) { passedCount++; }
    }
    if (passedCount < THRESHOLD_COUNT) { band = passedCount; }
  }
  bands[bandsOffset + index] = band;`})),l.bandCounts&&(b.push(...new t({id:`${r}-band-counts`,input:n,output:l.bandCounts,domain:[0,i.costBreaks.length]}).getCommandNodes(e)),b.push(s(e,{id:`${r}-band-counts-unresolved`,operation:J,variant:`band-counts-unresolved`,bindings:[{name:`costStatus`,view:O.state.status,type:`u32`,access:`read`},{name:`bandCounts`,view:l.bandCounts,type:`u32`,access:`read_write`}],invocationCount:l.bandCounts.length,body:`if (costStatus[costStatusOffset + 3u] == 0u) {
    bandCounts[bandCountsOffset + index] = ${Z}u;
  }`})))}return b}getUnresolvedCostNodes(e,t,n){let{id:r,props:i}=this,{output:a}=i,o=i.grid.width*i.grid.height,c=E(e,`${r}-unresolved`,J,o),{condition:l,extraResources:u}=D(c,`${r}-unresolved-costs`);return[s(e,{id:`${r}-unresolved-arm`,operation:J,variant:`unresolved-arm`,bindings:[{name:`costStatus`,view:n.status,type:`u32`,access:`read`},c.gate.binding],invocationCount:1,body:`let converged = costStatus[costStatusOffset + 3u] != 0u;
  ${c.gate.armWGSL}
  if (converged) { ${c.gate.disarmWGSL} }`}),s(e,{id:`${r}-unresolved-costs`,operation:J,variant:`unresolved-costs`,bindings:[{name:`auxiliary`,view:t,type:`f32`,access:`read`},{name:`costs`,view:a.costs,type:`u32`,access:`read_write`}],invocationCount:c.invocationCount,workgroupSize:256,body:`if ((bitcast<u32>(auxiliary[auxiliaryOffset + index]) & 0x7fffffffu) <= 0x7f800000u) {
    costs[costsOffset + index] = 0x7fc00000u;
  }`,condition:l,extraResources:u})]}getTieNodes(e,t){let{id:n,props:r,maximumTieIterations:i}=this,{output:a}=r,{width:c,height:l}=r.grid,{nodes:u,auxiliary:d,cellSizeMode:f}=t,p=c*l,m=o(e,`${n}-tie-levels`,`float32`,p),h=o(e,`${n}-tie-masks`,`float32`,p);u.push(s(e,{id:`${n}-tie-prepare`,operation:J,variant:`tie-prepare`,bindings:[{name:`costs`,view:a.costs,type:`f32`,access:`read`},{name:`auxiliary`,view:d,type:`f32`,access:`read`},{name:`settings`,view:r.parameters,type:`f32`,access:`read`},{name:`levels`,view:m,type:`u32`,access:`read_write`},{name:`masks`,view:h,type:`f32`,access:`read_write`}],invocationCount:p,declarations:`${w({width:c,height:l,cellSizeMode:f})}
${Q}
${$}`,body:`let centerAuxiliary = auxiliary[auxiliaryOffset + index];
  let centerCost = costs[costsOffset + index];
  var level = 0x7f800000u;
  var mask = 0u;
  var maskValue = getQuietNaN();
  if (!isNaNValue(centerAuxiliary) && isFiniteValue(centerCost)) {
    if (getStrictDirection(index, centerAuxiliary, centerCost) != GRID_NONE) { level = 0u; }
    let centerRow = index / GRID_WIDTH;
    for (var direction = 0u; direction < 8u; direction++) {
      let neighbor = getD8Neighbor(index, direction);
      if (neighbor == GRID_NONE) { continue; }
      let neighborAuxiliary = auxiliary[auxiliaryOffset + neighbor];
      let neighborCost = costs[costsOffset + neighbor];
      if (isNaNValue(neighborAuxiliary) || !(neighborCost == centerCost)) { continue; }
      // A tight tie edge leaves the f32 sum exactly at the neighbor cost.
      if (neighborCost + getEdgeCost(direction, centerRow, neighborAuxiliary, centerAuxiliary) <= centerCost) {
        mask |= 1u << direction;
      }
    }
    maskValue = f32(mask);
  }
  levels[levelsOffset + index] = level;
  masks[masksOffset + index] = maskValue;`})),t.hasSeedNode&&u.push(this.getSeedNode(e,d,m,f,`roots`));let g={id:`${n}-tie`,operation:J,width:c,height:l,cellSizeMode:f,maximumIterations:i},{relaxation:_,resetNodes:v}=N(e,g,!0);u.push(...v,...P(e,{...g,relaxation:_,sweepAfterIteration:t.sweepAfterIteration,values:m,auxiliary:h,settings:r.parameters,additiveEdgeCosts:!0,declarations:`
fn getRelaxationEdgeCost(neighborAuxiliary: f32, centerAuxiliary: f32, centerRow: u32, direction: u32) -> f32 {
  if (((u32(centerAuxiliary) >> direction) & 1u) == 0u) { return getInfinity(); }
  return 1.0;
}
fn getRelaxationLimit() -> f32 { return getInfinity(); }`}));let y=[{name:`costStatus`,view:t.costState.status,type:`u32`,access:`read`},{name:`tieStatus`,view:_.state.status,type:`u32`,access:`read`}];return a.status?.converged&&y.push({name:`converged`,view:a.status?.converged,type:`u32`,access:`read_write`}),a.status?.iterationCount&&y.push({name:`iterationCount`,view:a.status?.iterationCount,type:`u32`,access:`read_write`}),a.status?.iterationLimitReached&&y.push({name:`iterationLimitReached`,view:a.status.iterationLimitReached,type:`u32`,access:`read_write`}),(a.status?.converged||a.status?.iterationCount||a.status?.iterationLimitReached)&&u.push(s(e,{id:`${n}-finalize`,operation:J,variant:`tie-finalize`,bindings:y,invocationCount:1,body:`${a.status?.converged?`converged[convergedOffset] = costStatus[costStatusOffset + 3u] & tieStatus[tieStatusOffset + 3u];`:``}
  ${a.status?.iterationCount?`iterationCount[iterationCountOffset] = costStatus[costStatusOffset + 2u];`:``}
  ${a.status?.iterationLimitReached?`iterationLimitReached[iterationLimitReachedOffset] = 1u - (costStatus[costStatusOffset + 3u] & tieStatus[tieStatusOffset + 3u]);`:``}`})),{levels:m,masks:h}}getSeedNode(e,t,n,r,i=`costs`,a={}){let{id:o,props:c}=this,{output:l}=c,{width:u,height:d}=c.grid,f=c.sources?.length??0,p=u*d,m=[{name:`auxiliary`,view:t,type:`f32`,access:`read`},{name:`settings`,view:c.parameters,type:`f32`,access:`read`}];return c.sources&&m.push({name:`sources`,view:c.sources,type:`u32`,access:`read`}),c.sourceCosts&&m.push({name:`sourceCosts`,view:c.sourceCosts,type:`f32`,access:`read`}),c.sourceCount&&m.push({name:`sourceCount`,view:c.sourceCount,type:`u32`,access:`read`}),c.sourceMask&&m.push({name:`sourceMask`,view:c.sourceMask,type:`u32`,access:`read`}),m.push({name:`costBits`,view:a.costs??l.costs,type:`atomic<u32>`,access:`read_write`},i===`costs`?{name:`tileStamps`,view:n,type:`atomic<u32>`,access:`read_write`}:{name:`levelBits`,view:n,type:`atomic<u32>`,access:`read_write`}),s(e,{id:`${o}-${i===`costs`?`seed`:`tie-roots`}`,operation:J,variant:i===`costs`?`seed`:`tie-roots`,bindings:m,invocationCount:Math.max(f,c.sourceMask?p:0),declarations:`${w({width:u,height:d,cellSizeMode:r})}
${i===`costs`?j(u):``}
const CELL_COUNT: u32 = ${p}u;
const SOURCE_CAPACITY: u32 = ${f}u;

fn seedCell(cell: u32, cost: f32) {
  if (cell >= CELL_COUNT) { return; }
  if (!(cost >= 0.0) || cost > settings[settingsOffset + 4u]) { return; }
  let friction = auxiliary[auxiliaryOffset + cell];
  // Compare bits: NaN comparisons may be folded away by shader compilers.
  if ((bitcast<u32>(friction) & 0x7fffffffu) > 0x7f800000u) { return; }
  // Fold -0.0 so the u32 bit order of non-negative floats matches numeric order.
  let bits = select(bitcast<u32>(cost), 0u, cost == 0.0);
  if (bits >= 0x7f800000u) { return; }
${i===`costs`?`${c.repair?`if (atomicMin(&costBits[costBitsOffset + cell], bits) <= bits) { return; }`:`atomicMin(&costBits[costBitsOffset + cell], bits);`}
  atomicMax(&tileStamps[tileStampsOffset + getRelaxationTile(cell)], 1u);`:`if (atomicLoad(&costBits[costBitsOffset + cell]) == bits) {
    atomicStore(&levelBits[levelBitsOffset + cell], 0u);
  }`}
}`,body:`${c.sources?`if (index < SOURCE_CAPACITY${c.sourceCount?` && index < sourceCount[sourceCountOffset]`:``}) {
    seedCell(sources[sourcesOffset + index], ${c.sourceCosts?`sourceCosts[sourceCostsOffset + index]`:`0.0`});
  }`:``}
  ${c.sourceMask?`if (index < CELL_COUNT && sourceMask[sourceMaskOffset + index] != 0u) { seedCell(index, 0.0); }`:``}`,condition:a.gate?.condition,extraResources:a.gate?.extraResources})}},Q=`
fn getEdgeCost(direction: u32, centerRow: u32, neighborFriction: f32, centerFriction: f32) -> f32 {
  return getD8Distance(direction, centerRow) * (0.5 * (neighborFriction + centerFriction));
}`,$=`
fn getStrictDirection(index: u32, centerAuxiliary: f32, centerCost: f32) -> u32 {
  var bestCandidate = getInfinity();
  var bestDirection = GRID_NONE;
  let centerRow = index / GRID_WIDTH;
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    if (neighbor == GRID_NONE) { continue; }
    let neighborAuxiliary = auxiliary[auxiliaryOffset + neighbor];
    let neighborCost = costs[costsOffset + neighbor];
    if (isNaNValue(neighborAuxiliary) || !(neighborCost < centerCost)) { continue; }
    let candidate = neighborCost + getEdgeCost(direction, centerRow, neighborAuxiliary, centerAuxiliary);
    if (candidate < bestCandidate) {
      bestCandidate = candidate;
      bestDirection = direction;
    }
  }
  // 4 ulp of f32 (2^-21) relative: see the derivation in the TSDoc of STRICT_PREDECESSOR_WGSL.
  if (bestDirection != GRID_NONE && bestCandidate <= centerCost * (1.0 + 4.76837158e-7)) { return bestDirection; }
  return GRID_NONE;
}`;async function fe(e,t=48){let{world:n}=e,r=await U(),i=Math.max(16,Math.round(t*e.aspect)),a=n.height/t,o=W(r(i,t).elevation),s=H(e,131072,270),c=Math.max(16,Math.round(s*e.aspect)),l=W(r(c,s).elevation),u=i*t,d=new Float32Array(u),f=new Uint8Array(u),p=new Float32Array(u*2),m=Math.round(i*.55);for(let e=0;e<t;e++)for(let r=0;r<i;r++){let s=e*i+r,c=e/t;f[s]=+(Math.abs(r-m)<=1&&c>.04&&c<.96&&!(c>.2&&c<.3)&&!(c>.72&&c<.8)),d[s]=o[s]**2,p[s*2]=(r+.5)*a,p[s*2+1]=n.height-(e+.5)*a}let h=l.map((e,n)=>{let r=Math.floor((n%c+.5)*i/c),a=Math.floor((Math.floor(n/c)+.5)*t/s);return f[a*i+r]?NaN:e**2}),g=Uint32Array.from([.5,.2,.8,.35].slice(0,4).map((e,n)=>Math.floor(e*t)*i+Math.floor(i*(n===0?.12:.2))));return{columns:i,rows:t,cellCount:u,cellSize:a,grid:V({width:i,height:t,cellSize:a,origin:[0,t*a]}),getFriction:e=>Float32Array.from(d,(t,n)=>f[n]?NaN:1+e*t),detail:{columns:c,rows:s,roughness:h},sources:g,defaultSources:Uint32Array.from(g),isWallCell:f,bounds:[0,0,i*a,t*a],cellCenters:p}}function pe(e,t,n){return G(e.columns,e.rows,e.bounds,t,n)}function me(e,t){let{grid:n,cellCount:r}=t,i=e.upload(`friction`,`float32`,t.getFriction(7)),{columns:a,rows:o,roughness:s}=t.detail,c=e.upload(`friction-detail`,`float32`,s.map(e=>1+7*e)),l=7,u=e.allocate(`friction-parameters`,`float32`,2),d=e.allocate(`parameters`,`float32`,8),f=e.upload(`sources`,`uint32`,t.sources),p=e.allocate(`source-count`,`uint32`,1),m=e.allocate(`costs`,`float32`,r),h=e.allocate(`back-links`,`uint32`,r);e.graph.add(new de({grid:n,friction:B(i.view,n,{id:`friction`}),frictionParameters:u.view,parameters:d.view,sources:f.view,sourceCount:p.view,output:{costs:m.view,backLinks:h.view,status:{converged:e.allocate(`converged`,`uint32`,1).view}}}));let g=e.allocate(`source-positions`,`float32x2`,4);return{context:{layer:`raster`,values:c,columns:a,rows:o,context:!0,smoothing:!0,hillshade:.75,elevation:65,range:[1,12]},costs:m,backLinks:h,sources:g,writeSettings:e=>{f.write(t.sources),g.write(Float32Array.from({length:8},(e,n)=>{let r=t.sources[n>>1];return t.cellCenters[r*2+(n&1)]})),e.contrast!==void 0&&e.contrast!==l&&(l=e.contrast,i.write(t.getFriction(l)),c.write(s.map(e=>1+l*e))),u.write(Float32Array.of(e.frictionScale??1,0)),d.write(ue({costLimit:e.costLimit??1/0},n)),p.write(Uint32Array.of(Math.round(e.sourceCount??1)))}}}export{Z as a,X as i,fe as n,pe as r,me as t};