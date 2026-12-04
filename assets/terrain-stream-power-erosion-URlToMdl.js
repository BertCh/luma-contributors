import{i as e,r as t,u as n}from"./raster-grid-004g_EJ0.js";import{D as r,I as i,M as a,N as o,O as s,_ as c,j as l,v as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{m as f,p}from"./raster-band-utils-CSuUYOxG.js";import{n as m,r as h}from"./raster-grid-utils-CJiC51Z9.js";import{d as g,n as _}from"./construction-snapshot-DoJVhTks.js";import{c as v,d as y,m as b,s as ee,t as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as C,n as w}from"./raster-grid-metadata-DO6MhI3g.js";import{n as te,r as T,t as ne}from"./terrain-hydraulic-erosion-material-pb0NwwKy.js";import{r as E}from"./terrain-binding-preflight-BtK0W7sy.js";import{rt as D}from"./dist-DkmyNt-b.js";import{t as re}from"./gpu-reduction-3lRYdrui.js";import{r as O}from"./analysis-validation-error-CvcPbFHS.js";import{t as ie}from"./compensated-sum-wgsl-BN0GHFR_.js";import{s as ae}from"./wgsl-common-BKrfDSni.js";import{t as k}from"./local-operations-parameters-Drm-9OYX.js";import{t as A}from"./gpu-raster-arithmetic-D0l9OKk_.js";import{t as j}from"./raster-band-CkYV6eRc.js";import{t as M}from"./gpu-raster-grid-Czdi1kaA.js";import{n as N}from"./define-run-CmSjKmXo.js";import{a as P}from"./pointer-overlay-BrluZLp7.js";import{ft as F}from"./entry-preview-BpX85BBF.js";var I=`GPUTerrainStreamPowerErosion`,L=1048576,R=Math.fround(.001),z=1e7,B=1e8,V=Math.fround(1e-6),H=0x56bc7600000000000,U=201e5,W={timeStep:[4,1,0,1e6],upliftRate:[5,0,-1e4,1e4],erodibility:[6,1,0,1e6],areaExponent:[7,.5,0,1],slopeExponent:[8,1,.5,4],talusAngle:[9,35,0,89],thermalRelaxation:[10,0,0,1]};function G(e,t,n=`uniform`){oe(I,t,n);let r=new Float32Array(11);h(r,t);for(let t of Object.keys(W)){let[n,i,a,o]=W[t],s=e[t]??i;d(I,t,s,a,o),r[n]=s}return r}function oe(r,i,a){O(r,i!=null,`grid must supply raster metadata`),O(r,Array.isArray(i.affine),`grid.affine must contain six finite values`);let o=C(r,i);c(r,`grid cell count`,o,1,L),n(r,a),f(r,i),p(r,i,a),O(r,i.pixelInterpretation===`point`||i.pixelInterpretation===`area`,`grid.pixelInterpretation must be area or point`);let{cellSize:s,northEdge:l,southEdge:u}=t(i),m=a===`geographic`?90:a===`web-mercator`?U:1/0;d(r,`grid.affine first row edge`,Math.fround(l),-m,m),d(r,`grid.affine last row edge`,Math.fround(u),-m,m);let h={cellSize:[Math.fround(s[0]),Math.fround(s[1])],northEdge:Math.fround(l),southEdge:Math.fround(u)},g=[.5];if(a!==`uniform`&&(g.push(i.height-.5),h.northEdge!==h.southEdge)){let e=i.height*h.northEdge/(h.northEdge-h.southEdge);g.push(Math.max(.5,Math.min(i.height-.5,e)))}for(let t of g){let[n,o]=e(a,h,t,i.height);d(r,`grid.affine ground column spacing`,Math.fround(n),R,z),d(r,`grid.affine ground row spacing`,Math.fround(o),R,z)}return o}var K=`
const ROUTE_ABSENT: u32 = 0xfffffffeu;
const ROUTE_INVALID: u32 = 0xfffffffdu;

const LEVEL_FINISHED: u32 = 0u;
const LEVEL_WAITING: u32 = 1u;
const LEVEL_READY: u32 = 2u;
const LEVEL_INVALID: u32 = 3u;`,q=K;function se(e){return`${K}
fn hasElevation(cell: u32) -> bool {
  return ${e?`inputMask[inputMaskOffset + cell] != 0u && `:``}isFiniteValue(source[sourceOffset + cell]);
}
fn getRoute(cell: u32) -> u32 {
  if (!hasElevation(cell)) { return ROUTE_ABSENT; }
  let elevation = source[sourceOffset + cell];
  let area = drainageArea[drainageAreaOffset + cell];
  if (abs(elevation) > ${S(B)} ||
      !isFiniteValue(area) ||
      area < ${S(V)} ||
      area > ${S(H)}) {
    return ROUTE_INVALID;
  }
  let direction = directions[directionsOffset + cell];
  if (direction == 0u) { return GRID_NONE; }
  if (direction > 128u || (direction & (direction - 1u)) != 0u) { return ROUTE_INVALID; }
  let receiver = getD8Neighbor(cell, firstTrailingBit(direction));
  if (receiver == GRID_NONE || !hasElevation(receiver)) { return ROUTE_INVALID; }
  return receiver;
}`}var ce=`
  let receiver = getRoute(index);
  receivers[receiversOffset + index] = receiver;
  levels[levelsOffset + index] = 0u;
  incised[incisedOffset + index] = select(getQuietNaN(), source[sourceOffset + index], receiver == GRID_NONE);
`,le=`
  let receiver = receivers[receiversOffset + index];
  let level = levels[levelsOffset + index];
  var frontier = LEVEL_FINISHED;
  if (receiver == ROUTE_INVALID) {
    frontier = LEVEL_INVALID;
  } else if (receiver != ROUTE_ABSENT && level == 0u) {
    frontier = LEVEL_READY;
    for (var direction = 0u; direction < 8u; direction++) {
      let neighbor = getD8Neighbor(index, direction);
      if (neighbor != GRID_NONE && receivers[receiversOffset + neighbor] == index &&
          levels[levelsOffset + neighbor] == 0u) {
        frontier = LEVEL_WAITING;
        break;
      }
    }
  }
  flags[flagsOffset + index] = frontier;
`;function ue(e){let t=e===`web-mercator`?U:90,n=e===`uniform`?[]:[2,3].map(e=>[e,-t,t]),r=[...e===`uniform`?[0,1].map(e=>[e,R,z]):[],...n,...Object.values(W).map(([e,,t,n])=>[e,t,n])],i=[...e===`uniform`?[]:[0,1].map(e=>{let t=`settings[settingsOffset + ${e}u]`;return`isFiniteValue(${t}) && ${t} > 0.0`}),...r.map(([e,t,n])=>{let r=`settings[settingsOffset + ${e}u]`;return`isFiniteValue(${r}) && ${r} >= ${S(t)} && ${r} <= ${S(n)}`})].join(` &&
    `),a=e===`uniform`?``:`
fn hasValidGroundSpacing(row: f32) -> bool {
  let spacing = getGroundCellSizeAtRowCoordinate(row);
  return isFiniteValue(spacing.x) && isFiniteValue(spacing.y) &&
    all(spacing >= vec2f(${S(R)})) &&
    all(spacing <= vec2f(${S(z)}));
}

fn hasValidGroundSpacingExtrema() -> bool {
  let lastRow = f32(GRID_HEIGHT) - 0.5;
  let firstEdge = settings[settingsOffset + 2u];
  let lastEdge = settings[settingsOffset + 3u];
  if (firstEdge == lastEdge) { return hasValidGroundSpacing(0.5); }
  // Each ground scale is monotone in absolute latitude over the supported range.
  // Bound both the cell centers and the D8 midpoint distances.
  let equator = clamp(f32(GRID_HEIGHT) * firstEdge / (firstEdge - lastEdge), 0.5, lastRow);
  return hasValidGroundSpacing(0.5) && hasValidGroundSpacing(lastRow) &&
    hasValidGroundSpacing(equator);
}`;return`${a}
fn hasValidStreamPowerSettings() -> bool {
  return ${i}${a?` && hasValidGroundSpacingExtrema()`:``};
}`}var de=`${ie}
fn solveIncision(elevation: f32, receiverElevation: f32, area: f32, distance: f32) -> f32 {
  let timeStep = settings[settingsOffset + ${W.timeStep[0]}u];
  let uplift = settings[settingsOffset + ${W.upliftRate[0]}u];
  let erodibility = settings[settingsOffset + ${W.erodibility[0]}u];
  let areaExponent = settings[settingsOffset + ${W.areaExponent[0]}u];
  let slopeExponent = settings[settingsOffset + ${W.slopeExponent[0]}u];
  let upliftDepth = timeStep * uplift;
  let liftedBed = addCompensatedValue(vec2f(elevation, 0.0), upliftDepth);
  let drop = getCompensated(addCompensatedValue(liftedBed, -receiverElevation));
  if (timeStep == 0.0 || erodibility == 0.0 || drop <= 0.0) { return liftedBed.x; }

  if (slopeExponent == 1.0) {
    var areaWeight = 1.0;
    if (areaExponent > 0.0) { areaWeight = pow(area, areaExponent); }
    let coefficient = timeStep * erodibility * areaWeight / distance;
    // Preserve the smaller bed or uplift term when opposing heights nearly cancel.
    if (coefficient <= 1.0) {
      let weightedBed = addCompensatedValue(liftedBed, coefficient * receiverElevation);
      return getCompensated(weightedBed) / (1.0 + coefficient);
    }
    // Divide through by a large coefficient to keep products finite.
    let weightedBed = addCompensatedValue(liftedBed / coefficient, receiverElevation);
    return getCompensated(weightedBed) / (1.0 + 1.0 / coefficient);
  }

  // D + dt*K*A^m*(D/distance)^n = drop, for D >= 0.
  // Bracket with the smaller of the two single-term roots. Solve in units of that
  // upper bound so each coefficient lies in [0,1], even if raw slope^n would overflow.
  let logDrop = log2(drop);
  let logDistance = log2(distance);
  let logStrength = log2(timeStep) + log2(erodibility) + areaExponent * log2(area);
  let logIncisionBound = logDistance + (logDrop - logStrength) / slopeExponent;
  let logUpper = min(logDrop, logIncisionBound);
  let upper = select(exp2(logUpper), drop, logDrop <= logIncisionBound);
  let linearWeight = exp2(min(0.0, logUpper - logDrop));
  let incisionWeight = exp2(min(0.0, logStrength - logDrop + slopeExponent * (logUpper - logDistance)));
  var lowerFraction = 0.0;
  var upperFraction = 1.0;
  for (var round = 0u; round < 24u; round++) {
    let midpoint = 0.5 * (lowerFraction + upperFraction);
    let value = linearWeight * midpoint + incisionWeight * pow(midpoint, slopeExponent);
    if (value < 1.0) { lowerFraction = midpoint; }
    else { upperFraction = midpoint; }
  }
  let fraction = 0.5 * (lowerFraction + upperFraction);
  if (logUpper == logDrop && fraction > 0.5) {
    // The solved fraction can round to one even when the incision depth is representable.
    // Evaluate the incision term at the solved slope instead of subtracting nearly equal drops.
    let logSlope = (logUpper - logDistance) + log2(fraction);
    let incisionDepth = exp2(logStrength + slopeExponent * logSlope);
    return getCompensated(addCompensatedValue(liftedBed, -incisionDepth));
  }
  return receiverElevation + upper * fraction;
}`,fe=`
  let level = control[controlOffset + 2u];
  if (levels[levelsOffset + index] != level) { return; }
  let receiver = receivers[receiversOffset + index];
  // Only a higher level can supply a receiver elevation. It is written in an earlier
  // dispatch, and it remains NaN if its own path could not reach a scheduled outlet.
  if (receiver == GRID_NONE || levels[levelsOffset + receiver] <= level) { return; }
  let receiverElevation = incised[incisedOffset + receiver];
  if (!isFiniteValue(receiverElevation)) { return; }
  let direction = firstTrailingBit(directions[directionsOffset + index]);
  incised[incisedOffset + index] = solveIncision(
    source[sourceOffset + index], receiverElevation, drainageArea[drainageAreaOffset + index],
    getD8Distance(direction, index / GRID_WIDTH)
  );
`,pe=`${K}
fn getBed(cell: u32) -> f32 {
  let advanced = incised[incisedOffset + cell];
  return select(source[sourceOffset + cell], advanced, isFiniteValue(advanced));
}
fn getCellArea(cell: u32) -> f32 {
  let spacing = getGroundCellSizeAtRowCoordinate(f32(cell / GRID_WIDTH) + 0.5);
  return spacing.x * spacing.y;
}`,me=`
  let relaxation = settings[settingsOffset + ${W.thermalRelaxation[0]}u];
  let state = control[controlOffset + 1u];
  let transportEnabled = state == LEVEL_READY || state == LEVEL_FINISHED;
  let center = getBed(index);
  let talus = tan(radians(settings[settingsOffset + ${W.talusAngle[0]}u]));
  for (var direction = 0u; direction < 8u; direction++) {
    var volume = 0.0;
    if (transportEnabled && relaxation > 0.0 && receivers[receiversOffset + index] != ROUTE_ABSENT) {
      let neighbor = getD8Neighbor(index, direction);
      if (neighbor != GRID_NONE && receivers[receiversOffset + neighbor] != ROUTE_ABSENT) {
        let excess = center - getBed(neighbor) - talus * getD8Distance(direction, index / GRID_WIDTH);
        // Split relaxation over twice the stencil degree for simultaneous incoming/outgoing moves.
        volume = max(excess, 0.0) * (relaxation / 16.0) * min(getCellArea(index), getCellArea(neighbor));
      }
    }
    transfers[transfersOffset + 8u * index + direction] = volume;
  }`,he=`
  if (receivers[receiversOffset + index] == ROUTE_ABSENT) {
    result[resultOffset + index] = getQuietNaN();
    resultValidity[resultValidityOffset + index] = 0u;
    return;
  }
  var volume = vec2f(0.0);
  for (var direction = 0u; direction < 8u; direction++) {
    let outgoing = transfers[transfersOffset + 8u * index + direction];
    let neighbor = getD8Neighbor(index, direction);
    if (neighbor != GRID_NONE) {
      let reciprocal = (direction + 4u) % 8u;
      // At most one direction along this edge has positive excess.
      let incoming = transfers[transfersOffset + 8u * neighbor + reciprocal];
      addCompensated(&volume, incoming - outgoing);
    }
  }
  let netVolume = getCompensated(volume);
  var elevation = getBed(index);
  if (netVolume != 0.0) { elevation = elevation + netVolume / getCellArea(index); }
  result[resultOffset + index] = elevation;
  resultValidity[resultValidityOffset + index] = 1u;`,ge=256,J=3;function _e(e){return Math.floor(e/2)+1}function Y(e,t){return e*t*J*Uint32Array.BYTES_PER_ELEMENT}function X(e){let t=[];do t.push([e,ge]),e=Math.ceil(e/ge);while(e>1);return t.push([1]),t}function ve(e,t,n,r){let i=r.map(([n,r])=>b(e,{id:t,operation:I,bindings:[],invocationCount:n,workgroupSize:r??v(n)}).layout),a=J*r.length,o=[`even`,`odd`].map(r=>g(e,`${t}-${r}`,`uint32`,n*a,D.STORAGE|D.INDIRECT));return{initializationBindings:o.map((e,t)=>y(t===0?`evenDispatch`:`oddDispatch`,e,`read_write`)),initialize:`
  let rowOffset = index * ${a}u;
  ${i.map(({x:e,y:t,z:n},r)=>`
  evenDispatch[evenDispatchOffset + rowOffset + ${r*J}u] = select(0u, ${e}u, start);
  evenDispatch[evenDispatchOffset + rowOffset + ${r*J+1}u] = ${t}u;
  evenDispatch[evenDispatchOffset + rowOffset + ${r*J+2}u] = ${n}u;
  oddDispatch[oddDispatchOffset + rowOffset + ${r*J}u] = 0u;
  oddDispatch[oddDispatchOffset + rowOffset + ${r*J+1}u] = ${t}u;
  oddDispatch[oddDispatchOffset + rowOffset + ${r*J+2}u] = ${n}u;`).join(``)}`,advance:`
  if (hasNextLevel) {
    let rowOffset = (nextRound / 2u) * ${a}u;
    ${i.map(({x:e},t)=>`dispatch[dispatchOffset + rowOffset + ${t*J}u] = ${e}u;`).join(`
    `)}
  }`,nextBinding:e=>y(`dispatch`,o[(e+1)%2],`read_write`),getGate(e,n){let i=o[e%2];return{condition:{id:`${t}-${e}-${n}`,source:`gpu`,mode:`indirect`,buffer:i.buffer,byteOffset:i.byteOffset+Y(Math.floor(e/2),r.length)+Y(1,n)},extraResources:[{buffer:i,usage:`indirect`}]}}}}function ye(e,t,n,r){let{grid:i,elevation:a,flowDirections:o,drainageArea:s,parameters:c,output:l}=n,u=n.maximumIterations??64,d=n.cellSizeMode??`uniform`,f=I,p=m({...i,cellSizeMode:d}),h=[],_=(n,r,i)=>g(e,`${t}-${n}`,r,i),v=y,b=(e,t)=>y(e,t,`read_write`),S=(n,r)=>{h.push(ee(e,{id:`${t}-${n}`,operation:f,...r}))},C=v(`source`,a.storage.values),w=v(`settings`,c),E=v(`directions`,o),D=v(`drainageArea`,s),k=_(`receivers`,`uint32`,r),A=_(`levels`,`uint32`,r),j=_(`incised`,`float32`,r),M=_(`frontier-flags`,`uint32`,r),N=_(`frontier`,`uint32`,1),P=_(`control`,`uint32`,3),F=X(r),L=_e(u),R=ve(e,`${t}-forward-gate`,L,[[r],...F,[1]]),z=ve(e,`${t}-reverse-gate`,L,[[r],[1]]);S(`initialize-routes`,{invocationCount:r,bindings:[C,w,E,D,...a.validity?[v(`inputMask`,a.validity)]:[],b(`receivers`,k),b(`levels`,A),b(`incised`,j)],declarations:p+se(!!a.validity),body:ce});let B=(n,i)=>{S(`${n}-flags`,{variant:`stream-power-frontier`,invocationCount:r,bindings:[v(`receivers`,k),v(`levels`,A),b(`flags`,M),w],declarations:p+q,body:le,...i===void 0?{}:R.getGate(i,0)});let a=new re({id:`${t}-${n}-maximum`,input:M,output:N,operation:`max`}).getCommandNodes(e);O(t,a.length===F.length,`frontier reduction must match the published 256-row hierarchy and finalizer`);for(let[e,n]of a.entries())if(i!==void 0){O(t,n.type===`compute`,`frontier reduction must declare compute nodes`);let r=R.getGate(i,e+1);h.push({...n,condition:r.condition,resources:[...n.resources??[],...r.extraResources]})}else h.push(n)};B(`initial-frontier`),S(`initialize-control`,{invocationCount:L,bindings:[w,v(`frontier`,N),b(`control`,P),...R.initializationBindings],declarations:p+q+ue(d),body:`
  var start = false;
  if (index == 0u) {
    let state = select(LEVEL_INVALID, frontier[frontierOffset], hasValidStreamPowerSettings());
    control[controlOffset] = 0u;
    control[controlOffset + 1u] = state;
    control[controlOffset + 2u] = 0u;
    start = state == LEVEL_READY;
  }
  ${R.initialize}`});for(let e=0;e<u;e++){let t=`forward-${e}`;S(`${t}-assign-level`,{variant:`stream-power-assign-level`,invocationCount:r,bindings:[v(`flags`,M),v(`control`,P),b(`levels`,A)],declarations:q,body:`
  if (flags[flagsOffset + index] == LEVEL_READY) {
    levels[levelsOffset + index] = control[controlOffset] + 1u;
  }`,...R.getGate(e,0)}),B(t,e),S(`${t}-advance`,{variant:`stream-power-advance-frontier`,invocationCount:1,bindings:[v(`frontier`,N),b(`control`,P),R.nextBinding(e)],declarations:q,body:`
  let nextRound = control[controlOffset] + 1u;
  control[controlOffset] = nextRound;
  let state = frontier[frontierOffset];
  control[controlOffset + 1u] = state;
  let hasNextLevel = state == LEVEL_READY;
  ${R.advance}`,...R.getGate(e,F.length+1)})}S(`initialize-reverse`,{invocationCount:L,bindings:[b(`control`,P),...z.initializationBindings],declarations:q,body:`
  var start = false;
  if (index == 0u) {
    let state = control[controlOffset + 1u];
    let level = control[controlOffset];
    start = level > 0u && (state == LEVEL_FINISHED || state == LEVEL_READY);
    control[controlOffset + 2u] = select(0u, level, start);
  }
  ${z.initialize}`});for(let e=0;e<u;e++)S(`reverse-${e}-solve`,{variant:`stream-power-solve-level`,invocationCount:r,bindings:[C,w,E,D,v(`receivers`,k),v(`levels`,A),v(`control`,P),b(`incised`,j)],declarations:p+de,body:fe,...z.getGate(e,0)}),S(`reverse-${e}-advance`,{variant:`stream-power-advance-reverse`,invocationCount:1,bindings:[b(`control`,P),z.nextBinding(e)],body:`
  let level = control[controlOffset + 2u];
  control[controlOffset + 2u] = level - 1u;
  let nextRound = control[controlOffset] - level + 1u;
  let hasNextLevel = level > 1u;
  ${z.advance}`,...z.getGate(e,1)});let V=_(`transfers`,`float32`,8*r),H=[C,v(`incised`,j),v(`receivers`,k),w],U=p+pe;S(`thermal-transfers`,{invocationCount:r,bindings:[...H,v(`control`,P),b(`transfers`,V)],declarations:U,body:me}),S(`thermal-gather`,{invocationCount:r,bindings:[...H,v(`transfers`,V),b(`result`,l.elevation),b(`resultValidity`,l.validity)],declarations:U+ie,body:he});let W=_(`thermal-material-bins`,`uint32`,T);h.push(x(e,{id:`${t}-clear-thermal-ledger`,operation:f,view:W,type:`u32`,value:`0u`})),S(`measure-thermal-change`,{invocationCount:r,bindings:[...H,v(`result`,l.elevation),v(`control`,P),y(`materialBins`,W,`atomic`)],declarations:U+ne,body:`
  let state = control[controlOffset + 1u];
  if ((state != LEVEL_FINISHED && state != LEVEL_READY) ||
      receivers[receiversOffset + index] == ROUTE_ABSENT) { return; }
  let original = getBed(index);
  let stored = result[resultOffset + index];
  if (bitcast<u32>(stored) == bitcast<u32>(original)) { return; }
  let cellArea = getCellArea(index);
  // Subtract the before and after products in integers. A float subtraction here
  // would discard small losses when the elevation change is much larger.
  accumulateMaterialProduct(INITIAL_MATERIAL, original, cellArea);
  accumulateMaterialProduct(STORED_MATERIAL, stored, cellArea);`});let{status:G}=l;return S(`publish-status`,{invocationCount:1,bindings:[v(`control`,P),v(`materialBins`,W),b(`iterationCount`,G.iterationCount),b(`converged`,G.converged),b(`iterationLimitReached`,G.iterationLimitReached),b(`validity`,G.validity),b(`massResidual`,G.massResidual)],declarations:ae+q+te,body:`
  let state = control[controlOffset + 1u];
  let complete = state == LEVEL_FINISHED;
  let limited = state == LEVEL_READY;
  iterationCount[iterationCountOffset] = control[controlOffset];
  converged[convergedOffset] = select(0u, 1u, complete);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, limited);
  let usable = complete || limited;
  validity[validityOffset] = u32(usable);
  if (usable) {
    let stored = readMaterial(1u);
    let original = readMaterial(0u);
    let residualBits = encodeMaterial(combineMaterial(stored, original, true));
    massResidual[massResidualOffset] = bitcast<f32>(residualBits);
  } else {
    massResidual[massResidualOffset] = getQuietNaN();
  }`}),h}var Z=[`iterationCount`,`iterationLimitReached`,`converged`,`validity`,`massResidual`],be=class{id;estimatedCommandNodeCount;props;cellCount;constructor(e){let t=_(e,[`id`,`grid`,`cellSizeMode`,`elevation`,`flowDirections`,`drainageArea`,`parameters`,`maximumIterations`,`output`]),n=t.id??`terrain-stream-power-erosion`,r=t.cellSizeMode??`uniform`;O(n,t.grid!=null,`grid must supply raster metadata`),O(n,Array.isArray(t.grid.affine),`grid.affine must contain six finite values`);let s=w(t.grid),d=oe(n,s,r),f=t.maximumIterations??64;c(n,`maximumIterations`,f,0,512),O(n,t.elevation!=null,`elevation must supply a float32 raster band`);let p=_(t.elevation,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);O(n,typeof p.id==`string`&&p.id.length>0,`elevation.id must be nonempty`),O(n,p.storage!=null,`elevation.storage must supply float32 buffer storage`);let m=_(p.storage,[`kind`,`values`]);O(n,p.format===`float32`&&m.kind===`buffer`,`elevation must have float32 buffer storage`),O(n,(p.scale===void 0||p.scale===1)&&(p.offset===void 0||p.offset===0),`elevation scale must be 1 and offset must be 0 when supplied`),O(n,p.noDataValue===void 0||Number.isNaN(p.noDataValue),`elevation.noDataValue must be omitted or NaN; encode finite missing values in elevation.validity`);let h={...p,storage:m};O(n,t.output!=null,`output must supply elevation, validity, and status views`);let g=_(t.output,[`elevation`,`validity`,`status`]);O(n,g.status!=null,`output.status must supply erosion status views`),a(n,g.status,Z,e=>`output.status.${String(e)} is unsupported`);let v=_(g.status,Z),y={...g,status:v},b=[[`elevation.storage.values`,m.values,`float32`,d],...h.validity===void 0?[]:[[`elevation.validity`,h.validity,`uint32`,d]],[`flowDirections`,t.flowDirections,`uint32`,d],[`drainageArea`,t.drainageArea,`float32`,d],[`parameters`,t.parameters,`float32`,11]],ee=[[`output.elevation`,y.elevation,`float32`,d],[`output.validity`,y.validity,`uint32`,d],...Z.map(e=>[`output.status.${e}`,v[e],e===`massResidual`?`float32`:`uint32`,1])],x=new Map;for(let[e,t,r,a]of b)o(n,e,t,a),l(t,[r],`${n} ${e}`),x.set(i(t),e);for(let[e,t,r,a]of ee){o(n,e,t,a),l(t,[r],`${n} ${e}`);let s=i(t),c=x.get(s);O(n,c===void 0,`${e} must use a distinct physical buffer; conflicts with ${c}`),x.set(s,e)}let S=X(d).length;this.estimatedCommandNodeCount=9+S+(5+S)*f,u(n,this.estimatedCommandNodeCount),this.id=n,this.cellCount=d,this.props={...t,grid:s,cellSizeMode:r,elevation:h,maximumIterations:f,output:y}}getCommandNodes(e){let{id:t,props:n,cellCount:i}=this;r(t,e,[n.elevation.storage.values,n.elevation.validity,n.flowDirections,n.drainageArea,n.parameters,n.output.elevation,n.output.validity,...Object.values(n.output.status)]);let a=n.maximumIterations!==0||n.elevation.validity?8:7;s(t,`erosion storage bindings per shader stage`,a,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let o=X(i),c=_e(n.maximumIterations??64);for(let[n,r]of[[i],[c],[T],...o])b(e,{id:t,operation:I,bindings:[],invocationCount:n,workgroupSize:r??v(n)});return E(e,t,n,{"thermal edge volumes":8*Float32Array.BYTES_PER_ELEMENT*i,"thermal material bins":Uint32Array.BYTES_PER_ELEMENT*T,"forward dispatch table":Y(c,2+o.length),"reverse dispatch table":Y(c,2)}),ye(e,t,n,i)}},Q=48,xe=27,$=1296,Se={columns:Q,rows:xe},Ce=N({parameters:F,caption:`Elevation change in meters. Blue marks lowering and red marks deposition.`,createInputs:()=>{let e=M({width:Q,height:xe}),t=new Float32Array($),n=new Uint32Array($),r=new Float32Array($).fill(1),i=e=>13+4*Math.sin(e/8);for(let e=0;e<Q;e++){let a=47-e;for(let o=0;o<xe;o++){let s=o*Q+e,c=.32*Math.abs(o-i(e))**1.6*(.4+.6*a/47);if(t[s]=1+.24*a+c,a===0)continue;let l=Math.sign(Math.round(i(e+1))-o);n[s]=l<0?128:l>0?2:1,r[s+1+l*Q]+=r[s]}}return{grid:e,elevation:t,flowDirections:n,drainageArea:r}},build(e,{grid:t,elevation:n,flowDirections:r,drainageArea:i}){let a=e.upload(`source-elevation`,`float32`,n),o=e.allocate(`stream-power-parameters`,`float32`,11),s=e.allocate(`revised-elevation`,`float32`,$),c=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new be({grid:t,elevation:j(a.view,t),flowDirections:e.upload(`flow-directions`,`uint32`,r).view,drainageArea:e.upload(`drainage-area`,`float32`,i).view,parameters:o.view,maximumIterations:Q,output:{elevation:s.view,validity:e.allocate(`validity`,`uint32`,$).view,status:{iterationCount:c(`iteration-count`),converged:c(`converged`),iterationLimitReached:c(`iteration-limit-reached`),validity:c(`status-validity`),massResidual:e.allocate(`mass-residual`,`float32`,1).view}}}));let l=e.allocate(`elevation-change`,`float32`,$);return e.graph.add(new A({cellCount:$,a:s.view,b:a.view,parameters:e.upload(`difference-parameters`,`float32`,k({operation:`subtract`})).view,output:{values:l.view}})),{outputs:{original:a,change:l},update:({erodibility:e,thermalRelaxation:n})=>o.write(G({erodibility:e,thermalRelaxation:n,talusAngle:20},t))}},interaction:P(F,{kind:`pad`,hint:`incision and relaxation`,x:`erodibility`,y:`thermalRelaxation`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`raster`,...Se,values:e.original,context:!0,ramp:`grey`,range:[1,45],hillshade:.8,elevation:12,smoothing:!0},{layer:`raster`,...Se,values:e.change,ramp:`diverging`,range:[-1.25,1.25],alpha:.8,smoothing:!0}]});export{Ce as default};