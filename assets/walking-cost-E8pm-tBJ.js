import{r as e,t}from"./raster-storage-preflight-7PdhsIKy.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{r as i}from"./analysis-validation-error-CvcPbFHS.js";import{l as a,v as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as c}from"./status-MPS6789t.js";import{r as l,s as u,u as d}from"./raster-grid-004g_EJ0.js";import{b as f,c as p,d as m,i as h,l as g,m as _,p as v,r as y,t as b,v as x}from"./raster-band-utils-CSuUYOxG.js";import{s as S,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as w}from"./wgsl-common-BKrfDSni.js";import{n as T}from"./raster-grid-metadata-DO6MhI3g.js";import{n as E}from"./walking-model-wgsl-B31klx9L.js";import{a as ee,i as D,n as O,o as k,r as A,s as j,t as M}from"./raster-expansion-utils-Cvwnu3CN.js";import{t as N}from"./raster-band-CkYV6eRc.js";import{t as P}from"./gpu-raster-grid-Czdi1kaA.js";import{n as F}from"./define-run-CmSjKmXo.js";import{a as I,g as L}from"./terrain-CcCFv0Z5.js";import{o as te,s as ne}from"./pointer-overlay-BrluZLp7.js";import{Gs as R}from"./entry-preview-BpX85BBF.js";import{t as re}from"./bands-B1XJ904f.js";import{a as z,i as B,r as V}from"./gestures-1xRYRQUE.js";function H(e,t=`snapshotRasterWalkingModel`){if(e===void 0)return;typeof e==`object`&&e||i(t,!1,`model.kind must be tobler or grass (received ${String(e)})`);let n=e.kind;if(i(t,n===`tobler`||n===`grass`,`model.kind must be tobler or grass (received ${String(n)})`),n===`tobler`)return Object.freeze({kind:n});let a=r(e,[`coefficients`,`downhillSlopeThreshold`]);return i(t,Array.isArray(a.coefficients)&&a.coefficients.length===4&&Array.from(a.coefficients).every(Number.isFinite),`model.coefficients must be four finite numbers (received ${a.coefficients?.length??`no`} entries)`),i(t,Number.isFinite(a.downhillSlopeThreshold)&&a.downhillSlopeThreshold<0,`model.downhillSlopeThreshold must be negative and finite (received ${a.downhillSlopeThreshold})`),Object.freeze({...a,kind:n,coefficients:Object.freeze([...a.coefficients])})}var U=2**-126,W=Math.round(1/b),G=BigInt(W)**2n-1n;function K(e){let t=e>>>23&255,n=e&8388607|(t===0?0:8388608),r=BigInt(n)<<BigInt(Math.max(0,t-1));return e>>>31?-r:r}function q(e,t){_(e,t);let[n,r,,a,o]=t.affine;i(e,J([Math.fround(n),Math.fround(r),Math.fround(a),Math.fround(o)],!1),`grid.affine packed pixel axes must have finite float32 lengths, a component of magnitude at least 2^-126 per axis, and a normalized axis dot product within ${b} of zero`)}function J(e,t){let n=e[0],r=e[1],i=e[2],a=e[3];if(t&&(r!==0||i!==0||!Number.isFinite(e[4])||!Number.isFinite(e[5])))return!1;let o=Math.hypot(n,i),s=Math.hypot(r,a);if(!(Math.max(Math.abs(n),Math.abs(i))>=U)||!(Math.max(Math.abs(r),Math.abs(a))>=U)||!Number.isFinite(Math.fround(o))||!Number.isFinite(Math.fround(s)))return!1;if((n===0||r===0)&&(i===0||a===0))return!0;let c=new Uint32Array(Float32Array.of(n,i,r,a).buffer),[l,u,d,f]=Array.from(c,K),p=l*d+u*f,m=l*f-u*d;return p*p*G<=m*m}var Y=`
fn addWalkingAngleTerm(
  total: ptr<function, array<u32, 144>>, coordinates: vec4<u32>, factors: vec2<u32>
) {
  let exponents = (coordinates >> vec4<u32>(23u)) & vec4<u32>(0xffu);
  let magnitudes = coordinates & vec4<u32>(0x7fffffffu);
  if (any(magnitudes == vec4<u32>(0u))) { return; }
  let significands = (coordinates & vec4<u32>(0x7fffffu)) |
    select(vec4<u32>(0x800000u), vec4<u32>(0u), exponents == vec4<u32>(0u));
  let shifts = max(exponents, vec4<u32>(1u)) - vec4<u32>(1u);
  let shift = shifts.x + shifts.y + shifts.z + shifts.w;
  var digits: array<u32, 18>;
  digits[0] = 1u;
  var multipliers = array<u32, 6>(
    significands.x, significands.y, significands.z, significands.w, factors.x, factors.y
  );
  for (var factor = 0u; factor < 6u; factor++) {
    var carry = 0u;
    // (255 * multiplier + carry) fits one u32 for a 24-bit multiplier.
    for (var digit = 0u; digit < 18u; digit++) {
      let product = digits[digit] * multipliers[factor] + carry;
      digits[digit] = product & 0xffu;
      carry = product >> 8u;
    }
  }
  let firstDigit = shift / 8u;
  var carry = 0u;
  for (var digit = 0u; digit < 18u; digit++) {
    let slot = firstDigit + digit;
    let sum = (*total)[slot] + (digits[digit] << (shift % 8u)) + carry;
    (*total)[slot] = sum & 0xffu;
    carry = sum >> 8u;
  }
  for (var slot = firstDigit + 18u; slot < 144u && carry != 0u; slot++) {
    let sum = (*total)[slot] + carry;
    (*total)[slot] = sum & 0xffu;
    carry = sum >> 8u;
  }
}

fn walkingAxesAreOrthogonal(columnAxis: vec2<f32>, rowAxis: vec2<f32>) -> bool {
  let column = bitcast<vec2<u32>>(columnAxis);
  let row = bitcast<vec2<u32>>(rowAxis);
  let columnZero = (column & vec2<u32>(0x7fffffffu)) == vec2<u32>(0u);
  let rowZero = (row & vec2<u32>(0x7fffffffu)) == vec2<u32>(0u);
  if ((columnZero.x || rowZero.x) && (columnZero.y || rowZero.y)) { return true; }

  // (denominator² - 1) * dot² <= cross². The abde mixed term changes sides by sign.
  let squaredDotFactors = vec2<u32>(${W-1}u, ${W+1}u);
  let mixedFactors = vec2<u32>(${W}u, ${2*W}u);
  var left: array<u32, 144>;
  var right: array<u32, 144>;
  addWalkingAngleTerm(&left, vec4<u32>(column.x, column.x, row.x, row.x), squaredDotFactors);
  addWalkingAngleTerm(&left, vec4<u32>(column.y, column.y, row.y, row.y), squaredDotFactors);
  addWalkingAngleTerm(&right, vec4<u32>(column.x, column.x, row.y, row.y), vec2<u32>(1u));
  addWalkingAngleTerm(&right, vec4<u32>(column.y, column.y, row.x, row.x), vec2<u32>(1u));
  if (((column.x ^ column.y ^ row.x ^ row.y) >> 31u) == 0u) {
    addWalkingAngleTerm(&left, vec4<u32>(column, row), mixedFactors);
  } else {
    addWalkingAngleTerm(&right, vec4<u32>(column, row), mixedFactors);
  }
  for (var slot = 144u; slot > 0u; slot--) {
    if (left[slot - 1u] != right[slot - 1u]) { return left[slot - 1u] < right[slot - 1u]; }
  }
  return true;
}
`;function X(e,t){let n=t?`if (((bitcast<u32>(rowAxis.x) | bitcast<u32>(columnAxis.y)) & 0x7fffffffu) != 0u ||
      !isFiniteValue(${e(4)}) || !isFiniteValue(${e(5)})) { return false; }`:``,r=t?``:` && walkingAxesAreOrthogonal(columnAxis, rowAxis)`;return`${t?``:Y}
fn packedAffineIsValid() -> bool {
  let columnAxis = vec2<f32>(${e(0)}, ${e(2)});
  let rowAxis = vec2<f32>(${e(1)}, ${e(3)});
  ${n}
  if (!isFiniteValue(columnAxis.x) || !isFiniteValue(columnAxis.y) ||
      !isFiniteValue(rowAxis.x) || !isFiniteValue(rowAxis.y)) { return false; }
  let columnScale = max(abs(columnAxis.x), abs(columnAxis.y));
  let rowScale = max(abs(rowAxis.x), abs(rowAxis.y));
  let minimumComponent = ${C(U)};
  if (columnScale < minimumComponent || rowScale < minimumComponent) { return false; }
  // Scaling keeps length evaluation finite for intermediate values.
  return isFiniteValue(columnScale * length(columnAxis / columnScale)) &&
    isFiniteValue(rowScale * length(rowAxis / rowScale))${r};
}`}var Z=128;function ie(e,t,n=new Float32Array(16)){let a=`getGPURasterWalkingCostParameterValues`;g(a,n,16);let o=r(t,[`width`,`height`,`affine`,`pixelInterpretation`]),c={...o,affine:[...o.affine]};q(a,c);let u=e.frictionWeight??1,d=H(e.model,a);s(a,`frictionWeight`,u,0);let f;if(d?.kind===`grass`){d.coefficients.forEach((e,t)=>s(a,`model.coefficients[${t}]`,e));let e=Math.fround(d.downhillSlopeThreshold);i(a,Number.isFinite(e)&&e<0,`model.downhillSlopeThreshold must encode as a finite float32 value less than 0`),f=[...d.coefficients,e]}let[p,m,,h,_]=c.affine,{northEdge:v,southEdge:y}=l(c);return n.fill(0,0,16),n.set([p,m,h,_,v,y,u],0),f&&n.set(f,8),n}function ae(e,t){i(e,t.model===void 0||t.model.kind===`tobler`||t.model.kind===`grass`,`model.kind must be 'tobler' or 'grass' (received ${String(t.model?.kind)})`),s(e,`frictionWeight`,t.frictionWeight??1,0),t.model?.kind===`grass`&&(i(e,t.model.coefficients.length===4&&t.model.coefficients.every(Number.isFinite),`model.coefficients must be four finite numbers`),i(e,Number.isFinite(t.model.downhillSlopeThreshold)&&t.model.downhillSlopeThreshold<0,`model.downhillSlopeThreshold must be a negative finite number`))}function oe(e){let t=r(e,[`id`,`grid`,`elevation`,`friction`,`sources`,`parameters`,`cellSizeMode`,`model`,`maximumIterations`,`output`]),n=r(t.output,[`costs`,`validity`,`status`]);return Object.freeze({...t,grid:T(t.grid),model:H(t.model),elevation:Object.freeze(p(t.elevation)),friction:Object.freeze(p(t.friction)),output:Object.freeze({...n,status:r(n.status,[`converged`,`iterationLimitReached`,`iterationCount`,`invalidCount`])})})}var se=class{id;props;estimatedCommandNodeCount;constructor(e){ae(e.id??`raster-walking-cost`,{model:e.model});let t=oe(e);this.id=t.id??`raster-walking-cost`,this.props=t;let{id:n}=this;f(n,t.elevation,t.grid),f(n,t.friction,t.grid),D(n,`elevation`,t.elevation),D(n,`friction`,t.friction),k(n,t,{sources:[`uint32`],parameters:[`float32`],"output.costs":[`float32`],"output.validity":[`uint32`],"output.status.converged":[`uint32`],"output.status.iterationLimitReached":[`uint32`],"output.status.iterationCount":[`uint32`],"output.status.invalidCount":[`uint32`]},[`output.status.iterationLimitReached`,`output.status.iterationCount`,`output.status.invalidCount`]),i(n,!!t.output.status.converged,`output.status.converged is required; provide a uint32 convergence view`);let r=j(n,t.grid,[...y(t.elevation),...y(t.friction),t.sources,t.parameters],a(t.output));A(t.sources,r,n,`sources`),A(t.output.costs,r,n,`output.costs`),A(t.output.validity,r,n,`output.validity`),A(t.output.status.converged,1,n,`output.status.converged`),A(t.output.status.iterationLimitReached,1,n,`output.status.iterationLimitReached`),A(t.output.status.iterationCount,1,n,`output.status.iterationCount`),A(t.output.status.invalidCount,1,n,`output.status.invalidCount`),c(n,t.output.status),d(n,t.cellSizeMode),v(n,t.grid,t.cellSizeMode),q(n,t.grid),x(n,t.parameters,16);let s=t.maximumIterations??Z;i(n,Number.isInteger(s)&&s>0,`maximumIterations must be a positive integer`),this.estimatedCommandNodeCount=5+O(s+1),o(n,this.estimatedCommandNodeCount)}getCommandNodes(r){m(this.id,r,this.props.elevation,[]),m(this.id,r,this.props.friction,[]);let i=this.props,o=i.grid.width*i.grid.height;e(r,this.id,[...y(i.elevation),...y(i.friction),i.sources,i.parameters,...a(i.output)],{"walking surface":(o+1)*8,"canonical band and cost planes":o*4,"iteration state":16,"iteration gates":t((i.maximumIterations??Z)+1)});let{id:s,props:c}=this,{grid:l,output:d}=c,f=l.width*l.height;ee(s,r,[...y(c.elevation),...y(c.friction),c.sources,c.parameters,...a(d)]);let p=h(r,`${s}-elevation`,c.elevation,l,!0),g=h(r,`${s}-friction`,c.friction,l,!0),_=n(r,`${s}-surface`,`float32x2`,f+1),v=`surface[surfaceOffset + ${f}u * 2u]`,b=n(r,`${s}-first`,`float32`,f),x=n(r,`${s}-second`,`float32`,f),C=c.parameters,T=c.cellSizeMode??`uniform`,D=e=>`settings[settingsOffset + ${e}u]`,O=c.model?.kind===`grass`?`fn parametersMatchModel() -> bool {
  return ${D(12)} < 0.0 && isFiniteValue(${D(8)}) && isFiniteValue(${D(9)}) &&
    isFiniteValue(${D(10)}) && isFiniteValue(${D(11)}) && isFiniteValue(${D(12)});
}`:`fn parametersMatchModel() -> bool {
  return ${D(8)} == 0.0 && ${D(9)} == 0.0 && ${D(10)} == 0.0 &&
    ${D(11)} == 0.0 && ${D(12)} == 0.0;
}`,k=[...p.nodes,...g.nodes,S(r,{id:`${s}-prepare`,operation:`GPURasterWalkingCost`,invocationCount:f,bindings:[{name:`elevation`,view:p.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:p.band.validity,type:`u32`,access:`read`},{name:`friction`,view:g.band.storage.values,type:`f32`,access:`read`},{name:`frictionValidity`,view:g.band.validity,type:`u32`,access:`read`},{name:`sources`,view:c.sources,type:`u32`,access:`read`},{name:`surface`,view:_,type:`f32`,access:`read_write`},{name:`first`,view:b,type:`f32`,access:`read_write`}],body:`let valid = elevationValidity[elevationValidityOffset + index] != 0u
    && frictionValidity[frictionValidityOffset + index] != 0u
    && friction[frictionOffset + index] >= 0.0;
  // Invalid cells carry NaN elevation, so no neighbor relaxes through them.
  surface[surfaceOffset + index * 2u] = select(
    bitcast<f32>(0x7fc00000u | (index & 0u)),
    elevation[elevationOffset + index],
    valid
  );
  surface[surfaceOffset + index * 2u + 1u] = friction[frictionOffset + index];
  first[firstOffset + index] = select(
    bitcast<f32>(0x7f800000u | (index & 0u)),
    0.0,
    valid && sources[sourcesOffset + index] != 0u
  );`}),S(r,{id:`${s}-check-parameters`,operation:`GPURasterWalkingCost`,variant:`check-parameters`,invocationCount:1,bindings:[{name:`settings`,view:C,type:`f32`,access:`read`},{name:`surface`,view:_,type:`f32`,access:`read_write`},...d.status.invalidCount?[{name:`invalidCount`,view:d.status.invalidCount,type:`u32`,access:`read_write`}]:[]],declarations:`${w}
${O}
${X(D,T!==`uniform`)}`,body:`let invalidParameters = select(1u, 0u, parametersMatchModel() && packedAffineIsValid());
  ${v} = f32(invalidParameters);
  ${d.status.invalidCount?`invalidCount[invalidCountOffset] = invalidParameters;`:``}`})],A=c.model?.kind===`grass`?`let energy = ${D(8)} * groundDistance
    + select(
      select(${D(10)} * rise, ${D(11)} * rise, slope < ${D(12)}),
      ${D(9)} * rise,
      rise > 0.0
    );`:`let energy = getToblerTransitionEnergy(groundDistance, slope);`,j=T===`uniform`?``:`let rowFraction = (f32(row) + 0.5 + 0.5 * rowStep) / f32(HEIGHT);
  let edge = mix(${D(4)}, ${D(5)}, rowFraction);
  ${u(T)}
  worldStep = worldStep * groundScale;`,N=`${w}
${c.model?.kind===`grass`?``:E}
const WIDTH: u32 = ${l.width}u;
const HEIGHT: u32 = ${l.height}u;

// Ground length of the step from a cell in this row to the neighbor at (columnOffset, rowOffset).
fn getStepDistance(row: i32, columnOffset: i32, rowOffset: i32) -> f32 {
  let columnStep = f32(columnOffset);
  let rowStep = f32(rowOffset);
  var worldStep = vec2<f32>(
    ${D(0)} * columnStep + ${D(1)} * rowStep,
    ${D(2)} * columnStep + ${D(3)} * rowStep
  );
  ${j}
  return length(worldStep);
}

// Cost of stepping from the neighbor to this cell: movement energy plus averaged friction.
fn getTransitionCost(
  elevation: f32,
  friction: f32,
  neighborElevation: f32,
  neighborFriction: f32,
  groundDistance: f32
) -> f32 {
  let rise = elevation - neighborElevation;
  let slope = rise / groundDistance;
  ${A}
  return energy + ${D(6)} * 0.5 * (friction + neighborFriction) * groundDistance;
}`,P=b,F=x;return k.push(...M(r,{id:`${s}-iterate`,operation:`GPURasterWalkingCost`,invocationCount:f,roundCount:(c.maximumIterations??Z)+1,status:d.status,createRound:({nodeId:e,slotBinding:t,markChangedWGSL:n,condition:i,extraResources:a},o)=>{let s=S(r,{id:e,operation:`GPURasterWalkingCost`,variant:`relaxation-round`,invocationCount:f,bindings:[{name:`surface`,view:_,type:`f32`,access:`read`},{name:`previous`,view:P,type:`f32`,access:`read`},{name:`next`,view:F,type:`f32`,access:`read_write`},{name:`status`,view:o,type:`atomic<u32>`,access:`read_write`},{name:`settings`,view:C,type:`f32`,access:`read`},t],declarations:N,body:`let elevation = surface[surfaceOffset + index * 2u];
  let friction = surface[surfaceOffset + index * 2u + 1u];
  let original = previous[previousOffset + index];
  var best = original;
  if (isFiniteValue(elevation) && ${v} == 0.0) {
    let column = i32(index % WIDTH);
    let row = i32(index / WIDTH);
    for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
      for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
        if (columnOffset == 0 && rowOffset == 0) { continue; }
        let neighborColumn = column + columnOffset;
        let neighborRow = row + rowOffset;
        if (neighborColumn < 0 || neighborRow < 0 || neighborColumn >= i32(WIDTH) || neighborRow >= i32(HEIGHT)) { continue; }
        let neighbor = u32(neighborRow) * WIDTH + u32(neighborColumn);
        let neighborElevation = surface[surfaceOffset + neighbor * 2u];
        if (!isFiniteValue(neighborElevation)) { continue; }
        let groundDistance = getStepDistance(row, columnOffset, rowOffset);
        if (groundDistance <= 0.0) { continue; }
        let cost = getTransitionCost(
          elevation,
          friction,
          neighborElevation,
          surface[surfaceOffset + neighbor * 2u + 1u],
          groundDistance
        );
        if (cost >= 0.0 && isFiniteValue(cost)) {
          best = min(best, previous[previousOffset + neighbor] + cost);
        }
      }
    }
  }
  next[nextOffset + index] = best;
  if (best < original) { ${n} }`,condition:i,extraResources:a});return[P,F]=[F,P],s}}),S(r,{id:`${s}-publish`,operation:`GPURasterWalkingCost`,invocationCount:f,bindings:[{name:`previous`,view:P,type:`f32`,access:`read`},{name:`surface`,view:_,type:`f32`,access:`read`},{name:`costs`,view:d.costs,type:`f32`,access:`read_write`},{name:`validity`,view:d.validity,type:`u32`,access:`read_write`}],declarations:w,body:`// The current iterate is always published; status.converged says whether it is final.
  let valid = isFiniteValue(surface[surfaceOffset + index * 2u]);
  costs[costsOffset + index] = select(
    bitcast<f32>(0x7fc00000u | (index & 0u)),
    previous[previousOffset + index],
    valid
  );
  validity[validityOffset + index] = u32(valid);`})),k}},Q=ne(R,`sourceX`);function $(e){return e===1?{kind:`grass`,coefficients:[.8,1.2,.5,2],downhillSlopeThreshold:-.1}:{kind:`tobler`}}var ce=F({parameters:R,rebuildOn:[`model`,`maximumIterations`],caption:`Terrain, friction and a source in; the walking time to every cell out.`,createInputs:async e=>{let t=await I(e,44),{elevation:n,rows:r}=t,i=n.map(e=>e<790?4:1);return{...t,friction:i,sourceRow:Math.floor(r/2)}},build(e,t,n){let r=t.values.length,i=P({width:t.columns,height:t.rows,cellSize:t.cellSize}),a=e.upload(`elevation`,`float32`,t.elevation),o=e.upload(`friction`,`float32`,t.friction),s=e.allocate(`sources`,`uint32`,r),c=e.allocate(`costs`,`float32`,r),l=e.allocate(`validity`,`uint32`,r),u=e.allocate(`converged`,`uint32`,1),d=e.allocate(`parameters`,`float32`,16);return e.graph.add(new se({grid:i,elevation:N(a.view,i,{id:`elevation`}),friction:N(o.view,i,{id:`friction`}),sources:s.view,parameters:d.view,model:$(n.model),maximumIterations:n.maximumIterations,output:{costs:c.view,validity:l.view,status:{converged:u.view}}})),{outputs:{terrainContext:L(e,t.detail),costs:c},update:e=>{d.write(ie({frictionWeight:e.frictionWeight,model:$(e.model)},i));let n=new Uint32Array(r),a=Math.round(e.sourceX*(t.columns-1));n[t.sourceRow*t.columns+a]=1,s.write(n)}}},interaction:{kind:`place`,hint:`place the walker`,rest:({inputs:e})=>[(Math.round(Q.default*(e.columns-1))+.5)/e.columns,(Math.floor(e.rows/2)+.5)/e.rows],resolve:(e,{inputs:t,outputs:n,world:r,peek:i})=>{let{column:a,row:o}=V(t,r,e);t.sourceRow=o;let s=i(n.costs),c=0;if(s)for(let e of s)Number.isFinite(e)&&(c=Math.max(c,e));return{values:{sourceX:te(a/(t.columns-1),Q.min,Q.max)},rerun:!0,glyphs:[B(t,r,a,o,1),{shape:`crosshair`,at:z(t,r,a,o)}],readout:`source [${a}, ${o}] | farthest ${(c/3600).toFixed(1)} h`}}},draw:({inputs:e,outputs:t})=>[t.terrainContext,re(e,t.costs,{ramp:`sequential`,range:[0,28800],bands:12,alpha:.65,smoothing:!0})]});export{ce as default};