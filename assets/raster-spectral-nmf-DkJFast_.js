import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,o as i,r as a,s as o}from"./spectral-unmixing-parameters-BFNQXQT6.js";import{d as s,n as c}from"./construction-snapshot-DoJVhTks.js";import{_ as l,v as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d,o as f,t as p}from"./raster-kernel-utils-DFXVd3el.js";import{o as m,s as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as g}from"./raster-binding-validation-DX5ukTOn.js";import{n as _,t as v}from"./spectral-fit-status-kernel-DH7y1NB7.js";import{n as y}from"./define-run-CmSjKmXo.js";import{c as b}from"./pointer-overlay-BrluZLp7.js";import{Ic as x}from"./entry-preview-BpX85BBF.js";import{i as S,r as C}from"./gestures-1xRYRQUE.js";import{o as w}from"./labels-DCti69jO.js";function T(e,n,i,o){let{bandCount:c,cellCount:l,endmemberCount:u,output:f}=i,y=`GPURasterSpectralNMF`,b=7+l,x=b+l*u,S=x+u*c;g(e,n,[],{"factorization state":S*4});let C=s(e,`${n}-state`,`float32`,S),w=m(e,{id:`${n}-dispatch`,operation:y,shapes:[[1]]}),T=d(`state`,C,!0),E=[d(`values`,i.values),d(`parameters`,i.parameters),...i.mask?[d(`mask`,i.mask)]:[]],D=`
${v}
const SCALE: u32 = 4u;
const ENERGY: u32 = 5u;
const OBJECTIVE: u32 = 6u;
const USABLE: u32 = 7u;
const ABUNDANCES: u32 = ${b}u;
const ENDMEMBERS: u32 = ${x}u;
const ENDMEMBER_COUNT: u32 = ${u}u;`,O=`
${t(l,c,!!i.mask,!0)}
${D}
${a}
fn abundanceIndex(cell: u32, member: u32) -> u32 {
  return stateOffset + ABUNDANCES + cell * ENDMEMBER_COUNT + member;
}
fn endmemberIndex(member: u32, band: u32) -> u32 {
  return stateOffset + ENDMEMBERS + member * BAND_COUNT + band;
}
fn isUsable(cell: u32) -> bool {
  return state[stateOffset + USABLE + cell] != 0.0;
}
fn normalizedValue(cell: u32, band: u32) -> f32 {
  let scale = state[stateOffset + SCALE];
  return readSpectrum(cell, band) / select(1.0, scale, scale > 0.0);
}
fn objective() -> f32 {
  var sum = 0.0;
  for (var cell = 0u; cell < CELL_COUNT; cell++) {
    if (!isUsable(cell)) { continue; }
    for (var band = 0u; band < BAND_COUNT; band++) {
      var error = -normalizedValue(cell, band);
      for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
        error += state[abundanceIndex(cell, member)] * state[endmemberIndex(member, band)];
      }
      sum += error * error;
    }
  }
  return sum;
}
fn outputIsFinite(error: f32) -> bool {
  let scale = state[stateOffset + SCALE];
  let errorNorm = sqrt(error) * scale;
  if (!finite(error) || !finite(errorNorm * errorNorm)) { return false; }
  for (var entry = 0u; entry < ENDMEMBER_COUNT * BAND_COUNT; entry++) {
    if (!finite(state[stateOffset + ENDMEMBERS + entry] * scale)) { return false; }
  }
  return true;
}
fn multiplicativeUpdate(previous: f32, numerator: f32, denominator: f32) -> f32 {
  if (!finite(numerator) || !finite(denominator)) { return missing(); }
  if (denominator <= 0.0 || previous == 0.0) { return 0.0; }
  return previous * (numerator / denominator);
}`,k=[h(e,{id:`${n}-initialize`,operation:y,invocationCount:1,bindings:[...E,T,w.binding],declarations:O+r,body:`
${w.disarmWGSL}
state[stateOffset + FIT_VALID] = 0.0;
state[stateOffset + ITERATION_COUNT] = 0.0;
state[stateOffset + CONVERGED] = 0.0;
var usableCount = 0u;
var scale = 0.0;
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  let usable = usableSpectrum(cell);
  state[stateOffset + USABLE + cell] = select(0.0, 1.0, usable);
  if (!usable) { continue; }
  usableCount++;
  for (var band = 0u; band < BAND_COUNT; band++) {
    scale = max(scale, readSpectrum(cell, band));
  }
}
state[stateOffset + INVALID_COUNT] = f32(CELL_COUNT - usableCount);
if (!validTolerance(readTolerance()) || usableCount < ENDMEMBER_COUNT) { return; }

state[stateOffset + SCALE] = scale;
var energy = 0.0;
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  if (isUsable(cell)) {
    for (var band = 0u; band < BAND_COUNT; band++) {
      let value = normalizedValue(cell, band);
      energy += value * value;
    }
  }
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let entry = cell * ENDMEMBER_COUNT + member;
    let random = philoxUnitFloat(spectralRandomWord(entry, 706u));
    state[abundanceIndex(cell, member)] =
      select(0.0, (0.25 + 0.75 * random) / f32(ENDMEMBER_COUNT), isUsable(cell) && scale > 0.0);
  }
}
for (var entry = 0u; entry < ENDMEMBER_COUNT * BAND_COUNT; entry++) {
  let random = philoxUnitFloat(spectralRandomWord(entry, 707u));
  state[stateOffset + ENDMEMBERS + entry] = select(0.0, 0.25 + 0.75 * random, scale > 0.0);
}
state[stateOffset + ENERGY] = energy;
let error = objective();
state[stateOffset + OBJECTIVE] = error;
if (!outputIsFinite(error)) { return; }
state[stateOffset + FIT_VALID] = 1.0;
${w.armWGSL}`})];for(let t=0;t<o;t++)k.push(h(e,{id:`${n}-sweep-${t}`,operation:y,invocationCount:1,...w.getGate(0),bindings:[...E,T],declarations:O,body:`
// With X = H * W' (rows are cells), first update H by (XW)/(H(W'W)).
var gram: array<f32, ${u**2}>;
for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
  for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
    var product = 0.0;
    for (var band = 0u; band < BAND_COUNT; band++) {
      product += state[endmemberIndex(member, band)] * state[endmemberIndex(other, band)];
    }
    gram[member * ENDMEMBER_COUNT + other] = product;
  }
}
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  if (!isUsable(cell)) { continue; }
  var candidate: array<f32, ${u}>;
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    var numerator = 0.0;
    for (var band = 0u; band < BAND_COUNT; band++) {
      numerator += normalizedValue(cell, band) * state[endmemberIndex(member, band)];
    }
    var denominator = 0.0;
    for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
      denominator += gram[member * ENDMEMBER_COUNT + other] * state[abundanceIndex(cell, other)];
    }
    candidate[member] = multiplicativeUpdate(state[abundanceIndex(cell, member)], numerator, denominator);
    if (!finite(candidate[member])) { state[stateOffset + FIT_VALID] = 0.0; return; }
  }
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    state[abundanceIndex(cell, member)] = candidate[member];
  }
}

// Update W by (X'H)/(W(H'H)) using the updated H.
for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
  for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
    var product = 0.0;
    for (var cell = 0u; cell < CELL_COUNT; cell++) {
      if (isUsable(cell)) {
        product += state[abundanceIndex(cell, member)] * state[abundanceIndex(cell, other)];
      }
    }
    gram[member * ENDMEMBER_COUNT + other] = product;
  }
}
for (var band = 0u; band < BAND_COUNT; band++) {
  var candidate: array<f32, ${u}>;
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    var numerator = 0.0;
    for (var cell = 0u; cell < CELL_COUNT; cell++) {
      if (isUsable(cell)) {
        numerator += normalizedValue(cell, band) * state[abundanceIndex(cell, member)];
      }
    }
    var denominator = 0.0;
    for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
      denominator += gram[member * ENDMEMBER_COUNT + other] * state[endmemberIndex(other, band)];
    }
    candidate[member] = multiplicativeUpdate(state[endmemberIndex(member, band)], numerator, denominator);
    if (!finite(candidate[member])) { state[stateOffset + FIT_VALID] = 0.0; return; }
  }
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    state[endmemberIndex(member, band)] = candidate[member];
  }
}

state[stateOffset + ITERATION_COUNT] += 1.0;
let error = objective();
if (!outputIsFinite(error)) { state[stateOffset + FIT_VALID] = 0.0; return; }
let previous = state[stateOffset + OBJECTIVE];
state[stateOffset + OBJECTIVE] = error;
if (abs(previous - error) <= readTolerance() * state[stateOffset + ENERGY]) {
  state[stateOffset + CONVERGED] = 1.0;
}`}),h(e,{id:`${n}-gate-${t}`,operation:y,invocationCount:1,bindings:[d(`state`,C),w.binding],declarations:v,body:`
if (state[stateOffset + FIT_VALID] == 0.0 || state[stateOffset + CONVERGED] != 0.0) {
  ${w.disarmWGSL}
}`}));return k.push(h(e,{id:`${n}-publish-fit`,operation:y,invocationCount:Math.max(l,c*u),workgroupSize:64,bindings:[d(`state`,C),d(`abundances`,f.abundances,!0),d(`endmembers`,f.endmembers,!0),d(`residual`,f.residual,!0),d(`validity`,f.validity,!0)],declarations:`
${p}
${D}
const CELL_COUNT: u32 = ${l}u;
const ENDMEMBER_VALUE_COUNT: u32 = ${u*c}u;`,body:`
let usableFit = state[stateOffset + FIT_VALID] != 0.0;
if (index == 0u) {
  var value = missing();
  if (usableFit) {
    let errorNorm = sqrt(state[stateOffset + OBJECTIVE]) * state[stateOffset + SCALE];
    value = errorNorm * errorNorm;
  }
  residual[residualOffset] = value;
}
if (index < CELL_COUNT) {
  let usable = usableFit && state[stateOffset + USABLE + index] != 0.0;
  validity[validityOffset + index] = u32(usable);
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let entry = index * ENDMEMBER_COUNT + member;
    var value = missing();
    if (usable) { value = state[stateOffset + ABUNDANCES + entry]; }
    abundances[abundancesOffset + entry] = value;
  }
}
if (index < ENDMEMBER_VALUE_COUNT) {
  var value = missing();
  if (usableFit) { value = state[stateOffset + ENDMEMBERS + index] * state[stateOffset + SCALE]; }
  endmembers[endmembersOffset + index] = value;
}`}),_(e,n,y,C,f.status)),k}var E=class{id;props;maximumIterations;estimatedCommandNodeCount;constructor(t){let r=c(t,[`id`,`cellCount`,`bandCount`,`endmemberCount`,`values`,`mask`,`parameters`,`maximumIterations`,`output`]);this.id=r.id??`raster-spectral-nmf`,e(this.id,r.output!==null&&typeof r.output==`object`,`output must contain abundances, endmembers, residual, validity and status views`);let i=c(r.output,[`abundances`,`endmembers`,`residual`,`validity`,`status`]),a=n(this.id,i.status);this.props=Object.freeze({...r,output:Object.freeze({...i,status:a})}),this.maximumIterations=r.maximumIterations??64,this.estimatedCommandNodeCount=2*this.maximumIterations+3;let{id:s}=this,{cellCount:d,bandCount:f,endmemberCount:p}=r;l(s,`cellCount`,d,1,128),l(s,`bandCount`,f,1,32),l(s,`endmemberCount`,p,1,8),e(s,p<=d,`endmemberCount must be at most cellCount`),e(s,p<=f,`endmemberCount must be at most bandCount`),l(s,`maximumIterations`,this.maximumIterations,0,128),u(s,this.estimatedCommandNodeCount),o(s,this.props,[[`output.abundances`,i.abundances,`float32`,d*p],[`output.endmembers`,i.endmembers,`float32`,f*p],[`output.residual`,i.residual,`float32`,1,!0],[`output.validity`,i.validity,`uint32`,d]],[{inputs:[],outputs:[i.abundances,i.endmembers,i.residual,i.validity]},{inputs:[],outputs:Object.values(a)}],[],a)}getCommandNodes(e){let{id:t,props:n,maximumIterations:r}=this,{status:i,...a}=n.output;return f(t,e,[n.values,n.parameters,...n.mask?[n.mask]:[]],[...Object.values(a),...Object.values(i)]),T(e,t,n,r)}},D=12,O=10,k=120,A=y({parameters:x,rebuildOn:[`maximumIterations`],caption:`Orange and blue show two learned factors in a synthetic tile. The seed can change their order and scale.`,createInputs(){let e=new Float32Array(360),t=new Uint32Array(e.length).fill(1),n=new Float32Array(k);for(let r=0;r<k;r++){let i=r%D/11,a=Math.floor(r/D)/9,o=Math.max(0,1-1.9*Math.hypot(i-.22,a-.29)),s=Math.max(0,1-1.8*Math.hypot(i-.76,a-.7));n[r]=3*o,e.set([n[r],o+s,3*s],3*r),i>.42&&i<.58&&a>.44&&a<.66&&(t[3*r+1]=0)}return{columns:D,rows:O,spectra:e,mask:t,firstBand:n}},build(e,t,{maximumIterations:n,seed:r}){let a=e.allocate(`abundances`,`float32`,240),o=e.allocate(`residual`,`float32`,1),s=t=>e.allocate(t,`uint32`,1).view,c=e.upload(`parameters`,`uint32`,i({seed:r}));return e.graph.add(new E({cellCount:k,bandCount:3,endmemberCount:2,maximumIterations:n,values:e.upload(`spectra`,`float32`,t.spectra).view,mask:e.upload(`mask`,`uint32`,t.mask).view,parameters:c.view,output:{abundances:a.view,residual:o.view,endmembers:e.allocate(`endmembers`,`float32`,6).view,validity:e.allocate(`validity`,`uint32`,k).view,status:{iterationCount:s(`iteration-count`),converged:s(`converged`),iterationLimitReached:s(`iteration-limit-reached`),invalidCount:s(`invalid-count`)}}})),{outputs:{abundances:a,residual:o,firstBand:e.upload(`first-band`,`float32`,t.firstBand)},update:e=>c.write(i({seed:e.seed}))}},async afterRun({outputs:e,upload:t}){let n=await w(e.abundances),r=new Float32Array(480);for(let e=0;e<k;e++){let t=n[2*e],i=n[2*e+1];if(Number.isFinite(t+i)){let n=t/(t+.7),a=i/(i+.7);r.set([n,.34*n+.56*a,a,1],4*e)}}return t(`factor-colors`,`float32x4`,r)},interaction:{kind:`probe`,hint:`inspect a mixture`,rest:[.3,.38],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let{index:a,column:o,row:s}=C(t,r,e),c=i(n.abundances),l=i(n.residual)?.[0],u=`Waiting for factors`;if(c){let e=c[a*2],t=c[a*2+1];u=Number.isFinite(e+t)?`orange ${b(e)} · blue ${b(t)}`:`Cell excluded`}return{glyphs:[S(t,r,o,s)],readout:l!==void 0&&Number.isFinite(l)?`${u} · tile error ${b(l)}`:u}}},draw:({outputs:e,extra:t})=>[{layer:`raster`,context:!0,values:e.firstBand,columns:D,rows:O,range:[0,3]},...t?[{layer:`image`,colors:t,columns:D,rows:O}]:[]]});export{A as default};