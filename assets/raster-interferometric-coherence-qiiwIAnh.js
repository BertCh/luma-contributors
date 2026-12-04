import{D as e,N as t,O as n,P as r,_ as i,j as a,v as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as c}from"./analysis-validation-error-CvcPbFHS.js";import{rt as l}from"./dist-DkmyNt-b.js";import{t as u}from"./gpu-raster-DyQ7IG51.js";import{n as d}from"./construction-snapshot-DoJVhTks.js";import{i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as p,s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as h}from"./raster-band-utils-CSuUYOxG.js";import{n as g}from"./raster-binding-validation-DX5ukTOn.js";import{t as _}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{l as v,o as y,p as b}from"./wgsl-common-BKrfDSni.js";import{a as x,n as S}from"./raster-grid-metadata-DO6MhI3g.js";import{t as C}from"./raster-band-CkYV6eRc.js";import{n as w}from"./define-run-CmSjKmXo.js";import{al as T}from"./entry-preview-BpX85BBF.js";import{r as E,t as D}from"./bands-B1XJ904f.js";import{r as O}from"./gestures-1xRYRQUE.js";var k=`
fn loadPair(cellIndex: u32) -> vec4f {
  return vec4f(
    referenceReal[referenceRealOffset + cellIndex],
    referenceImaginary[referenceImaginaryOffset + cellIndex],
    secondaryReal[secondaryRealOffset + cellIndex],
    secondaryImaginary[secondaryImaginaryOffset + cellIndex]
  );
}`,A=`
fn addCalibrationOffset(product: f32, offset: f32, cellIndex: u32) -> f32 {
  if (!isFiniteValue(product) || !isFiniteValue(offset)) { return getQuietNaN(cellIndex); }
  return product + offset;
}

fn loadPair(cellIndex: u32) -> vec4f {
  let base = scaledComponentsOffset + cellIndex * 4u;
  return vec4f(
    addCalibrationOffset(scaledComponents[base], parameters[parametersOffset + 1u], cellIndex),
    addCalibrationOffset(scaledComponents[base + 1u], parameters[parametersOffset + 3u], cellIndex),
    addCalibrationOffset(scaledComponents[base + 2u], parameters[parametersOffset + 5u], cellIndex),
    addCalibrationOffset(scaledComponents[base + 3u], parameters[parametersOffset + 7u], cellIndex)
  );
}`,j=`
${y}
${b}
${k}

fn scaleComponent(value: f32, scale: f32, cellIndex: u32) -> f32 {
  if (!isFiniteValue(value) || !isFiniteValue(scale)) { return getQuietNaN(cellIndex); }
  return value * scale;
}`,M=`
let pair = loadPair(index);
let base = scaledComponentsOffset + index * 4u;
scaledComponents[base] = scaleComponent(pair.x, parameters[parametersOffset], index);
scaledComponents[base + 1u] = scaleComponent(pair.y, parameters[parametersOffset + 2u], index);
scaledComponents[base + 2u] = scaleComponent(pair.z, parameters[parametersOffset + 4u], index);
scaledComponents[base + 3u] = scaleComponent(pair.w, parameters[parametersOffset + 6u], index);
`;function N(e,t,n,r,i){return`
${y}
${b}
${_}
${r?v:``}
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const RADIUS: u32 = ${n}u;
const WINDOW_DIAMETER: u32 = ${2*n+1}u;
const MINIMUM_NORMAL: f32 = bitcast<f32>(0x00800000u);
${r?`const PI: f32 = 3.141592653589793;`:``}

${i?A:k}

fn isPairValid(pair: vec4f) -> bool {
  return isFiniteValue(pair.x) && isFiniteValue(pair.y) &&
    isFiniteValue(pair.z) && isFiniteValue(pair.w);
}

// Adjust exponents before taking products. Dividing by a power of two preserves normal
// significands, and no floating-point reciprocal of a very small or large value is formed.
fn normalizeComponent(value: f32, peakExponent: i32) -> f32 {
  if (value == 0.0) { return 0.0; }
  let parts = frexp(value);
  return ldexp(parts.fract, parts.exp - peakExponent);
}

fn normalizeComplex(value: vec2f, peakExponent: i32) -> vec2f {
  return vec2f(
    normalizeComponent(value.x, peakExponent), normalizeComponent(value.y, peakExponent)
  );
}

fn addCrossTerm(total: vec2f, term: f32) -> vec2f {
  let rounded = total.x + term;
  return vec2f(rounded, total.y + getAdditionRoundingError(total.x, term, rounded));
}
`}function P(e){return`
let column = index % WIDTH;
let row = index / WIDTH;
let left = min(column, RADIUS);
let above = min(row, RADIUS);
let firstColumn = column - left;
let firstRow = row - above;
let columnCount = left + min(WIDTH - 1u - column, RADIUS) + 1u;
let rowCount = above + min(HEIGHT - 1u - row, RADIUS) + 1u;

var pairCount = 0u;
var referencePeak = 0.0;
var secondaryPeak = 0.0;
for (var rowOffset = 0u; rowOffset < WINDOW_DIAMETER; rowOffset++) {
  if (rowOffset >= rowCount) { break; }
  let rowStart = (firstRow + rowOffset) * WIDTH + firstColumn;
  for (var columnOffset = 0u; columnOffset < WINDOW_DIAMETER; columnOffset++) {
    if (columnOffset >= columnCount) { break; }
    let pair = loadPair(rowStart + columnOffset);
    if (!isPairValid(pair)) { continue; }
    pairCount += 1u;
    referencePeak = max(referencePeak, max(abs(pair.x), abs(pair.y)));
    secondaryPeak = max(secondaryPeak, max(abs(pair.z), abs(pair.w)));
  }
}

// frexp is specified for normal values and zero. Count finite subnormal samples, but treat a
// window with only zero or subnormal components in either image as having unusable power.
let hasPower = referencePeak >= MINIMUM_NORMAL && secondaryPeak >= MINIMUM_NORMAL;
var coherenceMagnitude = getQuietNaN(index);
${e?`var coherencePhase = getQuietNaN(index);`:``}
if (hasPower) {
  let referenceExponent = frexp(referencePeak).exp;
  let secondaryExponent = frexp(secondaryPeak).exp;
  var referencePower = 0.0;
  var secondaryPower = 0.0;
  var crossReal = vec2f(0.0);
  var crossImaginary = vec2f(0.0);
  for (var rowOffset = 0u; rowOffset < WINDOW_DIAMETER; rowOffset++) {
    if (rowOffset >= rowCount) { break; }
    let rowStart = (firstRow + rowOffset) * WIDTH + firstColumn;
    for (var columnOffset = 0u; columnOffset < WINDOW_DIAMETER; columnOffset++) {
      if (columnOffset >= columnCount) { break; }
      let pair = loadPair(rowStart + columnOffset);
      if (!isPairValid(pair)) { continue; }
      let referenceValue = normalizeComplex(pair.xy, referenceExponent);
      let secondaryValue = normalizeComplex(pair.zw, secondaryExponent);
      referencePower += dot(referenceValue, referenceValue);
      secondaryPower += dot(secondaryValue, secondaryValue);
      crossReal = addCrossTerm(crossReal, referenceValue.x * secondaryValue.x);
      crossReal = addCrossTerm(crossReal, referenceValue.y * secondaryValue.y);
      crossImaginary = addCrossTerm(crossImaginary, referenceValue.y * secondaryValue.x);
      crossImaginary = addCrossTerm(crossImaginary, -(referenceValue.x * secondaryValue.y));
    }
  }
  coherenceMagnitude = 0.0;
  let crossSum = vec2f(crossReal.x + crossReal.y, crossImaginary.x + crossImaginary.y);
  let crossPeak = max(abs(crossSum.x), abs(crossSum.y));
  if (crossPeak > 0.0) {
    // Compute the complex norm at its own exponent so a small cross sum need not be squared.
    let crossExponent = frexp(crossPeak).exp;
    let normalizedCross = normalizeComplex(crossSum, crossExponent);
    let crossNorm = length(normalizedCross);
    let ratio = crossNorm / sqrt(referencePower * secondaryPower);
    let ratioParts = frexp(ratio);
    coherenceMagnitude = min(ldexp(ratioParts.fract, ratioParts.exp + crossExponent), 1.0);
    ${e?`if (normalizedCross.y == 0.0) {
      coherencePhase = select(0.0, PI, normalizedCross.x < 0.0);
    } else {
      coherencePhase = clamp(guardedAtan2(normalizedCross.y, normalizedCross.x), -PI, PI);
    }`:``}
  }
}

magnitude[magnitudeOffset + index] = coherenceMagnitude;
validCount[validCountOffset + index] = pairCount;
validity[validityOffset + index] = select(0u, 1u, hasPower);
${e?`phase[phaseOffset + index] = coherencePhase;`:``}
`}var F=[`referenceReal`,`referenceImaginary`,`secondaryReal`,`secondaryImaginary`],I=F.length,L=Math.floor(4294967295/I),R=I*2;function z(e={}){let t=`raster-interferometric-coherence`,n=new Float32Array(R);for(let[r,i]of F.entries()){let a=e[i],o=a?.scale??1,c=a?.offset??0;s(t,`${i}.scale`,o),s(t,`${i}.offset`,c),n[r*2]=o,n[r*2+1]=c}return n}var B=class{id;props;requiredHalo;estimatedCommandNodeCount;cellCount;transientBuffersByGraph=new WeakMap;constructor(e){let s=d(e,[`id`,`grid`,`reference`,`secondary`,`radius`,`parameters`,`output`]),l=s.id??`raster-interferometric-coherence`;this.id=l;let p=s.grid&&d(s.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);c(l,Array.isArray(p?.affine),`grid.affine must contain six finite values`);let m=p.levelZeroOrigin;c(l,m===void 0||Array.isArray(m)&&m.length===2&&Number.isFinite(m[0])&&Number.isFinite(m[1]),`grid.levelZeroOrigin must contain two finite coordinates`);let h=S(p);this.cellCount=x(l,h),i(l,`radius`,s.radius,0,8),this.requiredHalo=s.radius;let g=V(l,`reference`,s.reference,this.cellCount),_=V(l,`secondary`,s.secondary,this.cellCount);new u({id:`${l} grid`,metadata:h,bands:[g.real]}),c(l,!!s.output,`output must provide magnitude, validCount and validity views`);let v=d(s.output,[`magnitude`,`validCount`,`validity`,`phase`]),y={"output.magnitude":v.magnitude,"output.validCount":v.validCount,"output.validity":v.validity,"output.phase":v.phase},b={id:l,contributor:`GPURasterInterferometricCoherence`},C=[g.real,g.imaginary,_.real,_.imaginary],w=s.parameters;w!==void 0&&(a(w,[`float32`],b,`parameters`),t(l,`parameters`,w,R),c(l,C.every(e=>e.scale===void 0&&e.offset===void 0),`parameters require all component bands to omit scale and offset`),n(l,`grid cell count with parameters`,this.cellCount,L));for(let[e,t]of Object.entries(y)){if(e===`output.phase`&&t===void 0)continue;let n=e===`output.magnitude`||e===`output.phase`?`float32`:`uint32`;c(l,t!==void 0,`${e} must be one packed view`),a(t,[n],b,e),c(l,t.length>=this.cellCount,`${e} must hold at least ${this.cellCount} rows`)}let T={"reference.real.storage.values":g.real.storage.values,"reference.real.validity":g.real.validity,"reference.imaginary.storage.values":g.imaginary.storage.values,"reference.imaginary.validity":g.imaginary.validity,"secondary.real.storage.values":_.real.storage.values,"secondary.real.validity":_.real.validity,"secondary.imaginary.storage.values":_.imaginary.storage.values,"secondary.imaginary.validity":_.imaginary.validity,parameters:w};r(b,y,T),f(l,y,{strictAlignedBindings:!0}),this.estimatedCommandNodeCount=1+C.filter(U).length+Number(w!==void 0),o(l,this.estimatedCommandNodeCount),this.props=Object.freeze({...s,grid:h,reference:g,secondary:_,output:v})}getCommandNodes(t){let{id:r,cellCount:i,props:a}=this,{grid:o,radius:s,reference:c,secondary:u,parameters:d,output:f}=a,_={referenceReal:c.real,referenceImaginary:c.imaginary,secondaryReal:u.real,secondaryImaginary:u.imaginary},v=[...Object.values(_).flatMap(e=>[e.storage.values,e.validity]),d,...Object.values(f)].filter(e=>e!==void 0);e(r,t,v);let y=Object.values(_).some(U),b=i*I;g(t,r,v,{...y?{"canonical band plane":i*Float32Array.BYTES_PER_ELEMENT}:{},...d?{"scaled components":b*Float32Array.BYTES_PER_ELEMENT}:{}});let{limits:x}=t.device;n(r,`storage bindings per coherence kernel`,d?6:f.phase?8:7,x.maxStorageBuffersPerShaderStage),y&&(n(r,`grid.width canonicalization workgroups`,Math.ceil(o.width/8),x.maxComputeWorkgroupsPerDimension),n(r,`grid.height canonicalization workgroups`,Math.ceil(o.height/8),x.maxComputeWorkgroupsPerDimension),n(r,`canonicalization workgroup side`,8,Math.min(x.maxComputeWorkgroupSizeX,x.maxComputeWorkgroupSizeY)),n(r,`canonicalization workgroup invocations`,64,x.maxComputeInvocationsPerWorkgroup),n(r,`canonicalization workgroup bytes`,128*Float32Array.BYTES_PER_ELEMENT,x.maxComputeWorkgroupStorageSize));let S=[],C=this.transientBuffersByGraph.get(t);C||(C=new Map,this.transientBuffersByGraph.set(t,C));let w=Object.entries(_).map(([e,n])=>{let i=U(n)?h(t,`${r}-internal-${e}`,n,o,!0,C):{band:n,nodes:[]};return S.push(...i.nodes),p(e,i.band.storage.values)}),T=w;if(d){let e=`${r}-internal-scaled-components`,n=C.get(e);n||(n=t.createTransientBuffer({id:e,byteLength:b*Float32Array.BYTES_PER_ELEMENT,usage:l.STORAGE}),C.set(e,n));let a=t.createDataView(n,{format:`float32`,length:b}),o=p(`parameters`,d);S.push(m(t,{id:`${r}-scale-components`,operation:`GPURasterInterferometricCoherence`,invocationCount:i,bindings:[...w,o,p(`scaledComponents`,a,`read_write`)],declarations:j,body:M})),T=[p(`scaledComponents`,a),o]}T.push(p(`magnitude`,f.magnitude,`read_write`),p(`validCount`,f.validCount,`read_write`),p(`validity`,f.validity,`read_write`)),f.phase&&T.push(p(`phase`,f.phase,`read_write`));let E=f.phase!==void 0;return S.push(m(t,{id:`${r}-coherence`,operation:`GPURasterInterferometricCoherence`,invocationCount:i,bindings:T,declarations:N(o.width,o.height,s,E,d!==void 0),body:P(E)})),S}};function V(e,t,n,r){c(e,!!n,`${t} must provide real and imaginary bands`);let i=d(n,[`real`,`imaginary`]);return Object.freeze({real:H(e,`${t}.real`,i.real,r),imaginary:H(e,`${t}.imaginary`,i.imaginary,r)})}function H(e,n,r,i){c(e,!!r,`${n} must be a buffer-backed float32 raster band`);let o=d(r,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);c(e,typeof o.id==`string`&&o.id.length>0,`${n}.id must be nonempty`),c(e,o.format===`float32`,`${n}.format must be float32`);let s=o.storage&&d(o.storage,[`kind`,`values`]);c(e,s?.kind===`buffer`,`${n}.storage.kind must be buffer`);let l={id:e,contributor:`GPURasterInterferometricCoherence`};a(s.values,[`float32`],l,`${n}.storage.values`),t(e,`${n}.storage.values`,s.values,i),o.validity!==void 0&&(a(o.validity,[`uint32`],l,`${n}.validity`),t(e,`${n}.validity`,o.validity,i),c(e,o.validity.buffer.graph===s.values.buffer.graph,`${n}.validity must belong to the same graph as ${n}.storage.values`));for(let t of[`scale`,`offset`,`noDataValue`]){let r=o[t];r!==void 0&&c(e,typeof r==`number`&&(Number.isFinite(Math.fround(r))||t===`noDataValue`&&Number.isNaN(r)),`${n}.${t} must be ${t===`noDataValue`?`NaN or `:``}a finite float32 value`)}return Object.freeze({...o,storage:s})}function U(e){return e.validity!==void 0||e.noDataValue!==void 0||e.scale!==void 0||e.offset!==void 0}var W=w({parameters:T,rebuildOn:[`radius`],caption:`Synthetic complex pair with fixed phase rotations, a variable-phase patch and a mask.`,createInputs({world:e}){let t=E(e,48),n=new Float32Array(t.cellCount),r=new Float32Array(t.cellCount),i=new Float32Array(t.cellCount),a=new Float32Array(t.cellCount),o=new Uint32Array(t.cellCount);for(let e=0;e<t.cellCount;e++){let s=e%t.columns,c=Math.floor(e/t.columns),l=(s+.5)/t.columns,u=(c+.5)/t.rows,d=.6*s+.4*c,f=.85+.15*Math.cos(2*Math.PI*(l+u)),p=((l-.68)/.22)**2+((u-.51)/.35)**2<1?(s+2*c)%4*(Math.PI/2):l<.34+.08*Math.sin(2*Math.PI*u)?-.9:1.4;n[e]=f*Math.cos(d),r[e]=f*Math.sin(d),i[e]=f*Math.cos(d+p),a[e]=f*Math.sin(d+p),o[e]=((l-.22)/.12)**2+((u-.72)/.15)**2<1?0:1}return{...t,referenceReal:n,referenceImaginary:r,secondaryReal:i,secondaryImaginary:a,secondaryMask:o}},build(e,t,n){let{grid:r,cellCount:i}=t,a=e.upload(`reference-real`,`float32`,t.referenceReal),o=e.upload(`reference-imaginary`,`float32`,t.referenceImaginary),s=e.upload(`secondary-real`,`float32`,t.secondaryReal),c=e.upload(`secondary-imaginary`,`float32`,t.secondaryImaginary),l=e.upload(`secondary-mask`,`uint32`,t.secondaryMask),u=e.allocate(`calibration`,`float32`,R),d=e.allocate(`magnitude`,`float32`,i),f=e.allocate(`valid-count`,`uint32`,i),p=e.allocate(`validity`,`uint32`,i),m=e.allocate(`phase`,`float32`,i);return e.graph.add(new B({grid:r,radius:n.radius,reference:{real:C(a.view,r,{id:`reference-real`}),imaginary:C(o.view,r,{id:`reference-imaginary`})},secondary:{real:C(s.view,r,{id:`secondary-real`}),imaginary:C(c.view,r,{id:`secondary-imaginary`,validity:l.view})},parameters:u.view,output:{magnitude:d.view,validCount:f.view,validity:p.view,phase:m.view}})),{outputs:{referenceReal:a,magnitude:d,validCount:f,phase:m},update:e=>u.write(z({secondaryImaginary:{offset:e[`secondaryImaginary.offset`]}}))}},interaction:{kind:`window`,hint:`probe a window`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:{radius:r},world:i,peek:a}){let{column:o,row:s,index:c}=O(t,i,e),[l,u]=t.cellSize,d=a(n.magnitude)?.[c],f=a(n.validCount)?.[c],p=a(n.phase)?.[c],m=d!==void 0&&Number.isFinite(d)?d.toFixed(2):`—`,h=p!==void 0&&Number.isFinite(p)?`${p.toFixed(2)} rad`:`—`;return{glyphs:[{shape:`box`,minimum:[Math.max(0,o-r)*l,i.height-Math.min(t.rows,s+r+1)*u],maximum:[Math.min(t.columns,o+r+1)*l,i.height-Math.max(0,s-r)*u]}],readout:`γ ${m} · ${f??`—`} pairs · φ ${h}`}}},draw:({inputs:e,outputs:t})=>[D(e,t.referenceReal,{context:!0,ramp:`diverging`,range:[-1,1]}),D(e,t.magnitude,{range:[0,1]})]});export{W as default};