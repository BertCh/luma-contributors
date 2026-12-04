import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./wkt-crs-BF9NujhX.js";import{t as n}from"./representation-crs-CinAFPGQ.js";import{N as r,O as i,_ as a,j as o,n as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,n as u}from"./raster-grid-metadata-DO6MhI3g.js";import{d,f,t as p,u as m}from"./rpc-model-parameters-BtQ0DuJR.js";import{t as h}from"./gpu-raster-DyQ7IG51.js";import{b as g,f as _,i as v,r as y}from"./spatial-context-DmS4L1rK.js";import{t as b}from"./vertical-datum-CNu7jLiK.js";import{n as x}from"./construction-snapshot-DoJVhTks.js";import{C as S,b as C,s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as T,i as ee,r as E,t as te}from"./gpu-datum-grid-transform-BjuA7pw1.js";import{b as ne,c as D,d as O,f as re,i as k,r as A,u as j}from"./raster-band-utils-CSuUYOxG.js";import{i as ie}from"./raster-expansion-utils-Cvwnu3CN.js";import{n as M,r as N}from"./raster-storage-preflight-7PdhsIKy.js";import{n as ae,r as P,t as F}from"./raster-reprojection-filters-CkrL1ytA.js";import{p as I,r as oe}from"./wgsl-common-BKrfDSni.js";import{t as se}from"./rpc-model-kernels-B81VxyXQ.js";import{t as L}from"./raster-band-CkYV6eRc.js";import{n as R}from"./define-run-CmSjKmXo.js";import{B as z,V as B}from"./pointer-overlay-BrluZLp7.js";import{Yc as V}from"./entry-preview-BpX85BBF.js";var ce=`raster-orthorectification`,H={elevationColumn:p,elevationRow:p+3,longitudeDelta:p+6,latitudeNormalized:p+9,inverseLongitudeScale:p+12,inverseHeightScale:p+13,heightOffset:p+14,heightOffsetLow:p+15,groundOrigin:p+16,groundOriginLow:p+18,groundColumnStep:p+20,groundRowStep:p+22,groundColumnStepLow:p+24,groundRowStepLow:p+26},le=p+28;function U(e){let t=Math.PI/180;return typeof e==`number`&&Math.abs(e-t)<=1e-12*t}function ue(r,i,a){if(a===void 0)return;let{authority:o}=n(r,{id:i,axes:[`longitude`,`latitude`],units:[`degrees`,`degrees`],coordinateReferenceSystem:a},i);e(r,o===`EPSG:4326`||o===`OGC:CRS84`,`${i}.coordinateReferenceSystem must identify WGS84 geographic degrees (EPSG:4326 or OGC:CRS84)`);let{wellKnownText:s,projectionJson:c}=a;if(s!==void 0){let n=t(s).root,a=n.values.filter(e=>e.type===`node`),o=a.find(e=>e.keyword===`CS`),[c,l]=o?.values??[],u=c?.type===`enumeration`&&c.value.toLowerCase()===`ellipsoidal`&&l?.type===`number`&&l.value===2,d=[`GEOGCS`,`GEOGCRS`,`GEOGRAPHICCRS`].includes(n.keyword),f=[`GEODCRS`,`GEODETICCRS`].includes(n.keyword);e(r,d&&!o||(d||f)&&u,`${i}.coordinateReferenceSystem.wellKnownText must describe a geographic CRS with two ellipsoidal axes`);let p=a.flatMap(e=>e.keyword===`AXIS`?e.values.filter(e=>e.type===`node`):[e]);for(let t of p){if(t.keyword!==`UNIT`&&t.keyword!==`ANGLEUNIT`)continue;let n=t.values[1];e(r,n?.type===`number`&&U(n.value),`${i}.coordinateReferenceSystem.wellKnownText must use degrees`)}}e(r,c===void 0||c.type===`GeographicCRS`,`${i}.coordinateReferenceSystem.projectionJson must describe a geographic CRS`);let l=c?.coordinate_system;if(l!==void 0){e(r,typeof l==`object`&&!!l&&`subtype`in l&&l.subtype===`ellipsoidal`&&`axis`in l&&Array.isArray(l.axis)&&l.axis.length===2,`${i}.coordinateReferenceSystem.projectionJson must describe two ellipsoidal axes`);for(let t of l.axis){let n=typeof t==`object`&&t&&`unit`in t?t.unit:void 0;e(r,n===`degree`||typeof n==`object`&&!!n&&`type`in n&&n.type===`AngularUnit`&&`conversion_factor`in n&&U(n.conversion_factor),`${i}.coordinateReferenceSystem.projectionJson must use degrees`)}}return`WGS84`}function de(t,n,r){let i=ue(t,`elevationGrid`,n.coordinateReferenceSystem),a=ue(t,`destinationGrid`,r.coordinateReferenceSystem);e(t,i===a,`elevationGrid and destinationGrid must share a coordinate reference system (both declare WGS84 geographic degrees or both omit the declaration)`)}function W(t,n){let r=l(t,n);e(t,n.pixelInterpretation===`area`||n.pixelInterpretation===`point`,`pixelInterpretation must be area or point`);let[i,a,,o,s]=n.affine,c=i*s-a*o;return e(t,Number.isFinite(c)&&c!==0,`affine determinant must be finite and nonzero`),r}function fe(t){let{model:n,elevationGrid:r,destinationGrid:i,imageOrigin:a,denominatorTolerance:o,pixelInterpretation:s}=t,l=ce;W(`${l} elevationGrid`,r),W(`${l} destinationGrid`,i),de(l,r,i);let[u,p,h,g,_,v]=i.affine,[y,b,x,S,C,w]=r.affine,T=i.pixelInterpretation===`area`?.5:0,ee=r.pixelInterpretation===`area`?.5:0,E=y*C-b*S,te=T*(u+p),ne=T*(g+_),D=h+te,O=v+ne,re=h-x,k=v-w,A=new Float32Array(le),j;try{j=d(n);let e=f({imageOrigin:a,denominatorTolerance:o,pixelInterpretation:s});A.set(m(j,e,e.pixelShift))}catch(e){let t=e instanceof Error?e.message.replace(/^rpc00b-forward /,``):String(e);throw Error(`${l} ${t}`,{cause:e})}let[ie,M,N]=j.groundOffset,[ae,P,F]=j.groundScale,I=Math.fround(N),oe=(e,t)=>(C*e-b*t)/E,se=(e,t)=>(y*t-S*e)/E,L=h-ie+te,R=e=>e<-270?360:e>270?-360:0,z=R(L);for(let t of[0,i.width-1])for(let n of[0,i.height-1]){let r=O+g*t+_*n;e(l,r>=-90&&r<=90,`destinationGrid cell center latitudes must lie in [-90, 90] degrees`);let i=L+u*t+p*n;e(l,Number.isFinite(i)&&R(i)===z,`destinationGrid cell center longitudes must be finite and stay on one RPC longitude branch`)}let B=e=>{let t=e(u,g),n=e(p,_),r=T*(t+n)-ee;return[t,n,e(re,k)+r]},V=e=>e-Math.fround(e),U={elevationColumn:B(oe),elevationRow:B(se),longitudeDelta:[u,p,L+z],latitudeNormalized:[g/P,_/P,(v-M+ne)/P],inverseLongitudeScale:[1/ae],inverseHeightScale:[1/F],heightOffset:[I],heightOffsetLow:[N-I],groundOrigin:[Math.fround(D),Math.fround(O)],groundOriginLow:[V(D),V(O)],groundColumnStep:[u,g],groundRowStep:[p,_],groundColumnStepLow:[V(u),V(g)],groundRowStepLow:[V(p),V(_)]};for(let e of Object.keys(U))U[e].forEach((t,n)=>{c(l,`parameters.${e}[${n}]`,t)}),A.set(U[e],H[e]);for(let t of[`inverseLongitudeScale`,`inverseHeightScale`])e(l,A[H[t]]>0,`parameters.${t} must be positive in float32`);return A}var pe=2**122,me=`
fn readParameter(word: u32) -> f32 {
  return parameters[parametersOffset + word];
}
fn mapCell(word: u32, cell: vec2f) -> f32 {
  return fma(readParameter(word + 1u), cell.y,
    fma(readParameter(word), cell.x, readParameter(word + 2u)));
}
`;function he(e){return{modules:[S],declarations:`${me}
fn mapGeoidAxis(axis: u32, column: vec2f, row: vec2f) -> vec2f {
  let origin = vec2f(readParameter(${H.groundOrigin}u + axis),
    readParameter(${H.groundOriginLow}u + axis));
  let columnStep = vec2f(readParameter(${H.groundColumnStep}u + axis),
    readParameter(${H.groundColumnStepLow}u + axis));
  let rowStep = vec2f(readParameter(${H.groundRowStep}u + axis),
    readParameter(${H.groundRowStepLow}u + axis));
  let delta = sum_fp64(mul_fp64(column, columnStep), mul_fp64(row, rowStep));
  return sum_fp64(origin, delta);
}`,body:`
let column = vec2f(f32(index % ${e}u), 0.0);
let row = vec2f(f32(index / ${e}u), 0.0);
let longitude = mapGeoidAxis(0u, column, row);
let latitude = mapGeoidAxis(1u, column, row);
let groundStart = groundHighOffset + 3u * index;
let lowStart = groundLowOffset + 3u * index;
groundHigh[groundStart] = longitude.x;
groundHigh[groundStart + 1u] = latitude.x;
groundHigh[groundStart + 2u] = 0.0;
groundLow[lowStart] = longitude.y;
groundLow[lowStart + 1u] = latitude.y;
groundLow[lowStart + 2u] = 0.0;`}}function G(e,t,n,r){return`${n} < 0 || ${r} < 0 || ${n} >= ${e} || ${r} >= ${t}`}function ge(e,t,n,r){return`
fn ${e}(position: vec2f) -> f32 {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y) ||
      any(position < vec2f(0.0)) || any(position > vec2f(${n-1}.0, ${r-1}.0))) {
    return getNaN();
  }
  let base = floor(position);
  let phase = position - base;
  var total = 0.0;
  var weightSum = 0.0;
  for (var rowOffset = 0; rowOffset < 2; rowOffset++) {
    let rowWeight = select(1.0 - phase.y, phase.y, rowOffset == 1);
    for (var columnOffset = 0; columnOffset < 2; columnOffset++) {
      let weight = rowWeight * select(1.0 - phase.x, phase.x, columnOffset == 1);
      if (weight == 0.0) { continue; }
      let sampleColumn = i32(base.x) + columnOffset;
      let sampleRow = i32(base.y) + rowOffset;
      if (${G(n,r,`sampleColumn`,`sampleRow`)}) {
        return getNaN();
      }
      let sampleIndex = u32(sampleRow) * ${n}u + u32(sampleColumn);
      if (${t}Validity[${t}ValidityOffset + sampleIndex] == 0u) { return getNaN(); }
      let sampleValue = ${t}[${t}Offset + sampleIndex];
      if (!isFiniteValue(sampleValue)) { return getNaN(); }
      total += weight * sampleValue;
      weightSum += weight;
    }
  }
  return total / weightSum;
}`}function _e(e,t,n){if(e===`bilinear`)return ge(`sampleImage`,`source`,t,n);let r=`
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y) ||
      any(abs(position) > vec2f(${ae}.0))) { return getNaN(); }
  let base = floor(position);`;if(e===`nearest`)return`
fn sampleImage(position: vec2f) -> f32 {
  ${r}
  let fraction = position - base;
  let nearestStep = vec2i(select(0i, 1i, fraction.x >= 0.5), select(0i, 1i, fraction.y >= 0.5));
  let sampleCell = vec2i(base) + nearestStep;
  if (${G(t,n,`sampleCell.x`,`sampleCell.y`)}) {
    return getNaN();
  }
  let sampleIndex = u32(sampleCell.y) * ${t}u + u32(sampleCell.x);
  if (sourceValidity[sourceValidityOffset + sampleIndex] == 0u) { return getNaN(); }
  return source[sourceOffset + sampleIndex];
}`;let i=P(`cubic`);return`
${i.source}
fn sampleImage(position: vec2f) -> f32 {
  ${r}
  let fraction = position - base;
  let toCeiling = ceil(position) - position;
  let complement = vec2f(select(toCeiling.x, 1.0, fraction.x == 0.0),
    select(toCeiling.y, 1.0, fraction.y == 0.0));
  var total = 0.0;
  var weightSum = 0.0;
  var absoluteWeightSum = 0.0;
  for (var rowOffset = ${i.firstOffset}; rowOffset <= ${i.lastOffset}; rowOffset++) {
    let rowWeight = reprojectionWeight(rowOffset, fraction.y, complement.y);
    for (var columnOffset = ${i.firstOffset}; columnOffset <= ${i.lastOffset}; columnOffset++) {
      let weight = rowWeight * reprojectionWeight(columnOffset, fraction.x, complement.x);
      if (weight == 0.0) { continue; }
      let sampleColumn = i32(base.x) + columnOffset;
      let sampleRow = i32(base.y) + rowOffset;
      if (${G(t,n,`sampleColumn`,`sampleRow`)}) {
        return getNaN();
      }
      let sampleIndex = u32(sampleRow) * ${t}u + u32(sampleColumn);
      if (sourceValidity[sourceValidityOffset + sampleIndex] == 0u) { return getNaN(); }
      let sampleValue = source[sourceOffset + sampleIndex];
      if (!isFiniteValue(sampleValue)) { return getNaN(); }
      if (abs(sampleValue) > ${pe}) { return getNaN(); }
      total += weight * sampleValue;
      weightSum += weight;
      absoluteWeightSum += abs(weight);
    }
  }
  if (absoluteWeightSum == 0.0 || abs(weightSum) <= 1e-6 * absoluteWeightSum) { return getNaN(); }
  return total / weightSum;
}`}function ve(e,t,n,r,i,a,o){return{declarations:`
${oe}
${I}
${me}
fn readRPC00BParameter(word: u32) -> f32 {
  return readParameter(word);
}
${se}
${ge(`sampleElevation`,`elevation`,t,n)}
${_e(a,r,i)}

fn orthorectify(cell: vec2f, undulation: f32) -> f32 {
  let longitudeDelta = mapCell(${H.longitudeDelta}u, cell);
  let latitude = mapCell(${H.latitudeNormalized}u, cell);
  let elevationPosition = vec2f(mapCell(${H.elevationColumn}u, cell), mapCell(${H.elevationRow}u, cell));
  let height = sampleElevation(elevationPosition);
  if (!isFiniteValue(height) || !isFiniteValue(undulation)) { return getNaN(); }
  // Subtract the RPC height offset before applying the vertical shift to retain local precision.
  let heightDelta = (height - readParameter(${H.heightOffset}u))
    + (undulation - readParameter(${H.heightOffsetLow}u));
  let ground = vec3f(longitudeDelta * readParameter(${H.inverseLongitudeScale}u),
    latitude, heightDelta * readParameter(${H.inverseHeightScale}u));
  let imagePoint = evaluateRPC00BLocal(ground);
  if (imagePoint.validity == 0u) { return getNaN(); }
  return sampleImage(imagePoint.lineSample.yx);
}`,body:`
let cell = vec2f(f32(index % ${e}u), f32(index / ${e}u));
let undulation = ${o?`geoidLow[geoidLowOffset + 3u * index + 2u]`:`0.0`};
let value = orthorectify(cell, undulation);
let valid = isFiniteValue(value);
valuesOut[valuesOutOffset + index] = select(getNaN(), value, valid);
validityOut[validityOutOffset + index] = u32(valid);`}}var K=`GPURasterOrthorectification`,ye=Math.floor((s-256)/12),be=Math.floor((s-256)/4);function xe(t,n,s){let{sourceVerticalDatum:c,grid:l,samples:u,validity:d}=x(n,[`sourceVerticalDatum`,`grid`,`samples`,`validity`]);e(t,typeof c==`string`&&c.trim().toUpperCase()===s,`geoid.sourceVerticalDatum must match elevationVerticalDatum`),e(t,l!=null,`geoid.grid must be a geoid lattice`);let{width:f,height:p,origin:m,spacing:h}=x(l,[`width`,`height`,`origin`,`spacing`]);a(t,`geoid.grid.width`,f,2,F),a(t,`geoid.grid.height`,p,2,F);let g=f*p;i(t,`geoid.grid cell count`,g,ye);let _={width:f,height:p,origin:E(t,`geoid.grid.origin`,m),spacing:E(t,`geoid.grid.spacing`,h),sampleOffset:0,resident:!0};return ee(t,`geoid.grid`,_),T(t,`geoid.grid`,_),o(u,[`float32x3`],{id:t,contributor:K},`geoid.samples`),o(d,[`uint32`],{id:t,contributor:K},`geoid.validity`),r(t,`geoid.samples`,u,g),r(t,`geoid.validity`,d,g),{sourceVerticalDatum:c,grid:_,samples:u,validity:d}}function Se(e,t,n,i){j(n,i,`${e} ${t}`),ie(e,t,n);let a=i.width*i.height;n.validity&&r(e,`${t}.validity`,n.validity,a),n.scale!==void 0&&c(e,`${t}.scale`,n.scale),n.offset!==void 0&&c(e,`${t}.offset`,n.offset),n.storage.kind===`buffer`?(r(e,`${t}.storage.values`,n.storage.values,a),new h({id:`${e} ${t}`,metadata:i,bands:[n]})):ne(`${e} ${t}`,n,i)}function Ce(e){return e.storage.kind!==`buffer`||e.format!==`float32`||!e.validity||e.scale!==void 0||e.offset!==void 0||e.noDataValue!==void 0}function we(e){let t=x(e,[`id`,`input`,`imageWidth`,`imageHeight`,`elevation`,`elevationGrid`,`elevationVerticalDatum`,`geoid`,`destinationGrid`,`spatialContext`,`method`,`parameters`,`output`]);return{...t,input:D(t.input),elevation:D(t.elevation),elevationGrid:u(t.elevationGrid),destinationGrid:u(t.destinationGrid),output:{values:t.output?.values,validity:t.output?.validity}}}var Te=class{id;spatialContext;props;geoid;imageGrid;cellCount;method;constructor(t){let n=we(t),s=n.id??`raster-orthorectification`;this.id=s;let c={id:s,contributor:K},l=n.method??`bilinear`;e(s,l===`nearest`||l===`bilinear`||l===`cubic`,`method must be nearest, bilinear or cubic`),this.method=l,this.spatialContext=g(`${s} spatialContext`,n.spatialContext??y,v),e(s,this.spatialContext.datum===void 0||_(this.spatialContext.datum)===`EPSG:4326`,`spatialContext.datum must be WGS84 when supplied`),a(s,`imageWidth`,n.imageWidth,1,F),a(s,`imageHeight`,n.imageHeight,1,F),i(s,`imageWidth * imageHeight`,n.imageWidth*n.imageHeight,be),this.imageGrid={width:n.imageWidth,height:n.imageHeight,affine:[1,0,0,0,1,0],pixelInterpretation:`point`};let u=W(`${s} elevationGrid`,n.elevationGrid);this.cellCount=W(`${s} destinationGrid`,n.destinationGrid),i(s,`elevationGrid.width`,n.elevationGrid.width,F),i(s,`elevationGrid.height`,n.elevationGrid.height,F),i(s,`elevationGrid cell count`,u,be),i(s,`destinationGrid cell count`,this.cellCount,ye),de(s,n.elevationGrid,n.destinationGrid),Se(s,`input`,n.input,this.imageGrid),Se(s,`elevation`,n.elevation,n.elevationGrid),e(s,typeof n.elevationVerticalDatum==`string`&&n.elevationVerticalDatum.trim().length>0,`elevationVerticalDatum must be ellipsoidal or a named orthometric datum`);let d=n.elevationVerticalDatum.trim().toUpperCase(),f=n.elevation.verticalDatum;e(s,f===void 0||typeof f==`string`&&f.trim().toUpperCase()===d,`elevation.verticalDatum must match elevationVerticalDatum when given`);let p=d===b.toUpperCase();e(s,p?n.geoid===void 0:!!n.geoid,`geoid must be supplied for an orthometric elevationVerticalDatum and omitted for ellipsoidal`),this.geoid=n.geoid?xe(s,n.geoid,d):void 0,o(n.parameters,[`float32`],c,`parameters`),r(s,`parameters`,n.parameters,le),o(n.output.values,[`float32`],c,`output.values`),o(n.output.validity,[`uint32`],c,`output.validity`),r(s,`output.values`,n.output.values,this.cellCount),r(s,`output.validity`,n.output.validity,this.cellCount),re(s,Object.values(n.output),this.getInputViews(n)),this.props=n}getCommandNodes(e){let{id:t,props:n,imageGrid:r,cellCount:a,geoid:o}=this,{limits:s}=e.device,c=Ce(n.input),l=Ce(n.elevation);i(t,`sample storage binding count`,o?8:7,s.maxStorageBuffersPerShaderStage),c&&M(t,`input`,s,n.input,r),l&&M(t,`elevation`,s,n.elevation,n.elevationGrid),N(e,t,[...this.getInputViews(n),n.output.values,n.output.validity],{image:r.width*r.height*4,elevation:n.elevationGrid.width*n.elevationGrid.height*4,"datum positions":o?12*a:0}),O(t,e,n.input,[]),O(t,e,n.elevation,[]);let u=k(e,`${t}-internal-image`,n.input,r,c),d=k(e,`${t}-internal-dem`,n.elevation,n.elevationGrid,l),f=[...u.nodes,...d.nodes],p={name:`parameters`,view:n.parameters,type:`f32`,access:`read`},m;if(o){let r=n=>{let r=C(e,`${t}-internal-${n}`,`float32`,3*a);return e.createDataView(r.buffer,{format:`float32x3`,length:a})},i=r(`ground-high`),s=r(`ground-low`),c=r(`shifted-high`);m=r(`shifted-low`);let l=C(e,`${t}-internal-datum-status`,`uint32`,a);f.push(w(e,{id:`${t}-ground`,operation:K,invocationCount:a,bindings:[p,{name:`groundHigh`,view:i,type:`f32`,access:`read_write`},{name:`groundLow`,view:s,type:`f32`,access:`read_write`}],...he(n.destinationGrid.width)}));let u=new te({id:`${t}-internal-geoid`,positions:i,positionsLow:s,samples:o.samples,mask:o.validity,grids:[o.grid],operation:`vertical`,direction:`forward`,heightUnitMeters:1,sourceVerticalReference:o.sourceVerticalDatum,targetVerticalReference:b,output:{positions:c,positionsLow:m,status:l}});f.push(...u.getCommandNodes(e))}return f.push(w(e,{id:`${t}-sample`,operation:K,invocationCount:a,bindings:[p,{name:`source`,view:u.band.storage.values,type:`f32`,access:`read`},{name:`sourceValidity`,view:u.band.validity,type:`u32`,access:`read`},{name:`elevation`,view:d.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:d.band.validity,type:`u32`,access:`read`},...m?[{name:`geoidLow`,view:m,type:`f32`,access:`read`}]:[],{name:`valuesOut`,view:n.output.values,type:`f32`,access:`read_write`},{name:`validityOut`,view:n.output.validity,type:`u32`,access:`read_write`}],...ve(n.destinationGrid.width,n.elevationGrid.width,n.elevationGrid.height,r.width,r.height,this.method,!!m)})),f}getInputViews(e){return[...A(e.input),...A(e.elevation),e.parameters,this.geoid?.samples,this.geoid?.validity]}},q=2**-10,J=q/8,Ee=[4e4,41e3],Y={width:72,height:64,pixelInterpretation:`point`,affine:[1,0,0,0,1,0]},X={width:64,height:32,pixelInterpretation:`area`,affine:[J,0,-120-4*q,0,-J,40+2*q]},Z={...X,affine:[J,0,-120-3.5*q,0,-J,40+1.5*q]},De={width:2,height:2,origin:[-120-4*q,40-2*q],spacing:[8*q,4*q]},Oe=`EPSG:5773`,Q=12,ke=[`nearest`,`bilinear`,`cubic`],Ae=[0,.08,.48,.92],je=[.52,.08,1,.92];function $(...e){return[...e,...Array(20-e.length).fill(0)]}var Me={groundOffset:[-120,40,100],groundScale:[q,q,32],imageOffset:[Ee[0]+31.5,Ee[1]+35.5],imageScale:[8,8],lineNumerator:$(0,.2,-1.2,.35),sampleNumerator:$(0,2,.125,.4),lineDenominator:$(1,1/32,0,-1/16),sampleDenominator:$(1,1/32,0,-1/16)},Ne=R({parameters:V,rebuildOn:[`method`,`elevationVerticalDatum`],caption:`A synthetic sensor image at left, projected over a sloped DEM at right.`,createInputs(){return{image:Float32Array.from({length:Y.width*Y.height},(e,t)=>{let n=t%Y.width,r=Math.floor(t/Y.width);return n%9==0||r%8==0?.08:.57+.18*Math.sin(n/6)+.15*Math.cos(r/5)}),elevation:Float32Array.from({length:X.width*X.height},(e,t)=>{let n=t%X.width,r=Math.floor(t/X.width);return 100+8*((n+.5)/8-4)+4*(2-(r+.5)/8)})}},build(e,t,n){let r=e.upload(`sensor-image`,`float32`,t.image),i=e.upload(`sensor-validity`,`uint32`,new Uint32Array(t.image.length).fill(1)),a=e.upload(`elevation`,`float32`,t.elevation),o=e.upload(`elevation-validity`,`uint32`,new Uint32Array(t.elevation.length).fill(1)),s=fe({model:Me,elevationGrid:X,destinationGrid:Z,imageOrigin:Ee}),c=n.elevationVerticalDatum===1,l=c?{grid:De,sourceVerticalDatum:Oe,samples:e.upload(`geoid-undulation`,`float32x3`,new Float32Array([0,0,Q,0,0,Q,0,0,Q,0,0,Q])).view,validity:e.upload(`geoid-validity`,`uint32`,new Uint32Array(4).fill(1)).view}:void 0,u=Z.width*Z.height,d=e.allocate(`ortho-values`,`float32`,u),f=e.allocate(`ortho-validity`,`uint32`,u);return e.graph.add(new Te({input:L(r.view,Y,{id:`sensor`,validity:i.view}),imageWidth:Y.width,imageHeight:Y.height,elevation:L(a.view,X,{id:`dem`,validity:o.view}),elevationGrid:X,elevationVerticalDatum:c?Oe:`ellipsoidal`,geoid:l,destinationGrid:Z,method:ke[n.method],parameters:e.upload(`parameters`,`float32`,s).view,output:{values:d.view,validity:f.view}})),{outputs:{source:r,result:d,validity:f}}},interaction:{kind:`probe`,hint:`probe output cells`,rest:[.75,.5],resolve(e,{outputs:t,world:n,peek:r}){let{width:i,height:a}=Z,[o,s,c,l]=je,u=[o*n.width,s*n.height,c*n.width,l*n.height],{column:d,row:f,index:p}=z(i,a,u,e.x,e.y),m=r(t.validity)?.[p],h=r(t.result)?.[p],g=`Reading sample…`;return m!==void 0&&h!==void 0&&(g=m===1?`Intensity ${h.toFixed(2)}`:`Outside support or nodata`),{glyphs:[{shape:`crosshair`,at:B(i,a,u,d,f)}],readout:g}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.source,columns:Y.width,rows:Y.height,panel:Ae,range:[0,1]},{layer:`raster`,values:e.result,columns:Z.width,rows:Z.height,panel:je,range:[0,1]}]});export{Ne as default};