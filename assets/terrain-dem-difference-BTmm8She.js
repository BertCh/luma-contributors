import{t as e}from"./crs-identifier-Dtoa_xyB.js";import{r as t}from"./normalize-DwNgFnKZ.js";import{n,t as r}from"./projjson-CdhBA3jT.js";import"./earth-DODowzP2.js";import{s as i,u as a}from"./raster-grid-004g_EJ0.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{r as l}from"./analysis-validation-error-CvcPbFHS.js";import{a as u,n as d}from"./raster-grid-metadata-DO6MhI3g.js";import{t as f}from"./gpu-raster-DyQ7IG51.js";import{n as p}from"./vertical-datum-CNu7jLiK.js";import{C as m,I as h,N as g,O as _,j as v,v as y,x as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{b as S,c as C,d as w,i as T}from"./raster-band-utils-CSuUYOxG.js";import{n as E,r as ee}from"./raster-storage-preflight-7PdhsIKy.js";import{t as D}from"./gpu-reduction-3lRYdrui.js";import{c as te,i as ne,o as re,r as O,s as ie}from"./fixed-point-accumulator-UHrsJ1AF.js";import{p as ae,r as oe}from"./wgsl-common-BKrfDSni.js";import{d as k,s as A,t as j}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as se}from"./define-run-CmSjKmXo.js";import{M as ce,N as le,o as M}from"./pointer-overlay-BrluZLp7.js";import{n as ue,o as N}from"./text-fVlFSh6m.js";import{Pt as de}from"./entry-preview-BpX85BBF.js";var fe=8388608,P={cellArea:0,originY:1,rowStepY:2,levelOfDetection:3},F=2**-126;function pe(i){let a=typeof i==`string`?e(i):i;if(typeof a==`string`){if([`EPSG:3857`,`EPSG:3785`,`EPSG:900913`,`EPSG:102113`].includes(a))return`web-mercator`;if([`OGC:CRS84`,`OGC:CRS84H`,`OGC:CRS83`,`OGC:CRS27`,`EPSG:4258`].includes(a.toUpperCase()))return`geographic`}try{let e=t(a,{mode:`horizontal`,parsers:[n,r]});if(e.kind===`geographic`)return Math.abs(e.angularUnit-Math.PI/180)<1e-12?`geographic`:`non-degree-geographic`;if(e.kind===`geocentric`)return`geocentric`;if(e.kind===`projected`){let{parameters:t,ellipsoid:n}=e;return e.projection===`merc`&&e.toMeter===1&&n.semiMajorAxis===6378137&&n.eccentricitySquared===0&&e.primeMeridian===0&&[`lon_0`,`lat_0`,`lat_ts`,`x_0`,`y_0`].every(e=>Number(t[e]??0)===0)&&Number(t.k_0??t.k??1)===1?`web-mercator`:`uniform`}}catch{if(typeof a==`string`){if(/^\s*(GEOGCS|GEOGCRS|GEOGRAPHICCRS)\s*[[(]/i.test(a))return`geographic`;if(/^\s*(PROJCS|PROJCRS|PROJECTEDCRS)\s*[[(]/i.test(a))return`projected`;if(/^\s*GEOCCS\s*[[(]/i.test(a))return`geocentric`}else{if(a.type===`GeographicCRS`||a.type===`DerivedGeographicCRS`)return`geographic`;if(a.type===`ProjectedCRS`)return`projected`}}}function me(e,t,n){if(!t)return;let r=t.projectionJson,i=r?.id,a=typeof i==`object`&&i&&`authority`in i&&typeof i.authority==`string`&&`code`in i&&(typeof i.code==`number`||typeof i.code==`string`)?`${i.authority}:${i.code}`:void 0,o=[t.authority,t.wellKnownText,r,a];for(let t of o){if(t===void 0)continue;let r=pe(t);l(e,r===void 0||r===n||r===`projected`&&n!==`geographic`,`grid.coordinateReferenceSystem must be compatible with cellSizeMode '${n}' (declares ${r} coordinates)`)}}function I(e,t,n){l(e,t!=null,`grid must be supplied`);let r=s(t,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);l(e,Array.isArray(r.affine)&&r.affine.length===6&&r.affine.every(Number.isFinite),`grid.affine must contain six finite values`);let i=d(r),o=u(e,i);a(e,n),me(e,i.coordinateReferenceSystem,n),l(e,i.pixelInterpretation===`area`||i.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let[c,f,,p,m,h]=i.affine,g=Math.fround(Math.abs(c*m-f*p));if(l(e,Number.isFinite(g)&&g>=F,`grid.affine absolute determinant must be positive normal float32`),n===`uniform`)return{grid:i,cellCount:o,cellArea:g,originY:0,rowStepY:0};l(e,f===0&&p===0,`grid.affine must be axis-aligned for geographic or web-mercator cellSizeMode`);let _=Math.fround(h),v=Math.fround(m),y=i.pixelInterpretation===`point`?-.5:0,b=i.height+y,x=Math.fround(_+(y+.5)*v),S=Math.fround(_+(b-.5)*v);if(l(e,Number.isFinite(x)&&Number.isFinite(S)&&Math.abs(v)>=F,`grid.affine must give finite float32 row centers and a normal row step`),n===`geographic`){for(let[t,n]of[[h,m],[_,v]]){let r=t+y*n,i=t+b*n;l(e,Math.abs(r)<=90&&Math.abs(i)<=90,`grid.affine geographic outer latitude edges must be within [-90, 90] degrees`)}l(e,Math.abs(x)<90&&Math.abs(S)<90,`grid.affine packed geographic row centers must be strictly between -90 and 90 degrees`)}return{grid:i,cellCount:o,cellArea:g,originY:_,rowStepY:v}}function he(e,t,n=new Float32Array(4)){let r=`getGPUTerrainDEMDifferenceParameterValues`,{cellArea:i,originY:a,rowStepY:o}=I(r,e,t.cellSizeMode??`uniform`),s=Math.fround(t.levelOfDetection);return l(r,t.levelOfDetection>=0&&Number.isFinite(s)&&(t.levelOfDetection===0||s>=F),`levelOfDetection must be zero or positive normal float32`),l(r,n.length>=4,`target must hold at least 4 float32 words`),n.set([i,a,o,s]),n}var L=`GPUTerrainDEMDifference`,R=2,z=256/Uint32Array.BYTES_PER_ELEMENT,B=64,V=253;function ge(e){return Math.ceil(e/z)*z}function _e({grid:e,cellSizeMode:t}){if(t===`uniform`)return`let rowSettingsValid = true;`;let n=e.pixelInterpretation===`point`?`-0.5`:`0.0`;return`
let originY = parameters[parametersOffset + ${P.originY}u];
let rowStepY = parameters[parametersOffset + ${P.rowStepY}u];
var rowSettingsValid = isFiniteValue(originY) && isFiniteValue(rowStepY) &&
  abs(rowStepY) >= 0x1p-126${t===`geographic`?` && abs(originY) <= 90.0 && abs(rowStepY) <= 180.0`:``};
var edge = 0.0;
if (rowSettingsValid) {
  ${t===`geographic`?`
  // Compare offsets with distances to the poles to preserve small offsets near ±90.
  let firstOffset = ${n} * rowStepY;
  let lastOffset = (f32(${e.height}u) + ${n}) * rowStepY;
  rowSettingsValid = min(firstOffset, lastOffset) >= -90.0 - originY &&
    max(firstOffset, lastOffset) <= 90.0 - originY;
  `:``}
  if (rowSettingsValid) {
    let rowCenter = f32(index / ${e.width}u) + ${n} + 0.5;
    edge = originY + rowStepY * rowCenter;
    rowSettingsValid = isFiniteValue(edge)${t===`geographic`?` && abs(edge) < 90.0`:``};
  }
}`}function ve(e,t,n){let{cellSizeMode:r,cellCount:a,planeStride:s,before:c,after:l,coverage:u,parameters:d,output:f}=n,p=`${t}-internal`,m=o(e,`${p}-signed-terms`,`float32`,a),h=o(e,`${p}-volume-planes`,`float32`,R*s),g=o(e,`${p}-count-planes`,`uint32`,3*s),_=o(e,`${p}-gross-totals`,`float32`,2),v=o(e,`${p}-count-totals`,`uint32`,2),y=o(e,`${p}-scale`,`uint32`,1),b=o(e,`${p}-net-words`,`uint32`,3),x=te(a),S=V-Math.ceil(Math.log2(a)),C=[A(e,{id:`${t}-integrate-cells`,operation:L,invocationCount:a,bindings:[k(`beforeElevation`,c.values),k(`afterElevation`,l.values),...c.validity?[k(`beforeValidity`,c.validity)]:[],...l.validity?[k(`afterValidity`,l.validity)]:[],k(`coverage`,u),k(`parameters`,d),k(`terms`,m,`read_write`),k(`counts`,g,`read_write`)],declarations:`
${ae}
override PLANE_STRIDE: u32;`,constants:{PLANE_STRIDE:s},body:`
let validRow = countsOffset + index;
let invalidRow = validRow + PLANE_STRIDE;
let failedRow = invalidRow + PLANE_STRIDE;
terms[termsOffset + index] = 0.0;
counts[validRow] = 0u;
counts[invalidRow] = 0u;

let affineArea = parameters[parametersOffset + ${P.cellArea}u];
let threshold = parameters[parametersOffset + ${P.levelOfDetection}u];
${_e(n)}
let settingsValid = rowSettingsValid && isFiniteValue(affineArea) && affineArea > 0.0 &&
  isFiniteValue(threshold) && threshold >= 0.0;
counts[failedRow] = u32(!settingsValid);

let fraction = coverage[coverageOffset + index];
if (!isFiniteValue(fraction) || fraction < 0.0 || fraction > 1.0) {
  counts[invalidRow] = 1u;
  return;
}
if (fraction == 0.0) { return; }
${c.validity?`if (beforeValidity[beforeValidityOffset + index] == 0u) { counts[invalidRow] = 1u; return; }`:``}
${l.validity?`if (afterValidity[afterValidityOffset + index] == 0u) { counts[invalidRow] = 1u; return; }`:``}
let beforeHeight = beforeElevation[beforeElevationOffset + index];
let afterHeight = afterElevation[afterElevationOffset + index];
if (!isFiniteValue(beforeHeight) || !isFiniteValue(afterHeight)) {
  counts[invalidRow] = 1u;
  return;
}
if (!settingsValid) { return; }
${r===`uniform`?`let cellArea = affineArea;`:`${i(r)}
let cellArea = affineArea * (groundScale.x * groundScale.y);`}
let difference = afterHeight - beforeHeight;
if (!isFiniteValue(difference) || !isFiniteValue(cellArea) || cellArea <= 0.0) {
  counts[failedRow] = 1u;
  counts[invalidRow] = 1u;
  return;
}
if (abs(difference) > threshold) {
  // The covered area is an intermediate in the supported float32 arithmetic.
  let coveredArea = cellArea * fraction;
  if (bitcast<u32>(coveredArea) < 0x00800000u) {
    counts[failedRow] = 1u;
    counts[invalidRow] = 1u;
    return;
  }
  let volume = difference * coveredArea;
  if (!isFiniteValue(volume) || volume == 0.0) {
    counts[failedRow] = 1u;
    counts[invalidRow] = 1u;
    return;
  }
  terms[termsOffset + index] = volume;
}
counts[validRow] = 1u;`}),...re(e,{id:`${t}-term-scale`,operation:L,values:m,scale:y}),A(e,{id:`${t}-partition-gross-terms`,operation:L,invocationCount:a,bindings:[k(`terms`,m),k(`scale`,y),k(`volumes`,h,`read_write`)],declarations:`override PLANE_STRIDE: u32;
override MAXIMUM_TERM_EXPONENT: u32;`,constants:{PLANE_STRIDE:s,MAXIMUM_TERM_EXPONENT:S},body:`
var term = 0.0;
if (scale[scaleOffset] <= MAXIMUM_TERM_EXPONENT) { term = terms[termsOffset + index]; }
volumes[volumesOffset + index] = select(0.0, term, term > 0.0);
volumes[volumesOffset + PLANE_STRIDE + index] = select(0.0, -term, term < 0.0);`}),ne(e,{id:`${t}-clear-net`,operation:L,words:b}),A(e,{id:`${t}-accumulate-net`,operation:L,invocationCount:a,workgroupSize:B,guardIndex:!1,bindings:[k(`terms`,m),k(`scale`,y),k(`netWords`,b,`atomic`)],declarations:`
${O}
${ie(`netWords`)}
override FIXED_POINT_HEADROOM_BITS: u32;
override MAXIMUM_TERM_EXPONENT: u32;
var<workgroup> partials: array<vec3u, ${B}>;`,constants:{FIXED_POINT_HEADROOM_BITS:x,MAXIMUM_TERM_EXPONENT:S},body:`
let lane = localInvocationIndex;
let exponentBits = scale[scaleOffset];
var entry = vec3u(0u);
if (index < INVOCATION_COUNT && exponentBits <= MAXIMUM_TERM_EXPONENT) {
  let unitExponent = getFixedPointUnitExponent(exponentBits, FIXED_POINT_HEADROOM_BITS);
  entry = quantizeFixedPoint(terms[termsOffset + index], unitExponent);
}
partials[lane] = entry;
workgroupBarrier();
for (var stride = ${B/2}u; stride > 0u; stride /= 2u) {
  if (lane < stride) {
    partials[lane] = addFixedPoint(partials[lane], partials[lane + stride]);
  }
  workgroupBarrier();
}
if (lane == 0u) { addFixedPointToNetWords(0u, partials[0]); }`})];for(let t=0;t<R;t++){let n=e.createDataView(h.buffer,{format:`float32`,length:a,byteOffset:t*s*Float32Array.BYTES_PER_ELEMENT});C.push(...new D({id:`${p}-volume-sum-${t}`,input:n,output:e.createDataView(_.buffer,{format:`float32`,length:1,byteOffset:t*Float32Array.BYTES_PER_ELEMENT}),operation:`sum`}).getCommandNodes(e))}let w=[e.createDataView(v.buffer,{format:`uint32`,length:1}),f.status.invalidCount,e.createDataView(v.buffer,{format:`uint32`,length:1,byteOffset:Uint32Array.BYTES_PER_ELEMENT})];for(let[t,n]of w.entries()){let r=e.createDataView(g.buffer,{format:`uint32`,length:a,byteOffset:t*s*Uint32Array.BYTES_PER_ELEMENT});C.push(...new D({id:`${p}-count-sum-${t}`,input:r,output:n,operation:`sum`}).getCommandNodes(e))}return C.push(A(e,{id:`${t}-publish`,operation:L,invocationCount:1,bindings:[k(`grossTotals`,_),k(`countTotals`,v),k(`invalidTotal`,f.status.invalidCount),k(`scale`,y),k(`netWords`,b),k(`volumeOut`,f.volume,`read_write`),k(`validityOut`,f.validity,`read_write`),k(`completeOut`,f.status.complete,`read_write`)],declarations:`
${O}
${oe}
override FIXED_POINT_HEADROOM_BITS: u32;
override MAXIMUM_TERM_EXPONENT: u32;`,constants:{FIXED_POINT_HEADROOM_BITS:x,MAXIMUM_TERM_EXPONENT:S},body:`
let invalidCount = invalidTotal[invalidTotalOffset];
let exponentBits = scale[scaleOffset];
let usable = exponentBits <= MAXIMUM_TERM_EXPONENT && countTotals[countTotalsOffset + 1u] == 0u &&
  (countTotals[countTotalsOffset] > 0u || invalidCount == 0u);
if (usable) {
  let unitExponent = getFixedPointUnitExponent(exponentBits, FIXED_POINT_HEADROOM_BITS);
  let words = vec3u(netWords[netWordsOffset], netWords[netWordsOffset + 1u], netWords[netWordsOffset + 2u]);
  volumeOut[volumeOutOffset] = grossTotals[grossTotalsOffset];
  volumeOut[volumeOutOffset + 1u] = grossTotals[grossTotalsOffset + 1u];
  volumeOut[volumeOutOffset + 2u] = getFixedPointFloat(words, unitExponent);
} else {
  let missing = getNaN();
  volumeOut[volumeOutOffset] = missing;
  volumeOut[volumeOutOffset + 1u] = missing;
  volumeOut[volumeOutOffset + 2u] = missing;
}
validityOut[validityOutOffset] = u32(usable);
completeOut[completeOutOffset] = u32(usable && invalidCount == 0u);`}),j(e,{id:`${t}-publish-approximation`,operation:L,view:f.status.approximation,type:`u32`,value:r===`uniform`?`0u`:`1u`})),C}var ye=`terrain-dem-difference`,H=[`invalidCount`,`complete`,`approximation`],be=6;function U(e,t,n,r){let{id:i}=e,a=`${i} ${t}`,o=s(n,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),c=C(o);return c.storage.kind===`buffer`?(v(c.storage.values,[c.format],e,`${t}.storage.values`),g(i,`${t}.storage.values`,c.storage.values,r.width*r.height)):l(i,c.storage.view!=null,`${t}.storage.view must be a texture view`),c.validity&&(v(c.validity,[`uint32`],e,`${t}.validity`),g(i,`${t}.validity`,c.validity,r.width*r.height)),c.format===`float32`&&c.noDataValue!==void 0&&!Number.isNaN(c.noDataValue)&&b(i,`${t}.noDataValue`,c.noDataValue),c.storage.kind===`texture`?S(a,c,r):(c.scale!==void 0&&b(i,`${t}.scale`,c.scale),c.offset!==void 0&&b(i,`${t}.offset`,c.offset),new f({id:a,metadata:r,bands:[c]})),c}function W(e){return e.storage.kind!==`buffer`||e.format!==`float32`||(e.scale??1)!==1||(e.offset??0)!==0||e.noDataValue!==void 0&&!Number.isNaN(e.noDataValue)}var xe=class{id;estimatedCommandNodeCount;grid;cellSizeMode;cellCount;before;after;coverage;parameters;output;bindingViews;constructor(e){let t=s(e,[`id`,`grid`,`cellSizeMode`,`before`,`after`,`coverage`,`parameters`,`output`]),n=t.id??ye,r={id:n,contributor:`GPUTerrainDEMDifference`};l(n,t.output!=null,`output must be supplied`);let i=t.cellSizeMode??`uniform`,{grid:a,cellCount:o}=I(n,t.grid,i);_(n,`grid cell count`,o,fe,`GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT`),l(n,t.before!=null,`before must be an elevation band`),l(n,t.after!=null,`after must be an elevation band`),p(n,t.before.verticalDatum,t.after.verticalDatum,`before`);let u=U(r,`before`,t.before,a),d=U(r,`after`,t.after,a),f=s(t.output,[`volume`,`validity`,`status`]);l(n,f.status!=null,`output.status must be supplied`);let m=c(n,f.status,H),b=Object.freeze({...f,status:m}),x=[[`coverage`,t.coverage,`float32`,o],[`parameters`,t.parameters,`float32`,4]],S=[...u.storage.kind===`buffer`?[[`before.storage.values`,u.storage.values,u.format,o]]:[],...d.storage.kind===`buffer`?[[`after.storage.values`,d.storage.values,d.format,o]]:[],...u.validity===void 0?[]:[[`before.validity`,u.validity,`uint32`,o]],...d.validity===void 0?[]:[[`after.validity`,d.validity,`uint32`,o]],...x],C=[[`output.volume`,b.volume,`float32`,3],[`output.validity`,b.validity,`uint32`,1],...H.map(e=>[`output.status.${e}`,m[e],`uint32`,1])],w=[...S,...C];for(let[e,t,i,a]of[...x,...C])v(t,[i],r,e),g(n,e,t,a);let T=new Map(S.map(([e,t])=>[h(t),String(e)]));for(let[e,t]of C){let r=h(t),i=T.get(r);l(n,i===void 0,`${e} must use a distinct buffer from ${i}`),T.set(r,e)}this.id=n,this.estimatedCommandNodeCount=8+Number(W(u))+Number(W(d))+5*be,y(n,this.estimatedCommandNodeCount),this.grid=a,this.cellSizeMode=i,this.cellCount=o,this.before=u,this.after=d,this.coverage=t.coverage,this.parameters=t.parameters,this.output=b,this.bindingViews=Object.freeze(Object.fromEntries(w.map(([e,t])=>[e,t])))}getCommandNodes(e){x(e,this.id,this.bindingViews);let t=ge(this.cellCount),n=t*3*Uint32Array.BYTES_PER_ELEMENT;m(e.device,this.id,`count scratch planes`,n,`reduce grid cell count`),_(this.id,`count scratch allocation byte length`,n,e.device.limits.maxBufferSize);let r=W(this.before),i=W(this.after),{limits:a}=e.device;r&&E(this.id,`before`,a,this.before,this.grid),i&&E(this.id,`after`,a,this.after,this.grid);let o=this.cellCount*Float32Array.BYTES_PER_ELEMENT;ee(e,this.id,[],{beforeCalibration:r?o:0,afterCalibration:i?o:0}),w(this.id,e,this.before,[]),w(this.id,e,this.after,[]);let s=T(e,`${this.id}-internal-before`,this.before,this.grid,r),c=T(e,`${this.id}-internal-after`,this.after,this.grid,i),l=e=>({values:e.storage.values,validity:e.validity}),u=ve(e,this.id,{grid:this.grid,cellSizeMode:this.cellSizeMode,cellCount:this.cellCount,planeStride:t,before:l(s.band),after:l(c.band),coverage:this.coverage,parameters:this.parameters,output:this.output});return[...s.nodes,...c.nodes,...u]}},G=28,K=20,q=560,J=11.5,Y=[.03,.15,.59,.88],X=[.72,.19,.98,.82],Z=[-420,420],Q={width:G,height:K,affine:[1,0,0,0,-1,K],pixelInterpretation:`area`};function $(e,t){let n=e%G+.5,r=Math.floor(e/G)+.5;return{left:Math.max(0,n-t/2),right:Math.min(G,n+t/2),top:Math.max(0,r-J/2),bottom:Math.min(K,r+J/2)}}var Se=se({parameters:de,caption:`Move the footprint over synthetic terrain changes. The dots show GPU fill, cut and signed net in cubic metres.`,createInputs(){let e=new Float32Array(q),t=new Float32Array(q),n=new Uint32Array(q),r=new Float32Array(q),i=new Float32Array(q*2);for(let a=0;a<q;a++){let o=a%G+.5,s=Math.floor(a/G)+.5;i[a*2]=o,i[a*2+1]=s;let c=o/G,l=s/K,u=4*Math.exp(-(((c-.29)/.19)**2+((l-.43)/.28)**2)),d=3.6*Math.exp(-(((c-.71)/.18)**2+((l-.63)/.24)**2));e[a]=100+8*l+2*c,t[a]=e[a]+u-d,n[a]=c>.68&&c<.84&&l>.2&&l<.38?0:1,r[a]=n[a]?t[a]-e[a]:NaN}return{before:e,after:t,afterValidity:n,difference:r,cellIndex:le(i),footprintCell:294}},build(e,t){let n=e.upload(`before`,`float32`,t.before),r=e.upload(`after`,`float32`,t.after),i=e.upload(`after-validity`,`uint32`,t.afterValidity),a=e.upload(`input-difference`,`float32`,t.difference),o=e.allocate(`coverage`,`float32`,q),s=new Float32Array(q),c=e.allocate(`settings`,`float32`,4),l=e.allocate(`volume`,`float32`,3),u=e.upload(`volume-categories`,`float32`,Float32Array.of(.5,1.5,2.5)),d=e.allocate(`complete`,`uint32`,1);return e.graph.add(new xe({grid:Q,before:{id:`before`,format:`float32`,storage:{kind:`buffer`,values:n.view}},after:{id:`after`,format:`float32`,storage:{kind:`buffer`,values:r.view},validity:i.view},coverage:o.view,parameters:c.view,output:{volume:l.view,validity:e.allocate(`validity`,`uint32`,1).view,status:{complete:d.view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{difference:a,volume:l,categories:u,complete:d},update(e){let{left:n,right:r,top:i,bottom:a}=$(t.footprintCell,e.coverage);for(let e=0;e<K;e++){let t=Math.max(0,Math.min(e+1,a)-Math.max(e,i));for(let i=0;i<G;i++){let a=Math.max(0,Math.min(i+1,r)-Math.max(i,n));s[e*G+i]=t*a}}o.write(s),c.write(he(Q,{levelOfDetection:e.levelOfDetection}))}}},interaction:{kind:`window`,hint:`move the footprint`,rest:[.32,.49],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=N(i,Y),s=o[2]-o[0],c=o[3]-o[1],l=M((e.x-o[0])/s*G,.5,27.5),u=M((o[3]-e.y)/c*K,.5,19.5),d=ce(t.cellIndex,l,u,t.footprintCell),f=d!==t.footprintCell;t.footprintCell=d;let{left:p,right:m,top:h,bottom:g}=$(d,r.coverage),_=a(n.volume),v=a(n.complete);return{rerun:f,glyphs:[{shape:`box`,minimum:[o[0]+p/G*s,o[3]-g/K*c],maximum:[o[0]+m/G*s,o[3]-h/K*c]}],readout:!_||!v?`Reading volumes…`:Number.isFinite(_[2])?`Fill ${_[0].toFixed(1)} · cut ${_[1].toFixed(1)} · net ${_[2].toFixed(1)} m³${v[0]?``:` · partial overlap`}`:`Volume unavailable`}}},draw({outputs:e,world:t}){let n=ue({rectangle:N(t,X),x:{categories:[`Fill`,`Cut`,`Net`]},y:{range:Z,ticks:[-400,0,400],title:`Volume (m³)`},references:[{value:0}]});return[{layer:`raster`,context:!0,values:e.difference,columns:G,rows:K,panel:Y,ramp:`diverging`,range:[-4,4]},{layer:`text`,...n.grid},{layer:`chart`,kind:`scatter`,values:e.volume,xValues:e.categories,xRange:[0,3],range:Z,rectangle:X,radius:5},{layer:`text`,...n}]}});export{Se as default};