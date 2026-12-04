import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,f as n}from"./spatial-context-DmS4L1rK.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{a as o,i as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,N as l,O as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as h}from"./gpu-matmul-BAxBjl_e.js";import{d as g,s as _,t as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as ee}from"./gpu-neural-residual-layer-norm-BeTu_mkH.js";import{a as y,i as b,o as x,r as S,t as C}from"./monocular-depth-kernels-Cm3NJTax.js";import{t as w}from"./raster-kernel-utils-DFXVd3el.js";import{a as T,n as E}from"./raster-grid-metadata-DO6MhI3g.js";import{n as D}from"./define-run-CmSjKmXo.js";import{M as O,N as k}from"./pointer-overlay-BrluZLp7.js";import{c as A,s as j}from"./embedding-lF-kgM64.js";import{t as M}from"./kernels-CfsKFNuW.js";import{as as N}from"./entry-preview-BpX85BBF.js";var P=`raster-prithvi-encoder`,F=[`blue`,`green`,`red`,`narrowNir`,`swir1`,`swir2`],te=F.length*256,ne=[1087,1342,1433,2734,1958,1363],I=[2248,2179,2178,1850,1242,1049],re=1e-5,ie=(2-2**-23)*2**126,L=Float32Array.BYTES_PER_ELEMENT,R=256/L,ae=33554432;function z(t,n){e(t,Array.isArray(n),`frames must be an array of 1–4 acquisitions`);let r=n.length;return d(t,`frames.length`,r,1,4),Array.from({length:r},(e,t)=>n[t])}function oe(t,n,r){e(t,typeof n==`object`&&!!n,`grid must supply raster metadata`);let a=i(n,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(t,Array.isArray(a.affine)&&a.affine.length===6,`grid.affine must contain six finite values`),a.level!==void 0&&d(t,`grid.level`,a.level,0,2**53-1);let o,s;if(a.levelZeroOrigin!==void 0){let n=a.levelZeroOrigin,r=`grid.levelZeroOrigin must contain two finite coordinates`;e(t,Array.isArray(n)&&n.length===2,r);let[i,c]=[n[0],n[1]];e(t,Number.isFinite(i)&&Number.isFinite(c),r),o=[i,c],s=[i/16,c/16]}let c=E({...a,levelZeroOrigin:o}),{width:l,height:u,affine:f,pixelInterpretation:p}=c;T(t,c),e(t,[l,u].every(e=>e<=224&&e%16==0),`grid width and height must be multiples of 16 in [16, 224]`),e(t,p===`area`||p===`point`,`grid.pixelInterpretation must be area or point`);let[m,h,g,_,v,ee]=f,y=m*v-h*_;e(t,Number.isFinite(y)&&y!==0,`grid.affine must be nonsingular with a finite determinant`);let b=l/16,x=u/16,S=b*x,C=r*192,w=p===`point`?15/2:0,D=E({...c,levelZeroOrigin:s,width:b,height:x,affine:[m*16,h*16,g+(m+h)*w,_*16,v*16,ee+(_+v)*w]});return T(t,D),{width:l,height:u,patchColumns:b,patchRows:x,patchCount:S,dimensions:C,frameCount:r,inputGrid:c,embeddingGrid:D}}function B(e,t=ae){d(e,`maximumWeightBufferBytes`,t,L,2**53-1);let n=Math.floor(t/L),r=[0],i={},a=(a,o)=>{let s=o.reduce((e,t)=>e*t,1);u(e,`weights tensor ${a} bytes (maximumWeightBufferBytes)`,s*L,t,`maximumWeightBufferBytes`);let c=r.length-1,l=Math.ceil(r[c]/R)*R;l+s>n&&(c++,l=0),i[a]={buffer:c,offset:l,shape:o},r[c]=l+s},o=(e,t,n)=>{a(`${e}.weight`,[t,n]),a(`${e}.bias`,[n])},s=e=>{a(`${e}.weight`,[192]),a(`${e}.bias`,[192])};a(`cls_token`,[192]),a(`pos_embed`,[785,192]),a(`temporal_embed_enc.scale`,[1]),a(`location_embed_enc.scale`,[1]),o(`patch_embed.proj`,te,192);for(let e=0;e<12;e++){let t=`blocks.${e}`;s(`${t}.norm1`),o(`${t}.attn.qkv`,192,576),o(`${t}.attn.proj`,192,192),s(`${t}.norm2`),o(`${t}.mlp.fc1`,192,768),o(`${t}.mlp.fc2`,768,192)}return s(`norm`),{bufferLengths:r,tensors:i}}function V(e){return B(P,e)}function H(t,n){let r=V(n),i=Object.entries(r.tensors).map(([n,r])=>{if(n===`pos_embed`)return{name:n,tensor:r,source:U()};let{shape:i}=r,a=t[`encoder.${n}`]??t[n];return e(P,a instanceof Float32Array,`weights tensor ${n} must be a Float32Array`),l(P,`weights tensor ${n}`,a,i.reduce((e,t)=>e*t,1)),{name:n,tensor:r,source:a}}),a=r.bufferLengths.map(e=>new Float32Array(e));for(let{name:e,tensor:{buffer:t,offset:n,shape:r},source:o}of i){let i=a[t];if(r.length===2&&e!==`pos_embed`){let[e,t]=r;for(let r=0;r<t;r++)for(let a=0;a<e;a++)i[n+a*t+r]=o[r*e+a]}else i.set(o,n)}return a}function U(){let e=new Float32Array(150720),t=(t,n,r)=>{let i=r/2;for(let r=0;r<i;r++){let a=n/1e4**(r/i);e[t+r]=Math.sin(a),e[t+i+r]=Math.cos(a)}};for(let e=0;e<784;e++){let n=(e+1)*192;t(n,e%14,72),t(n+72,Math.floor(e/14)%14,72),t(n+144,Math.floor(e/196),48)}return e}var se=`invalid[invalidOffset] == 0u && normalizedComplete[normalizedCompleteOffset] == 1u`;function ce(e,t,n,r,i){return`
let column = index % ${e.width}u;
let row = index / ${e.width}u;
let patchIndex = (row / 16u) * ${e.patchColumns}u + column / 16u;
let cell = (row % 16u) * 16u + column % 16u;
let raw = band[bandOffset + index];
let valid = finite(raw)${r?` && bandValidity[bandValidityOffset + index] != 0u`:``};
if (!valid) { atomicOr(&invalid[invalidOffset], 1u); }
let value = ${i?`(raw - ${ne[n]}.0) / ${I[n]}.0`:`raw`};
let destinationIndex = (${t*e.patchCount}u + patchIndex) * ${te}u
  + ${n*256}u + cell;
destination[destinationOffset + destinationIndex] = select(0.0, value, valid);
`}var W=96,G=W/2,K=`
const COORDINATE_TURNS = array<vec2u, ${G}>(
  ${Array.from({length:G},(e,t)=>{let n=Math.round(2**48/(2*Math.PI*1e4**(t/G)));return`vec2u(${Math.floor(n/2**16)}u, ${n%2**16}u)`}).join(`,
  `)}
);

fn getPrithviMetadataPhase(coordinate: f32, frequencyIndex: u32) -> f32 {
  let frequency = COORDINATE_TURNS[frequencyIndex];
  let integerPart = i32(coordinate);
  let fractionalPart = coordinate - f32(integerPart);
  let lowCarry = (integerPart * i32(frequency.y)) >> 16u;
  let fractionalTurns = i32(round(fractionalPart * f32(frequency.x)));
  let wrapped = bitcast<u32>(integerPart) * frequency.x + bitcast<u32>(lowCarry) + bitcast<u32>(fractionalTurns);
  let radians = f32(bitcast<i32>(wrapped)) * (6.283185307179586 / 4294967296.0);
  // Largest representable f32 strictly inside pi, including after the f32 conversion above.
  let insidePi = 0x1.921fb4p+1f;
  return clamp(radians, -insidePi, insidePi);
}

fn encodeMetadata(first: f32, second: f32, channel: u32) -> f32 {
  let axisChannel = channel % ${W}u;
  let frequencyIndex = axisChannel % ${G}u;
  let coordinate = select(first, second, channel >= ${W}u);
  let angle = getPrithviMetadataPhase(coordinate, frequencyIndex);
  return select(sin(angle), cos(angle), axisChannel >= ${G}u);
}
`,le=`
fn validPrithviDate(year: f32, day: f32) -> bool {
  if (!finite(year) || !finite(day) || year < 1.0 || year > 9999.0 || year != floor(year)
      || day < 1.0 || day != floor(day)) { return false; }
  let calendarYear = u32(year);
  let leap = calendarYear % 4u == 0u && (calendarYear % 100u != 0u || calendarYear % 400u == 0u);
  return day <= select(365.0, 366.0, leap);
}
`;function ue(e,t){return{declarations:w+K+(e?le:``),body:`
let frame = index / 192u;
let channel = index % 192u;
var timeValue = 0.0;
var locationValue = 0.0;
${e?`
let year = temporalCoordinates[temporalCoordinatesOffset + 2u * frame];
let day = temporalCoordinates[temporalCoordinatesOffset + 2u * frame + 1u];
if (validPrithviDate(year, day)) {
  timeValue = timeScale[timeScaleOffset] * encodeMetadata(year, day, channel);
} else {
  atomicOr(&invalid[invalidOffset], 1u);
}
`:``}
${t?`
let latitude = locationCoordinates[locationCoordinatesOffset];
let longitude = locationCoordinates[locationCoordinatesOffset + 1u];
let locationValid = finite(latitude) && finite(longitude) && abs(latitude) <= 90.0 && abs(longitude) <= 180.0;
if (locationValid) {
  locationValue = locationScale[locationScaleOffset] * encodeMetadata(latitude, longitude, channel);
} else {
  atomicOr(&invalid[invalidOffset], 1u);
}
`:``}
destination[destinationOffset + 2u * index] = timeValue;
destination[destinationOffset + 2u * index + 1u] = locationValue;
`}}function de(e,t){let n=e.patchColumns!==14||e.patchRows!==14,r=n?`
let column = patchIndex % ${e.patchColumns}u;
let row = patchIndex / ${e.patchColumns}u;
let coordinate = vec2f(
  f32(column * 13u) / ${Math.max(e.patchColumns-1,1)}.0,
  f32(row * 13u) / ${Math.max(e.patchRows-1,1)}.0);
let position = sampleBicubic(coordinate, vec2u(14u),
  192u, channel, positionStart);
`:`let position = source[positionStart + patchIndex * WIDTH + channel];`;return{declarations:w+`const WIDTH = 192u;
`+(n?C:``),body:`
let token = index / WIDTH;
let channel = index % WIDTH;
var value = 0.0;
if (token == 0u) {
  value = classToken[classTokenOffset + channel] + source[sourceOffset + channel];
} else {
  let frame = (token - 1u) / ${e.patchCount}u;
  let patchIndex = (token - 1u) % ${e.patchCount}u;
  let positionStart = sourceOffset + (1u + frame * 196u) * WIDTH;
  ${r}
  value = projected[projectedOffset + (token - 1u) * WIDTH + channel] + bias[biasOffset + channel] + position;
  ${t?`
  let metadataIndex = encodedMetadataOffset + 2u * (frame * WIDTH + channel);
  value += encodedMetadata[metadataIndex];
  value += encodedMetadata[metadataIndex + 1u];
  `:``}
}
if (!finite(value)) { atomicOr(&invalid[invalidOffset], 1u); }
destination[destinationOffset + index] = value;
`}}function fe(e,t,n,r){return{declarations:w+(n?S:``),body:`
let biased = destination[destinationOffset + index] + bias[biasOffset + index % ${e}u];
let value = ${n?`gelu(biased)`:`biased`}${t?` + residual[residualOffset + index]`:``};
let usable = finite(biased) && finite(value)${r===void 0?``:` && abs(value) <= ${r}`};
if (!usable) { atomicOr(&invalid[invalidOffset], 1u); }
destination[destinationOffset + index] = ${r===void 0?`value`:`select(0.0, value, usable)`};
`}}function pe(e){return`
let patchIndex = index / ${e.dimensions}u;
let frame = (index % ${e.dimensions}u) / 192u;
let channel = index % 192u;
let sourceIndex = (1u + frame * ${e.patchCount}u + patchIndex) * 192u + channel;
let usable = ${se};
vectors[vectorsOffset + index] = select(missing(), normalized[normalizedOffset + sourceIndex], usable);
if (index % ${e.dimensions}u == 0u) { validity[validityOffset + patchIndex] = u32(usable); }
`}var me=`GPURasterPrithviEncoder`,he=64,ge=Float32Array.BYTES_PER_ELEMENT;function q(e,t){return F.length*e+4+Number(t)+132+4+2}function _e(e,t){let{id:n,shape:i,frames:a,standardize:o,weightLayout:s,weights:c,output:l,temporalCoordinates:u,locationCoordinates:d}=t,{patchCount:f,frameCount:p,width:m,height:y,dimensions:S}=i,C=u!==void 0||d!==void 0,T=f*p,E=1+T,D=E*192,O={patches:T*te,patchProjection:T*192,hidden:D,normalized:D,projections:3*D,attended:D,residual:D,expanded:E*768,encodedMetadata:C?2*S:0,invalid:1,epsilon:1,normalizedComplete:1};ve(e,t,O,E,C);let k=[],A=(t,r)=>{k.push(_(e,{id:`${n}-${t}`,operation:me,workgroupSize:he,...r}))},j=(e,t)=>g(e,t),M=(e,t)=>g(e,t,`read_write`),N=t=>r(e,`${n}-${t}-storage`,`float32`,O[t]),P=N(`patches`),ne=N(`patchProjection`),I=N(`hidden`),L=N(`normalized`),R=N(`projections`),ae=N(`attended`),z=N(`residual`),oe=N(`expanded`),B=C?N(`encodedMetadata`):void 0,V=N(`epsilon`),H=r(e,`${n}-invalid-storage`,`uint32`,O.invalid),U=r(e,`${n}-final-complete-storage`,`uint32`,O.normalizedComplete),W=g(`invalid`,H,`atomic`),G=new Map,K=t=>{let n=G.get(t);if(n)return n;let{buffer:r,offset:i,shape:a}=s.tensors[t],o=c[r],l=e.createDataView(o.buffer,{format:`float32`,byteOffset:o.byteOffset+i*ge,length:a.reduce((e,t)=>e*t,1)});return G.set(t,l),l},le=(t,r,i,a,o)=>{let c=`${r}.weight`,[l,u]=s.tensors[c].shape;k.push(...new h({id:`${n}-${t}-matmul`,left:a,right:K(c),output:o,m:i,k:l,n:u}).getCommandNodes(e))},q=(e,t,n,r,i,a=!1,o)=>{let[,c]=s.tensors[`${t}.weight`].shape;le(e,t,E,n,r),A(`${e}-epilogue`,{invocationCount:E*c,bindings:[M(`destination`,r),j(`bias`,K(`${t}.bias`)),W,...i?[j(`residual`,i)]:[]],...fe(c,i!==void 0,a,o)})},_e=(e,t,n)=>{A(e,{invocationCount:E,bindings:[j(`source`,n),j(`gain`,K(`${t}.weight`)),j(`shift`,K(`${t}.bias`)),M(`destination`,L)],body:x(192,0).replace(`sqrt(1e-6)`,`sqrt(${re})`)})};k.push(v(e,{id:`${n}-clear-invalid`,operation:me,view:H,type:`u32`,value:`0u`}));for(let[e,t]of a.entries())for(let[n,r]of t.entries())A(`gather-${e}-${F[n]}`,{invocationCount:m*y,bindings:[j(`band`,r.values),M(`destination`,P),W,...r.validity?[j(`bandValidity`,r.validity)]:[]],declarations:w,body:ce(i,e,n,r.validity!==void 0,o)});le(`patch-projection`,`patch_embed.proj`,T,P,ne),B&&A(`metadata`,{invocationCount:S,bindings:[...u?[j(`temporalCoordinates`,u),j(`timeScale`,K(`temporal_embed_enc.scale`))]:[],...d?[j(`locationCoordinates`,d),j(`locationScale`,K(`location_embed_enc.scale`))]:[],M(`destination`,B),W],...ue(u!==void 0,d!==void 0)}),A(`assemble-tokens`,{invocationCount:D,bindings:[j(`projected`,ne),j(`bias`,K(`patch_embed.proj.bias`)),j(`source`,K(`pos_embed`)),j(`classToken`,K(`cls_token`)),...B?[j(`encodedMetadata`,B)]:[],M(`destination`,I),W],...de(i,C)});let ye=b(E,192,3);for(let e=0;e<12;e++){let t=`block-${e}`,n=`blocks.${e}`;_e(`${t}-norm1`,`${n}.norm1`,I),q(`${t}-qkv`,`${n}.attn.qkv`,L,R),A(`${t}-attention`,{invocationCount:E*3*he,guardIndex:!1,bindings:[j(`projections`,R),M(`destination`,ae)],...ye}),q(`${t}-attention-output`,`${n}.attn.proj`,ae,z,I),_e(`${t}-norm2`,`${n}.norm2`,z),q(`${t}-expand`,`${n}.mlp.fc1`,L,oe,void 0,!0),q(`${t}-contract`,`${n}.mlp.fc2`,oe,I,z,!1,e===11?ie:void 0)}return k.push(v(e,{id:`${n}-epsilon`,operation:me,view:V,type:`f32`,value:String(re)})),k.push(...new ee({id:`${n}-final-norm`,device:e.device,rowCount:E,width:192,input:I,scale:K(`norm.weight`),shift:K(`norm.bias`),parameters:V,output:{values:L,status:{complete:U}}}).getCommandNodes(e)),A(`publish-vectors`,{invocationCount:f*S,bindings:[j(`invalid`,H),j(`normalizedComplete`,U),j(`normalized`,L),M(`vectors`,l.vectors),M(`validity`,l.validity)],declarations:w,body:pe(i)}),A(`publish-status`,{invocationCount:1,bindings:[j(`invalid`,H),j(`normalizedComplete`,U),M(`complete`,l.status.complete)],body:`complete[completeOffset] = u32(${se});`}),k}function ve(t,n,r,i,a){let{device:s}=t,{limits:l}=s,{id:d,views:f}=n;e(d,s.type===`webgpu`,`device must support WebGPU compute`),o(t,d,f);for(let[e,t]of Object.entries(f))t&&u(d,`${e} buffer byteLength`,t.buffer.byteLength,l.maxBufferSize);u(d,`workgroup invocations`,256,l.maxComputeInvocationsPerWorkgroup),u(d,`workgroup size X`,256,l.maxComputeWorkgroupSizeX),u(d,`workgroup size Y`,16,l.maxComputeWorkgroupSizeY),u(d,`workgroup size Z`,1,l.maxComputeWorkgroupSizeZ),u(d,`workgroup storage bytes`,Math.max(2048,y(i)),l.maxComputeWorkgroupStorageSize);let p=a?7:6;u(d,`storage buffer bindings`,p,l.maxStorageBuffersPerShaderStage),u(d,`bindings per group`,p,l.maxBindingsPerBindGroup),u(d,`bind group count`,1,l.maxBindGroups);let{width:m,height:h}=n.shape,g=Math.max(Math.ceil(m*h/he),Math.ceil(i*768/he),i*3,Math.ceil(i/16)*48);u(d,`workgroups per dispatch`,g,l.maxComputeWorkgroupsPerDimension**3);for(let[e,t]of Object.entries(r)){if(t===0)continue;let n=t*ge;c(s,d,`${e} scratch`,n,`reduce grid dimensions or frame count`),u(d,`${e} scratch byteLength`,n,l.maxBufferSize,`maxBufferSize`)}}var ye=class{id;dimensions;pixelCount;embeddingGrid;estimatedCommandNodeCount;plan;commandNodes=new WeakMap;constructor(t){let{id:n=P,grid:r,frames:a,standardize:o=!0,temporalCoordinates:c,locationCoordinates:u,spatialContext:d,weights:f,maximumWeightBufferBytes:h,output:g}=i(t,[`id`,`grid`,`frames`,`standardize`,`temporalCoordinates`,`locationCoordinates`,`spatialContext`,`weights`,`maximumWeightBufferBytes`,`output`]),_=z(n,a),v=oe(n,r,_.length);e(n,typeof o==`boolean`,`standardize must be boolean`),xe(n,u!==void 0,d);let ee=c!==void 0||u!==void 0,y=q(v.frameCount,ee);p(n,y);let b={temporalCoordinates:c,locationCoordinates:u},x=v.width*v.height,S=_.map((t,r)=>F.map(a=>{let o=t?.[a],s=`frames[${r}].${a}`;e(n,!!o,`${s} must supply a float32 buffer band`);let{format:c,storage:l,validity:u,noDataValue:d,scale:f,offset:p}=i(o,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(n,c===`float32`&&l?.kind===`buffer`,`${s} must be a float32 buffer band`),e(n,(f??1)===1&&(p??0)===0,`${s} scale/offset must be identity (1/0)`),e(n,d===void 0||Number.isNaN(d),`${s}.noDataValue must be omitted or NaN; supply validity for a finite sentinel`);let{values:m}=i(l,[`values`]);return J(n,`${s}.storage.values`,m,`float32`,x),u!==void 0&&J(n,`${s}.validity`,u,`uint32`,x),b[`${s}.storage.values`]=m,b[`${s}.validity`]=u,{values:m,validity:u}}));c!==void 0&&J(n,`temporalCoordinates`,c,`float32`,v.frameCount*2),u!==void 0&&J(n,`locationCoordinates`,u,`float32`,2);let C=B(n,h);e(n,Array.isArray(f),`weights must be an array of packed float32 shards`),l(n,`weights`,f,C.bufferLengths.length);let w=C.bufferLengths.map((e,t)=>{let r=`weights[${t}]`,i=f[t];return J(n,r,i,`float32`,e),b[r]=i,i});e(n,!!g,`output must supply vectors, validity and status.complete`);let{vectors:T,validity:E,status:D}=i(g,[`vectors`,`validity`,`status`]),O=be(n,D);J(n,`output.vectors`,T,`float32`,v.patchCount*v.dimensions),J(n,`output.validity`,E,`uint32`,v.patchCount),J(n,`output.status.complete`,O,`uint32`,1);let k={"output.vectors":T,"output.validity":E,"output.status.complete":O};s(n,k,{separateDispatches:!0}),s(n,{"output.vectors":T,"output.validity":E},{strictAlignedBindings:!0}),m(n,k,b),this.id=n,this.dimensions=v.dimensions,this.pixelCount=v.patchCount,this.embeddingGrid=v.embeddingGrid,this.estimatedCommandNodeCount=y,this.plan={id:n,shape:v,frames:S,standardize:o,temporalCoordinates:c,locationCoordinates:u,weights:w,weightLayout:C,output:{vectors:T,validity:E,status:{complete:O}},views:{...b,...k}}}getCommandNodes(e){let t=this.commandNodes.get(e);if(t)return t;let n=Object.freeze(_e(e,this.plan));return this.commandNodes.set(e,n),n}};function be(t,n,r=`views`){e(t,typeof n==`object`&&!!n,`output.status must supply complete`);let{complete:i}=a(t,n,[`complete`],`output.status`,r);return e(t,i!=null,`output.status must supply complete`),i}function xe(r,i,a){if(e(r,i===(a!==void 0),`spatialContext must accompany locationCoordinates and vice versa`),!i)return;let o=t(`${r} spatialContext`,a,{coordinateSpaces:[`longitude-latitude`]});return e(r,o.datum!==void 0&&n(o.datum)===`EPSG:4326`,`spatialContext.datum must be WGS84 for locationCoordinates`),o}function J(e,t,n,r,i){f(n,[r],`${e} ${t}`,e),l(e,t,n,i)}var Se=16,Y={columns:4,rows:3},X=Y.columns*Y.rows,Z={columns:Y.columns*Se,rows:Y.rows*Se},Q=[`blue`,`green`,`red`,`narrowNir`,`swir1`,`swir2`],Ce=2,we=192,$=115;function Te(){let{tensors:e}=V(),t=Object.fromEntries(Object.entries(e).filter(([e])=>e!==`pos_embed`).map(([e,{shape:t}])=>[e,new Float32Array(t.reduce((e,t)=>e*t,1)).fill(+!!/norm[12]?\.weight$/.test(e))]));t[`temporal_embed_enc.scale`][0]=1.1,t[`location_embed_enc.scale`][0]=.8,t[`patch_embed.proj.bias`][$]=1;let n=t[`patch_embed.proj.weight`],r=Se**2;for(let e=0;e<Q.length;e++)for(let t of[51,61,211,221]){let i=$+e;n[(i*Q.length+e)*r+t]=.2,n[($*Q.length+e)*r+t]=[.05,.05,-.1,.32,-.08,-.06][e]}for(let e=0;e<12;e++){let n=`blocks.${e}`,r=t[`${n}.attn.qkv.weight`];for(let e of[0,1,2])r[(e*we+$)*we+$]=.4;t[`${n}.attn.proj.weight`][22195]=.08}return H(t)}var Ee=D({parameters:N,caption:`Synthetic HLS, illustrative weights. Probe channel 116 of the second acquisition.`,createInputs({world:e}){let t=Array.from({length:Ce},(e,t)=>Q.map((e,n)=>Float32Array.from({length:Z.columns*Z.rows},(e,r)=>{let i=r%Z.columns,a=Math.floor(r/Z.columns),o=Math.tanh((i-28-9*Math.sin(a/10))/5),s=Math.sin(i/10+t+n/2)*Math.cos(a/12);return[1150,1450,1550,2950,2050,1450][n]+(n===3?1700:500)*o+700*s}))),n=new Float32Array(X*2);for(let t=0;t<X;t++)n.set(A(Y,e,t),t*2);return{frames:t,weights:Te(),patchIndex:k(n),probedPatch:-1}},build(e,t){let n=t.frames.map((t,n)=>Object.fromEntries(Q.map((r,i)=>{let a=`frame-${n}-${r}`;return[r,{id:a,format:`float32`,storage:{kind:`buffer`,values:e.upload(a,`float32`,t[i]).view}}]}))),r=e.upload(`nir-context`,`float32`,t.frames[1][3]),i=e.allocate(`time`,`float32`,4),a=e.allocate(`location`,`float32`,2),o=t.weights.map((t,n)=>e.upload(`weights-${n}`,`float32`,t).view),s=e.allocate(`vectors`,`float32`,X*384),c=e.allocate(`validity`,`uint32`,X),l=e.allocate(`complete`,`uint32`,1);e.graph.add(new ye({grid:{width:Z.columns,height:Z.rows,affine:[30,0,568e3,0,-30,4194e3],pixelInterpretation:`area`,coordinateReferenceSystem:{authority:`EPSG:32611`}},frames:n,weights:o,temporalCoordinates:i.view,locationCoordinates:a.view,spatialContext:{coordinateSpace:`longitude-latitude`,metric:`none`,datum:`EPSG:4326`},output:{vectors:s.view,validity:c.view,status:{complete:l.view}}}));let u=e.upload(`component-index`,`uint32`,Uint32Array.of(307)),d=e.allocate(`patch-feature`,`float32`,X);return M(e,`prithvi-component-extract`,s,384,u,d),{outputs:{features:d,nearInfrared:r},update(e){i.write(Float32Array.of(2020,35,2021,e[`temporalCoordinates.dayOfYear`])),a.write(Float32Array.of(37.9,e[`locationCoordinates.longitude`]))}}},interaction:{kind:`probe`,hint:`probe a patch`,rest:[.42,.48],resolve(e,{inputs:t,world:n,outputs:r,peek:i}){let a=O(t.patchIndex,e.x,e.y,t.probedPatch);t.probedPatch=a;let o=i(r.features)?.[a];return{glyphs:[j(Y,n,a)],readout:o===void 0?`Channel 116`:Number.isFinite(o)?`Channel 116  ${o.toFixed(2)}`:`NoData patch`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.nearInfrared,...Z,range:[500,5300]},{layer:`raster`,values:e.features,...Y,ramp:`diverging`,range:[-3.5,3.5]}]});export{Ee as default};