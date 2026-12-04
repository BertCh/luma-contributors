import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,c as n,l as r,r as i}from"./raster-band-utils-CSuUYOxG.js";import{n as a,t as o}from"./gpu-terrain-horizon-sd2Nz2JD.js";import{t as s}from"./gpu-raster-DyQ7IG51.js";import{t as c}from"./crs-identifier-Dtoa_xyB.js";import{d as l,n as u}from"./construction-snapshot-DoJVhTks.js";import{D as d,M as f,N as p,O as m,_ as h,j as g,v as _,x as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as y,n as b}from"./raster-grid-metadata-DO6MhI3g.js";import{t as x}from"./raster-view-validation-CV1Y_wvR.js";import{i as S,n as C,r as w}from"./terrain-illumination-utils-l4UnRWaP.js";import{r as T}from"./terrain-binding-preflight-BtK0W7sy.js";import{d as E,s as D,u as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as k}from"./raster-band-CkYV6eRc.js";import{t as A}from"./gpu-raster-grid-Czdi1kaA.js";import{n as j}from"./define-run-CmSjKmXo.js";import{B as M}from"./pointer-overlay-BrluZLp7.js";import{t as N}from"./channel-BRqBNcsA.js";import{E as P}from"./entry-preview-BpX85BBF.js";function F(e){let t=new Float32Array(e),n=new Uint32Array(t.buffer);for(let r=0;r<e;r++){let i=180+360*r;t[r]=i/e,t[r]*e<i&&n[r]++}return t}function I(t,n=new Float32Array(1)){let i=`getGPUSkyVisibilityDilutionParameterValues`,{elevationMaskDegrees:a}=t;return e(i,Number.isFinite(a)&&a>=0&&a<=90,`elevationMaskDegrees must be finite and in [0, 90]`),r(i,n,1),n[0]=a,n}var L={INSUFFICIENT_SATELLITES:1,SINGULAR_GEOMETRY:2,INPUT_INCOMPLETE:4},R=5,z=1,B=`-1.0`,V=`-2.0`,H=1e4,U=O(H*.99),W=O(1/H),G=`
fn satelliteStart(satellite: u32) -> u32 {
  return preparedOffset + ${z}u + satellite * ${R}u;
}
`;function K(e){return z+R*e}var q=`
fn computeDilution(covariance: mat3x3f, mean: vec3f, visibleCount: f32) -> vec4f {
  let eastCofactors = cross(covariance[1], covariance[2]);
  let northCofactors = cross(covariance[2], covariance[0]);
  let upCofactors = cross(covariance[0], covariance[1]);
  let principalCofactors = vec3f(eastCofactors.x, northCofactors.y, upCofactors.z);
  let covarianceDeterminant = dot(covariance[0], eastCofactors);
  let firstMinor = covariance[0].x;
  let secondMinor = upCofactors.z;
  let pivotsReliable =
    firstMinor >= ${W} &&
    secondMinor >= ${W} * firstMinor &&
    covarianceDeterminant >= ${W} * secondMinor;
  if (!pivotsReliable || !all(principalCofactors > vec3f(0.0))) {
    return vec4f(0.0);
  }
  let adjugate = transpose(mat3x3f(eastCofactors, northCofactors, upCofactors));
  let horizontal = principalCofactors.x + principalCofactors.y;
  let position = horizontal + principalCofactors.z;
  let geometric = position + covarianceDeterminant + dot(mean, adjugate * mean);
  if (2.0 * geometric >= ${U} * covarianceDeterminant) {
    return vec4f(0.0);
  }
  return sqrt(vec4f(geometric, position, horizontal, principalCofactors.z) /
    (covarianceDeterminant * visibleCount));
}
`,J=`
fn packedVisibilityCutoff(elevation: f32) -> f32 {
  if (elevation < 0.001953125) { return 32768.0; } // Below 2^-9 and the first positive code.
  let bits = bitcast<u32>(elevation);
  let significand = (bits & 0x7fffffu) | 0x800000u;
  let shift = 150u - (bits >> 23u);
  // Split significand * (2^15 - 1) into two 32-bit words, accounting for subtraction borrow.
  let shiftedLow = significand << 15u;
  let productHigh = (significand >> 17u) - u32(shiftedLow < significand);
  let productLow = shiftedLow - significand;
  var whole = productHigh;
  if (shift < 32u) {
    whole = (productHigh << (32u - shift)) | (productLow >> shift);
  }
  return f32(32768u + whole / 90u);
}
`,Y=`
fn readHorizonCode(element: u32) -> u32 {
  let word = horizon[horizonOffset + (element >> 1u)];
  return (word >> ((element & 1u) * 16u)) & 0xffffu;
}
`;function ee(e){return`
const SECTOR_BOUNDARIES = array<f32, ${e}>(${Array.from(F(e),O).join(`, `)});

fn getCompassSector(azimuth: f32) -> u32 {
  // Float32 error here is less than one sector. Test either adjacent boundary in the
  // uploaded angle's domain to correct the estimate before wrapping.
  let estimate = min(u32(azimuth * f32(DIRECTION_COUNT) / 360.0 + 0.5), DIRECTION_COUNT);
  if (estimate > 0u && azimuth < SECTOR_BOUNDARIES[estimate - 1u]) {
    return estimate - 1u;
  }
  if (estimate < DIRECTION_COUNT && azimuth >= SECTOR_BOUNDARIES[estimate]) {
    return (estimate + 1u) % DIRECTION_COUNT;
  }
  return estimate % DIRECTION_COUNT;
}
`}function te(e,t,n,r){let{satelliteDirections:i,parameters:a,terrain:o,output:s}=r,{directionCount:c,horizonFormat:u=`float32`}=o,d=u===`unorm16`,f=i.length,p=o.kind===`horizon`?o.validity:void 0,m=l(e,`${t}-satellite-geometry`,`float32`,K(f)),h=`GPUSkyVisibilityDilution`,g=D(e,{id:`${t}-prepare-satellites`,operation:h,variant:`prepare-satellites`,invocationCount:Math.max(1,f),bindings:[E(`settings`,a),E(`prepared`,m,`read_write`),...f?[E(`directions`,i)]:[]],constants:f?{DIRECTION_COUNT:c}:void 0,declarations:`
${C}
${f?`override DIRECTION_COUNT: u32;\n${G}
${ee(c)}
${d?J:``}`:``}
`,body:`
  let mask = settings[settingsOffset];
  let validMask = isFiniteValue(mask) && mask >= 0.0 && mask <= 90.0;
  if (index == 0u) {
    prepared[preparedOffset] = select(0.0, 1.0, validMask);
  }
  ${f?`let directionStart = directionsOffset + 2u * index;
  let azimuth = directions[directionStart];
  let elevation = directions[directionStart + 1u];
  let record = satelliteStart(index);
  if (!isFiniteValue(azimuth) || azimuth < 0.0 || azimuth > 360.0 ||
      !isFiniteValue(elevation) || elevation < -90.0 || elevation > 90.0) {
    prepared[record + 4u] = ${V};
    return;
  }
  if (!validMask || elevation < mask) {
    prepared[record + 4u] = ${B};
    return;
  }
  let azimuthRadians = select(azimuth, 0.0, azimuth == 360.0) * DEGREES_TO_RADIANS;
  let elevationRadians = elevation * DEGREES_TO_RADIANS;
  let horizontal = select(cos(elevationRadians), 0.0, elevation == 90.0);
  // cos(zenith angle) - 1, evaluated without cancellation near zenith.
  let halfZenithSine = sin((90.0 - elevation) * (0.5 * DEGREES_TO_RADIANS));
  prepared[record] = sin(azimuthRadians) * horizontal;
  prepared[record + 1u] = cos(azimuthRadians) * horizontal;
  prepared[record + 2u] = -2.0 * halfZenithSine * halfZenithSine;
  prepared[record + 3u] = ${d?`packedVisibilityCutoff(elevation)`:`elevation`};
  prepared[record + 4u] = f32(getCompassSector(azimuth));`:``}`}),{INSUFFICIENT_SATELLITES:_,SINGULAR_GEOMETRY:v,INPUT_INCOMPLETE:y}=L,b=p?`horizonValidity[horizonValidityOffset + pixel] != 0u`:o.kind===`dem`?d?`readHorizonCode(pixel * DIRECTION_COUNT) != 0u`:`isFiniteValue(readHorizonAngle(pixel * DIRECTION_COUNT))`:`true`;return[g,D(e,{id:`${t}-measure-dilution`,operation:h,variant:`measure-dilution-${u}`,invocationCount:n,bindings:[E(`horizon`,o.horizon),...p?[E(`horizonValidity`,p)]:[],E(`prepared`,m),E(`visibleCounts`,s.visibleSatelliteCount,`read_write`),E(`dilution`,s.dilution,`read_write`),E(`validity`,s.validity,`read_write`),E(`cellFlags`,s.cellFlags,`read_write`),E(`approximation`,s.status.approximation,`read_write`)],constants:{DIRECTION_COUNT:c,SATELLITE_COUNT:f},declarations:`
override DIRECTION_COUNT: u32;
override SATELLITE_COUNT: u32;
${C}
${G}
${d?Y:w(`float32`,`horizon`)}
${q}

struct VisibilityResult {
  count: u32,
  flags: u32,
  dilution: vec4f,
}

fn measureDilution(pixel: u32) -> VisibilityResult {
  let unavailable = vec4f(getQuietNaN(pixel));
  if (prepared[preparedOffset] == 0.0 || !(${b})) {
    return VisibilityResult(0u, ${y}u, unavailable);
  }
  var visibleCount = 0u;
  var mean = vec3f(0.0);
  var scatterDiagonal = vec3f(0.0);
  var scatterCross = vec3f(0.0);
  // Bounded by GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES at construction.
  for (var satellite = 0u; satellite < 128u; satellite++) {
    if (satellite >= SATELLITE_COUNT) { break; }
    let record = satelliteStart(satellite);
    let sector = prepared[record + 4u];
    if (sector == ${V}) {
      return VisibilityResult(0u, ${y}u, unavailable);
    }
    if (sector == ${B}) { continue; }
    let element = pixel * DIRECTION_COUNT + u32(sector);
    ${d?`let code = readHorizonCode(element);
    if (code == 0u) { return VisibilityResult(0u, ${y}u, unavailable); }
    if (f32(code) > prepared[record + 3u]) { continue; }`:`let obstruction = readHorizonAngle(element);
    if (!isFiniteValue(obstruction) || obstruction < -90.0 || obstruction > 90.0) {
      return VisibilityResult(0u, ${y}u, unavailable);
    }
    if (prepared[record + 3u] < obstruction) { continue; }`}
    let direction = vec3f(prepared[record], prepared[record + 1u], prepared[record + 2u]);
    let delta = direction - mean;
    visibleCount++;
    let inverseCount = 1.0 / f32(visibleCount);
    mean = mean + delta * inverseCount;
    // Welford update accumulates the covariance without subtracting two large moments.
    let weight = 1.0 - inverseCount;
    scatterDiagonal = scatterDiagonal + (delta * delta) * weight;
    scatterCross = scatterCross + (delta * delta.yzx) * weight;
  }
  if (visibleCount < 4u) {
    return VisibilityResult(visibleCount, ${_}u, unavailable);
  }
  let count = f32(visibleCount);
  let diagonal = scatterDiagonal / count;
  let offDiagonal = scatterCross / count;
  let covariance = mat3x3f(
    vec3f(diagonal.x, offDiagonal.x, offDiagonal.z),
    vec3f(offDiagonal.x, diagonal.y, offDiagonal.y),
    vec3f(offDiagonal.z, offDiagonal.y, diagonal.z)
  );
  let result = computeDilution(covariance, mean + vec3f(0.0, 0.0, 1.0), count);
  if (!all(result > vec4f(0.0)) ||
      !isFiniteValue(result.x) || !isFiniteValue(result.y) ||
      !isFiniteValue(result.z) || !isFiniteValue(result.w)) {
    return VisibilityResult(visibleCount, ${v}u, unavailable);
  }
  return VisibilityResult(visibleCount, 0u, result);
}
`,body:`
  let result = measureDilution(index);
  visibleCounts[visibleCountsOffset + index] = result.count;
  cellFlags[cellFlagsOffset + index] = result.flags;
  validity[validityOffset + index] = select(0u, 1u, result.flags == 0u);
  let dilutionStart = dilutionOffset + 4u * index;
  dilution[dilutionStart] = result.dilution.x;
  dilution[dilutionStart + 1u] = result.dilution.y;
  dilution[dilutionStart + 2u] = result.dilution.z;
  dilution[dilutionStart + 3u] = result.dilution.w;
  if (index == 0u) { approximation[approximationOffset] = 1u; }
`})]}var X=[`visibleSatelliteCount`,`dilution`,`validity`,`cellFlags`],Z=[`approximation`],ne=4294967232,re=8,ie=8;function ae(t,n){if(n===void 0)return;let r=c(n.authority??``);if(r===`EPSG:4326`||r===`OGC:CRS84`)return`geographic`;if(r===`EPSG:3857`)return`web-mercator`;e(t,!1,`grid.coordinateReferenceSystem must identify a supported compass-aligned CRS (EPSG:4326, OGC:CRS84, or EPSG:3857); use a supplied compass horizon for other grids`)}var oe=class{id;estimatedCommandNodeCount;pixelCount;props;horizonProducer;constructor(r){let a=u(r,[`id`,`grid`,`terrain`,`satelliteDirections`,`parameters`,`output`]),c=a.id??`sky-visibility-dilution`;this.id=c;let l=b(a.grid);this.pixelCount=y(c,l);let d=a.terrain,C=d.kind,w=u(d,[`directionCount`,`horizonFormat`,`horizon`]),{directionCount:T,horizonFormat:E=`float32`,horizon:D}=w;e(c,C===`horizon`||C===`dem`,`terrain.kind must be horizon or dem`),h(c,`terrain.directionCount`,T,4,64),e(c,E===`float32`||E===`unorm16`,`terrain.horizonFormat must be float32 or unorm16`),m(c,`grid cell count times terrain.directionCount`,this.pixelCount*T,ne),g(D,[E===`float32`?`float32`:`uint32`],`${c} terrain.horizon`,c),p(c,`terrain.horizon`,D,S(E,this.pixelCount,T));let O=Object.freeze(C===`dem`?{...w,...u(d,[`parameters`,`maximumRadius`,`stepGrowth`,`cellSizeMode`]),kind:`dem`,elevation:Object.freeze(n(d.elevation))}:{...w,...u(d,[`validity`,`sectorFrame`]),kind:`horizon`});O.kind===`horizon`&&e(c,O.sectorFrame===void 0||O.sectorFrame===`terrain-grid`||O.sectorFrame===`compass`,`terrain.sectorFrame must be terrain-grid or compass`);let k;if(O.kind===`dem`||O.sectorFrame!==`compass`){let[t,n,,r,i]=l.affine;e(c,t>0&&n===0&&r===0&&i!==0,`${O.kind===`dem`?`terrain.kind dem`:`terrain.sectorFrame terrain-grid`} requires grid.affine to have axis-aligned, east-increasing columns and nonzero rows`),k=ae(c,l.coordinateReferenceSystem)}let A=u(a.output,[...X,`status`]);e(c,!!A.status,`output.status must supply approximation`),f(c,A.status,Z,e=>`output.status.${String(e)} is unsupported; only approximation is writable`);let j=Object.freeze({...A,status:u(A.status,Z)}),{satelliteDirections:M,parameters:N}=a;g(M,[`float32x2`],`${c} satelliteDirections`,c),h(c,`satelliteDirections.length`,M.length,0,128),g(N,[`float32`],`${c} parameters`,c),p(c,`parameters`,N,1);for(let e of X)g(j[e],[e===`dilution`?`float32x4`:`uint32`],`${c} output.${e}`,c),p(c,`output.${e}`,j[e],this.pixelCount);g(j.status.approximation,[`uint32`],`${c} output.status.approximation`,c),p(c,`output.status.approximation`,j.status.approximation,1),O.kind===`horizon`&&O.validity!==void 0&&(g(O.validity,[`uint32`],`${c} terrain.validity`,c),p(c,`terrain.validity`,O.validity,this.pixelCount));let P=[...X.map(e=>j[e]),j.status.approximation],F=M.length?[N,M]:[N],I=O.kind===`horizon`&&O.validity?[D,O.validity]:[D],L=O.kind===`dem`?[...i(O.elevation),O.parameters]:I;if(x(c,[...F,...L],O.kind===`dem`?[...P,D]:P,[...O.kind===`dem`?[{inputs:L,outputs:[D]}]:[],{inputs:F,outputs:[]},{inputs:I,outputs:P}]),this.props=Object.freeze({...a,grid:l,terrain:O,output:j}),this.estimatedCommandNodeCount=2+(O.kind===`dem`?T+re:0),_(c,this.estimatedCommandNodeCount),O.kind===`dem`){if(k!==void 0&&e(c,O.cellSizeMode===void 0||O.cellSizeMode===k,`terrain.cellSizeMode must be ${k} for grid.coordinateReferenceSystem`),O.elevation.storage.kind===`texture`)t(`${c} terrain.elevation`,O.elevation,l);else{for(let e of[`scale`,`offset`]){let t=O.elevation[e];t!==void 0&&v(c,`terrain.elevation.${e}`,t)}new s({id:`${c} terrain.elevation`,metadata:l,bands:[O.elevation]})}this.horizonProducer=new o({id:`${c} terrain`,grid:l,elevation:O.elevation,parameters:O.parameters,maximumRadius:O.maximumRadius,stepGrowth:O.stepGrowth,cellSizeMode:O.cellSizeMode??k,directionCount:T,horizonFormat:E,output:{horizon:D}})}}getCommandNodes(e){let{id:t,props:n}=this,{grid:r,terrain:i,satelliteDirections:a,parameters:o,output:s}=n,c={"terrain.horizon":i.horizon,"terrain.validity":i.kind===`horizon`?i.validity:void 0,satelliteDirections:a,parameters:o,"output.visibleSatelliteCount":s.visibleSatelliteCount,"output.dilution":s.dilution,"output.validity":s.validity,"output.cellFlags":s.cellFlags,"output.status.approximation":s.status.approximation};return d(t,e,Object.values(c)),T(e,t,{...c,satelliteDirections:a.length===0?void 0:a},{"satellite geometry":K(a.length)*4}),m(t,`visibility storage bindings`,c[`terrain.validity`]?8:7,e.device.limits.maxStorageBuffersPerShaderStage),i.kind===`dem`&&m(t,`terrain.elevation conversion workgroups per dispatch dimension`,Math.ceil(Math.max(r.width,r.height)/ie),e.device.limits.maxComputeWorkgroupsPerDimension),[...this.horizonProducer?.getCommandNodes(e)??[],...te(e,t,this.pixelCount,n)]}},Q=[[0,30],[120,30],[240,30],[0,90],[55,18],[150,52],[200,22],[295,40],[325,23]],$=16,se=10,ce=j({parameters:P,createInputs({aspect:e,world:t}){let n=Math.max(16,Math.min(56,Math.round(28*e)));return{grid:A({width:n,height:28,cellSize:se,origin:[0,280]}),elevation:Float32Array.from({length:n*28},(e,t)=>{let r=t%n/(n-1),i=Math.floor(t/n)/27,a=(r-.43-.15*Math.sin((i+.1)*Math.PI))/.035,o=(i-.62+.48*(r-.28))/.055;return 78*Math.exp(-(a**2))+43*Math.exp(-(o**2)-((r-.28)/.18)**2)}),bounds:[0,0,t.width,t.height],rotation:0}},build(e,t){let{grid:n}=t,r=n.width*n.height,i=e.upload(`elevation`,`float32`,t.elevation),o=e.allocate(`satellite-directions`,`float32x2`,Q.length),s=e.allocate(`elevation-mask`,`float32`,1),c=e.allocate(`horizon-settings`,`float32`,8),l=e.allocate(`dilution`,`float32x4`,r),u=e.allocate(`visible-satellite-count`,`uint32`,r);return e.graph.add(new oe({grid:n,terrain:{kind:`dem`,elevation:k(i.view,n),parameters:c.view,directionCount:$,horizon:e.allocate(`horizon`,`float32`,r*$).view,maximumRadius:22,stepGrowth:1},satelliteDirections:o.view,parameters:s.view,output:{dilution:l.view,visibleSatelliteCount:u.view,validity:e.allocate(`validity`,`uint32`,r).view,cellFlags:e.allocate(`cell-flags`,`uint32`,r).view,status:{approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{elevation:i,positionDilution:N(e,l,1,`position-dilution`),visibleSatelliteCount:u},update({elevationMaskDegrees:e,maximumDistance:r}){s.write(I({elevationMaskDegrees:e})),c.write(a({maximumDistance:r},n)),o.write(Float32Array.from(Q.flatMap(([e,n])=>[(e+t.rotation+360)%360,n])))}}},interaction:{kind:`aim`,hint:`rotate the sky`,rest:[.5,.22],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=[r.width/2,r.height/2],o=Math.round(Math.atan2(e.x-a[0],e.y-a[1])*180/Math.PI),s=o!==t.rotation;t.rotation=o;let{index:c}=M(t.grid.width,t.grid.height,t.bounds,e.x,e.y),l=i(n.visibleSatelliteCount)?.[c],u=i(n.positionDilution)?.[c],d=u===void 0?`…`:Number.isFinite(u)?u.toFixed(2):`—`,f=l===void 0?`Sky ${o}°`:`${o}° · ${l} sats · PDOP ${d}`;return{rerun:s,glyphs:[{shape:`arrow`,from:a,to:[e.x,e.y]}],readout:f}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.elevation,columns:e.grid.width,rows:e.grid.height,ramp:`grey`,range:[0,85],smoothing:!0},{layer:`raster`,values:t.positionDilution,columns:e.grid.width,rows:e.grid.height,ramp:`sequential`,range:[1.4,4.5],alpha:.83}]});export{ce as default};