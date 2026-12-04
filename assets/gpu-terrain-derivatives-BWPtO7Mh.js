import{r as e}from"./terrain-binding-preflight-BtK0W7sy.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-raster-buffer-to-texture-C6NRWGHC.js";import{_ as i,c as a,d as o,f as s,i as c,l,m as u,n as d,p as f,r as p,v as m,x as h}from"./raster-band-utils-CSuUYOxG.js";import{i as g}from"./raster-utils-D69jkzq-.js";import{s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as v,i as y,j as b,x}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as S}from"./wgsl-common-BKrfDSni.js";import{a as C,n as w}from"./raster-grid-metadata-DO6MhI3g.js";import{a as T,c as E,f as D,t as O,u as k}from"./raster-grid-004g_EJ0.js";import{a as A,i as j,r as M}from"./terrain-geomorphometry-utils-BhOWldiC.js";var N=[-1,0,1,-2,0,2,-1,0,1],P=[-1,-2,-1,0,0,0,1,2,1],F=[-3,0,3,-10,0,10,-3,0,3],I=[-3,-10,-3,0,0,0,3,10,3],L=class extends h{operator;direction;scale;constructor(e){let t=e.id??`gpu-raster-gradient`;if(e.operator!==`sobel`&&e.operator!==`scharr`)throw Error(`${t} gradient operator must be sobel or scharr`);if(e.direction!==`x`&&e.direction!==`y`)throw Error(`${t} gradient direction must be x or y`);let n=z(e.scale,t),r=R(e.operator,e.direction);super({...e,id:t,radius:1,kernel:r.map(e=>e*n),noDataPolicy:`propagate`,normalize:!1}),this.operator=e.operator,this.direction=e.direction,this.scale=n}};function R(e,t){return e===`sobel`?t===`x`?N:P:t===`x`?F:I}function z(e,t){let n=e??1;if(!Number.isFinite(n)||n<=0)throw Error(`${t} derivative scale must be finite and positive`);if(g(n),Math.fround(n)===0)throw Error(`${t} derivative scale must fit in positive float32`);return n}var B={cellSizeIndex:0,northEdgeIndex:5};function V(e,t,n=new Float32Array(8)){return u(`getGPUTerrainDerivativesParameterValues`,t),l(`getGPUTerrainDerivativesParameterValues`,n,8),x(`getGPUTerrainDerivativesParameterValues`,`zFactor`,e.zFactor??1),x(`getGPUTerrainDerivativesParameterValues`,`azimuthDegrees`,e.azimuthDegrees??315),x(`getGPUTerrainDerivativesParameterValues`,`altitudeDegrees`,e.altitudeDegrees??45),n[2]=e.zFactor??1,n[3]=e.azimuthDegrees??315,n[4]=e.altitudeDegrees??45,n[7]=0,D(n,t,B),n}var H=[`slope`,`aspect`,`hillshade`,`validity`,`hillshadeTexture`],U=[`id`,`grid`,`elevation`,`parameters`,`output`,`cellSizeMode`,`slopeUnits`,`rowDirection`,`borderMode`],W=class{id;props;requiredHalo;rowDirection;constructor(e){let t=n(e,U),r=Object.freeze({...t,grid:w(t.grid),elevation:Object.freeze(a(t.elevation)),output:n(t.output,H)});this.id=r.id??`terrain-derivatives`,this.props=r;let o=r.borderMode??`one-sided`;this.requiredHalo=o===`one-sided`?2:1;let{id:c}=this,{output:l}=r,d=C(c,r.grid);if(!l.slope&&!l.aspect&&!l.hillshade&&!l.validity&&!l.hillshadeTexture)throw Error(`${c} requires at least one output`);for(let[e,t,n]of[[`slope`,l.slope,`float32`],[`aspect`,l.aspect,`float32`],[`hillshade`,l.hillshade,`float32`],[`validity`,l.validity,`uint32`]])if(t&&(b(t,[n],`${c} output.${e}`),t.length!==d))throw Error(`${c} output.${e} must contain one value per pixel`);if(m(c,r.parameters,8),i(c,`output.hillshadeTexture`,l.hillshadeTexture,[`r32float`,`rgba32float`],r.grid),k(c,r.cellSizeMode),f(c,r.grid,r.cellSizeMode),u(c,r.grid),![`degrees`,`percent`].includes(r.slopeUnits??`degrees`))throw Error(`${c} slopeUnits must be degrees or percent`);if(this.rowDirection=A(c,r.grid,r.rowDirection),![`one-sided`,`clamp`,`reflect`,`constant`,`nodata`].includes(o))throw Error(`${c} borderMode must be one-sided, clamp, reflect, constant, or nodata`);s(c,[l.slope,l.aspect,l.hillshade,l.validity],[...p(r.elevation),r.parameters])}getCommandNodes(n){let{id:i,props:a}=this,{output:s}=a,{width:l,height:u}=a.grid,d=a.borderMode??`one-sided`,f=d===`one-sided`,p=f?2:0;e(n,i,a,{"gradient scratch":4*(l+p)*(u+p)}),o(i,n,a.elevation,[s.hillshadeTexture]),v(i,n,[a.parameters,s.slope,s.aspect,s.hillshade,s.validity]);let m=l*u,h=c(n,i,a.elevation,a.grid,f?`reuse-canonical`:!1),g=[...h.nodes],_=f?M(n,{id:i,operation:`GPUTerrainDerivatives`,width:l,height:u,band:h.band}):void 0;g.push(..._?.nodes??[]);let b=_?.width??l,x=_?.height??u,S=[`x`,`y`].map(e=>{let r=t(n,`${i}-gradient-${e}-values`,`float32`,b*x),a=t(n,`${i}-gradient-${e}-validity`,`uint32`,b*x);return g.push(...y(n,()=>new L({id:`${i}-gradient-${e}`,width:b,height:x,input:_?.band??h.band,output:r,outputValidity:a,operator:`sobel`,direction:e,borderMode:d===`one-sided`?`clamp`:d,scale:1}).addToGraph(n))),{values:r,validity:a}}),C=s.hillshade??(s.hillshadeTexture?t(n,`${i}-hillshade`,`float32`,m):void 0);if(g.push(G(n,{id:`${i}-shade`,width:l,height:u,gradientX:S[0].values,gradientY:S[1].values,gradientValidity:S[0].validity,settings:a.parameters,slope:s.slope,aspect:s.aspect,hillshade:C,validity:s.validity,cellSizeMode:a.cellSizeMode??`uniform`,slopeUnits:a.slopeUnits??`degrees`,rowDirection:this.rowDirection,isPadded:f})),s.hillshadeTexture&&C){let e=s.hillshadeTexture;g.push(...y(n,()=>new r({id:`${i}-hillshade-texture`,input:{id:`${i}-hillshade-band`,format:`float32`,storage:{kind:`buffer`,values:C}},output:e,channel:0}).addToGraph(n)))}return g}};function G(e,t){let n=[{name:`gradientX`,view:t.gradientX,type:`f32`,access:`read`},{name:`gradientY`,view:t.gradientY,type:`f32`,access:`read`},{name:`gradientValidity`,view:t.gradientValidity,type:`u32`,access:`read`},{name:`settings`,view:t.settings,type:`f32`,access:`read`}];return t.slope&&n.push({name:`slopeValues`,view:t.slope,type:`f32`,access:`read_write`}),t.aspect&&n.push({name:`aspectValues`,view:t.aspect,type:`f32`,access:`read_write`}),t.hillshade&&n.push({name:`hillshadeValues`,view:t.hillshade,type:`f32`,access:`read_write`}),t.validity&&n.push({name:`validityValues`,view:t.validity,type:`u32`,access:`read_write`}),_(e,{id:t.id,operation:`GPUTerrainDerivatives`,variant:`shade-${t.cellSizeMode}${t.isPadded?`-padded`:``}`,bindings:n,invocationCount:t.width*t.height,declarations:`const WIDTH: u32 = ${t.width}u;
const HEIGHT: u32 = ${t.height}u;
const PI: f32 = 3.141592653589793;
${O}
const RADIANS_TO_DEGREES: f32 = 57.29577951308232;
${E(t.rowDirection)}
${d}
${t.aspect?S:``}
${T(t.cellSizeMode,B)}`,body:`let row = index / WIDTH;
  ${j(t.isPadded)}
  let rawX = gradientX[gradientXOffset + gradientIndex];
  let rawY = gradientY[gradientYOffset + gradientIndex];
  let groundCell = getGroundCellSize(row);
  let zFactor = settings[settingsOffset + 2u];
  // Sobel responds 8 to a unit-per-pixel ramp, so Horn's derivative is raw / (8 * cell).
  let eastGradient = zFactor * rawX / (8.0 * groundCell.x);
  let northGradient = ROW_NORTH_SIGN * zFactor * rawY / (8.0 * groundCell.y);
  let larger = max(abs(eastGradient), abs(northGradient));
  let smaller = min(abs(eastGradient), abs(northGradient));
  var gradientMagnitude = 0.0;
  if (larger > 0.0) {
    let ratio = smaller / larger;
    gradientMagnitude = larger * sqrt(1.0 + ratio * ratio);
  }
  let isValid = gradientValidity[gradientValidityOffset + gradientIndex] != 0u &&
    ${t.hillshade?`isFiniteValue(settings[settingsOffset + 3u]) && isFiniteValue(settings[settingsOffset + 4u]) &&`:``}
    isFiniteValue(rawX) && isFiniteValue(rawY) && groundCell.x > 0.0 && groundCell.y > 0.0 &&
    isFiniteValue(eastGradient) && isFiniteValue(northGradient) && isFiniteValue(gradientMagnitude);
  let invalidValue = bitcast<f32>(0x7fc00000u | (index & 0u));
  ${t.slope?`let slope = ${t.slopeUnits===`degrees`?`atan(gradientMagnitude) * RADIANS_TO_DEGREES`:`gradientMagnitude * 100.0`};
  slopeValues[slopeValuesOffset + index] = select(invalidValue, slope, isValid);`:``}
  ${t.aspect?`var aspect = -1.0;
  if (gradientMagnitude > 0.0) {
    // -northGradient is -0.0 on a pure east or west slope with north row order (FX-17).
    aspect = guardedAtan2(-eastGradient, -northGradient) * RADIANS_TO_DEGREES;
    if (aspect < 0.0) { aspect += 360.0; }
    if (aspect >= 360.0) { aspect -= 360.0; }
  }
  aspectValues[aspectValuesOffset + index] = select(invalidValue, aspect, isValid);`:``}
  ${t.hillshade?`let azimuth = settings[settingsOffset + 3u] * DEGREES_TO_RADIANS;
  let altitude = settings[settingsOffset + 4u] * DEGREES_TO_RADIANS;
  let light = vec3<f32>(sin(azimuth) * cos(altitude), cos(azimuth) * cos(altitude), sin(altitude));
  let normal = normalize(vec3<f32>(-eastGradient, -northGradient, 1.0));
  let shade = max(dot(normal, light), 0.0);
  hillshadeValues[hillshadeValuesOffset + index] = select(invalidValue, shade, isValid);`:``}
  ${t.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``}`})}export{V as n,L as r,W as t};