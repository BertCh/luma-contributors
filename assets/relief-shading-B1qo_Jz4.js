import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./terrain-binding-preflight-BtK0W7sy.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-raster-buffer-to-texture-C6NRWGHC.js";import{r as i}from"./gpu-terrain-derivatives-BWPtO7Mh.js";import{s as a,u as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as s,i as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as u}from"./wgsl-common-BKrfDSni.js";import{_ as d,d as f,f as p,i as m,l as h,m as g,p as _,r as v,v as y}from"./raster-band-utils-CSuUYOxG.js";import{n as b,u as x}from"./terrain-illumination-utils-l4UnRWaP.js";import{a as S}from"./raster-grid-metadata-DO6MhI3g.js";import{a as C,c as w,f as T,u as E}from"./raster-grid-004g_EJ0.js";import{a as D,i as O,r as k}from"./terrain-geomorphometry-utils-BhOWldiC.js";import{n as A}from"./define-run-CmSjKmXo.js";import{p as j}from"./inputs-whB07slW.js";import{i as M}from"./pointer-overlay-BrluZLp7.js";import{t as N}from"./horizon-DF-infcr.js";import{h as P,i as F}from"./terrain-CcCFv0Z5.js";import{t as I}from"./relief-CcqfaXl5.js";import{G as L}from"./entry-preview-BpX85BBF.js";var R=.72,z=65,B={cellSizeIndex:0,northEdgeIndex:3},V=20,H=44,U=76,W=[{azimuthDegrees:225,altitudeDegrees:30},{azimuthDegrees:270,altitudeDegrees:30},{azimuthDegrees:315,altitudeDegrees:30},{azimuthDegrees:360,altitudeDegrees:30}];function G(t,n,r=new Float32Array(80)){g(`getGPUReliefShadingParameterValues`,n),h(`getGPUReliefShadingParameterValues`,r,80);let i=t.lights??`mdow`;e(`getGPUReliefShadingParameterValues`,i===`mdow`||Array.isArray(i),`lights must be mdow or an array of lights; received ${String(i)}`);let a=i===`mdow`?W:i;if(a.length<1||a.length>8)throw Error(`Relief shading needs 1 to 8 lights`);let o=t.elevationStops??[];if(o.length>8)throw Error(`Relief shading supports at most 8 elevation stops`);for(let t=1;t<o.length;t++){if(!(o[t].elevation>o[t-1].elevation))throw Error(`Relief shading elevation stops must be strictly ascending`);let n=o[t-1].elevation,r=o[t].elevation;e(`getGPUReliefShadingParameterValues`,Math.fround(r)>Math.fround(n),`elevationStops must remain strictly ascending: requested ${n}, ${r}; encoded ${Math.fround(n)}, ${Math.fround(r)}`)}for(let[e,t]of o.entries())l(`getGPUReliefShadingParameterValues`,`elevationStops[${e}].elevation`,t.elevation);let s=t.contrastLowElevation??0,c=t.contrastHighElevation??0;(t.contrastStrength??0)!==0&&(l(`getGPUReliefShadingParameterValues`,`contrastLowElevation`,s),l(`getGPUReliefShadingParameterValues`,`contrastHighElevation`,c),e(`getGPUReliefShadingParameterValues`,c<=s||Math.fround(c)>Math.fround(s),`contrast elevations must retain distinct endpoints: requested ${s}, ${c}; encoded ${Math.fround(s)}, ${Math.fround(c)}`));let u=t.lightWeighting??(i===`mdow`?`aspect`:`fixed`);e(`getGPUReliefShadingParameterValues`,u===`fixed`||u===`aspect`||u===`imhof-swing`,`lightWeighting must be fixed, aspect or imhof-swing; received ${u}`);let d=t.warmColor??[1,.95,.85],f=t.coolColor??[.8,.85,1];r.fill(0,0,80),r.set([0,0,t.zFactor??1,0,0,a.length,u===`imhof-swing`?2:+(u===`aspect`),t.hillshadeStrength??1,t.skyViewStrength??1,t.textureShadeStrength??.5,t.exposure??1,t.tintStrength??.3,d[0],d[1],d[2],o.length,f[0],f[1],f[2],t.imhofSwingDegrees??(u===`imhof-swing`?z:0)]);for(let[e,t]of a.entries())r.set([t.azimuthDegrees,t.altitudeDegrees??45,t.weight??1],V+e*3);for(let[e,t]of o.entries())r.set([t.elevation,...t.color],H+e*4);return r.set([t.curvatureStrength??1,t.contrastLowElevation??0,t.contrastHighElevation??0,t.contrastStrength??0],U),T(r,n,B),r}var K=class{id;props;requiredHalo;rowDirection;constructor(e){this.id=e.id??`relief-shading`,this.props=e,this.requiredHalo=e.borderMode===`one-sided`?2:1;let{id:t}=this,{output:n}=e,r=S(t,e.grid);if(!n.hillshade&&!n.relief&&!n.color&&!n.validity&&!n.hillshadeTexture&&!n.reliefTexture)throw Error(`${t} requires at least one output`);for(let[i,a]of[[`skyViewFactor`,e.skyViewFactor],[`textureShade`,e.textureShade],[`curvature`,e.curvature],[`output.hillshade`,n.hillshade],[`output.relief`,n.relief]])x(t,i,a,`float32`,r);x(t,`output.color`,n.color,`uint32`,r),x(t,`output.validity`,n.validity,`uint32`,r),y(t,e.parameters,80);for(let[r,i]of[[`output.hillshadeTexture`,n.hillshadeTexture],[`output.reliefTexture`,n.reliefTexture]])d(t,r,i,[`r32float`,`rgba32float`],e.grid);E(t,e.cellSizeMode??`uniform`),_(t,e.grid,e.cellSizeMode),g(t,e.grid),this.rowDirection=D(t,e.grid,e.rowDirection),p(t,[n.hillshade,n.relief,n.color,n.validity],[...v(e.elevation),e.parameters,e.skyViewFactor,e.textureShade,e.curvature])}getCommandNodes(e){let o=!!(this.props.output.relief||this.props.output.color||this.props.output.validity||this.props.output.reliefTexture);t(e,this.id,{...this.props,skyViewFactor:o?this.props.skyViewFactor:void 0,textureShade:o?this.props.textureShade:void 0,curvature:o?this.props.curvature:void 0},{"gradient scratch":4*(this.props.grid.width+(this.props.borderMode===`one-sided`?2:0))*(this.props.grid.height+(this.props.borderMode===`one-sided`?2:0))});let{id:l,props:d}=this,{output:p}=d,{width:h,height:g}=d.grid;f(l,e,d.elevation,[p.hillshadeTexture,p.reliefTexture]),s(l,e,[d.parameters,d.skyViewFactor,d.textureShade,d.curvature,p.hillshade,p.relief,p.color,p.validity]);let _=h*g,v=d.borderMode??`clamp`,y=v===`one-sided`,x=!!(p.relief||p.color||p.validity||p.reliefTexture),S=m(e,l,d.elevation,d.grid,x||y),T=[...S.nodes],E=y?k(e,{id:l,operation:`GPUReliefShading`,width:h,height:g,band:S.band}):void 0;T.push(...E?.nodes??[]);let D=E?.width??h,A=E?.height??g,j=O(y),M=[`x`,`y`].map(t=>{let r=n(e,`${l}-gradient-${t}-values`,`float32`,D*A),a=n(e,`${l}-gradient-${t}-validity`,`uint32`,D*A);return T.push(...c(e,()=>new i({id:`${l}-gradient-${t}`,width:D,height:A,input:E?.band??S.band,output:r,outputValidity:a,operator:`sobel`,direction:t,borderMode:v===`one-sided`?`clamp`:v,scale:1}).addToGraph(e))),{values:r,validity:a}}),N=p.hillshade??n(e,`${l}-hillshade`,`float32`,_),P=d.cellSizeMode??`uniform`;T.push(a(e,{id:`${l}-hillshade`,operation:`GPUReliefShading`,variant:`hillshade-${P}`,bindings:[{name:`gradientX`,view:M[0].values,type:`f32`,access:`read`},{name:`gradientY`,view:M[1].values,type:`f32`,access:`read`},{name:`gradientValidity`,view:M[0].validity,type:`u32`,access:`read`},{name:`settings`,view:d.parameters,type:`f32`,access:`read`},{name:`hillshadeValues`,view:N,type:`f32`,access:`read_write`}],invocationCount:_,declarations:`const WIDTH: u32 = ${h}u;
const HEIGHT: u32 = ${g}u;
${w(this.rowDirection)}
const LIGHT_OFFSET: u32 = ${V}u;
const MAX_LIGHT_COUNT: u32 = 8u;
${b}
${u}
${C(P,B)}`,body:`let row = index / WIDTH;
  ${j}
  let rawX = gradientX[gradientXOffset + gradientIndex];
  let rawY = gradientY[gradientYOffset + gradientIndex];
  let groundCell = getGroundCellSize(row);
  let zFactor = settings[settingsOffset + 2u];
  // Sobel responds 8 to a unit-per-pixel ramp, so Horn's derivative is raw / (8 * cell).
  let eastGradient = zFactor * rawX / (8.0 * groundCell.x);
  let northGradient = ROW_NORTH_SIGN * zFactor * rawY / (8.0 * groundCell.y);
  let normal = normalize(vec3<f32>(-eastGradient, -northGradient, 1.0));
  let isFlat = eastGradient == 0.0 && northGradient == 0.0;
  // Downslope aspect clockwise from north.
  let aspect = guardedAtan2(-eastGradient, -northGradient);
  let lightCount = min(u32(max(settings[settingsOffset + 5u], 0.0)), MAX_LIGHT_COUNT);
  // Read the enum as bits: floating comparisons may flush unsupported subnormal words to zero.
  let weighting = bitcast<u32>(settings[settingsOffset + 6u]);
  let fixedWeighting = (weighting & 0x7fffffffu) == 0u;
  let aspectWeighting = weighting == 0x3f800000u;
  let swingWeighting = weighting == 0x40000000u;
  let swingRadians = settings[settingsOffset + 19u] * DEGREES_TO_RADIANS;
  let swingFactor = smoothstep(0.05, 0.4, length(normal.xy));
  var weightedSum = 0.0;
  var weightSum = 0.0;
  for (var light = 0u; light < lightCount; light++) {
    let slot = settingsOffset + LIGHT_OFFSET + light * 3u;
    let baseAzimuth = settings[slot] * DEGREES_TO_RADIANS;
    var azimuth = baseAzimuth;
    if (swingWeighting) {
      azimuth += swingRadians * sin(aspect - baseAzimuth) * swingFactor;
    }
    let altitude = settings[slot + 1u] * DEGREES_TO_RADIANS;
    var weight = settings[slot + 2u];
    if (aspectWeighting) {
      let angle = sin(aspect - azimuth);
      weight = select(angle * angle, 1.0, isFlat);
    }
    let direction = vec3<f32>(sin(azimuth) * cos(altitude), cos(azimuth) * cos(altitude), sin(altitude));
    weightedSum += weight * max(dot(normal, direction), 0.0);
    weightSum += weight;
  }
  let shade = select(0.0, weightedSum / weightSum, weightSum > 0.0);
  let isValid = gradientValidity[gradientValidityOffset + gradientIndex] != 0u &&
    (fixedWeighting || aspectWeighting || swingWeighting) &&
    (!swingWeighting || isFiniteValue(swingRadians)) &&
    isFiniteValue(rawX) && isFiniteValue(rawY) && groundCell.x > 0.0 && groundCell.y > 0.0 &&
    isFiniteValue(shade);
  hillshadeValues[hillshadeValuesOffset + index] = select(getQuietNaN(index), shade, isValid);`}));let F=p.relief??(p.reliefTexture?n(e,`${l}-relief`,`float32`,_):void 0),I=d.textureShade,L=3+[d.skyViewFactor,d.textureShade,d.curvature,p.relief??p.reliefTexture,p.color,p.validity].filter(Boolean).length,R=x&&!!d.curvature&&L>8;R&&(I=n(e,`${l}-detail`,`float32`,_),T.push(q(e,{id:`${l}-detail`,pixelCount:_,settings:d.parameters,textureShade:d.textureShade,curvature:d.curvature,detail:I}))),x&&T.push(J(e,{id:`${l}-compose`,pixelCount:_,elevation:S.band.storage.values,hillshade:N,settings:d.parameters,skyViewFactor:d.skyViewFactor,textureShade:I,textureShadeFolded:R,curvature:R?void 0:d.curvature,relief:F,color:p.color,validity:p.validity}));for(let[t,n,i]of[[`hillshade`,N,p.hillshadeTexture],[`relief`,F,p.reliefTexture]])i&&n&&T.push(...c(e,()=>new r({id:`${l}-${t}-texture`,input:{id:`${l}-${t}-band`,format:`float32`,storage:{kind:`buffer`,values:n}},output:i,channel:0}).addToGraph(e)));return T}};function q(e,t){let n=[{name:`settings`,view:t.settings,type:`f32`,access:`read`},{name:`curvatureValues`,view:t.curvature,type:`f32`,access:`read`}];return t.textureShade&&n.push({name:`textureShade`,view:t.textureShade,type:`f32`,access:`read`}),n.push({name:`detailValues`,view:t.detail,type:`f32`,access:`read_write`}),a(e,{id:t.id,operation:`GPUReliefShading`,variant:`detail`,bindings:n,invocationCount:t.pixelCount,declarations:b,body:`var detail = settings[settingsOffset + ${U}u] * curvatureValues[curvatureValuesOffset + index];
  ${t.textureShade?`detail += settings[settingsOffset + 9u] * textureShade[textureShadeOffset + index];`:``}
  detailValues[detailValuesOffset + index] = select(getQuietNaN(index), detail, isFiniteValue(detail));`})}function J(e,t){let n=[{name:`elevationValues`,view:t.elevation,type:`f32`,access:`read`},{name:`hillshadeValues`,view:t.hillshade,type:`f32`,access:`read`},{name:`settings`,view:t.settings,type:`f32`,access:`read`}];return t.skyViewFactor&&n.push({name:`skyView`,view:t.skyViewFactor,type:`f32`,access:`read`}),t.textureShade&&n.push({name:`textureShade`,view:t.textureShade,type:`f32`,access:`read`}),t.curvature&&n.push({name:`curvatureValues`,view:t.curvature,type:`f32`,access:`read`}),t.relief&&n.push({name:`reliefValues`,view:t.relief,type:`f32`,access:`read_write`}),t.color&&n.push({name:`colorValues`,view:t.color,type:`u32`,access:`read_write`}),t.validity&&n.push({name:`validityValues`,view:t.validity,type:`u32`,access:`read_write`}),a(e,{id:t.id,operation:`GPUReliefShading`,variant:`compose`,bindings:n,invocationCount:t.pixelCount,declarations:`const STOP_OFFSET: u32 = ${H}u;
const CONTRAST_PIVOT: f32 = ${o(R)};
const MAX_STOP_COUNT: u32 = 8u;
${b}
fn getSettingsColor(slot: u32) -> vec3<f32> {
  return vec3<f32>(settings[settingsOffset + slot], settings[settingsOffset + slot + 1u],
    settings[settingsOffset + slot + 2u]);
}
fn getElevationColor(elevation: f32) -> vec3<f32> {
  let stopCount = min(u32(max(settings[settingsOffset + 15u], 0.0)), MAX_STOP_COUNT);
  if (stopCount == 0u) { return vec3<f32>(0.85); }
  var color = getSettingsColor(STOP_OFFSET + 1u);
  if (elevation <= settings[settingsOffset + STOP_OFFSET]) { return color; }
  for (var stop = 1u; stop < stopCount; stop++) {
    let slot = STOP_OFFSET + stop * 4u;
    let lowerElevation = settings[settingsOffset + slot - 4u];
    let upperElevation = settings[settingsOffset + slot];
    color = getSettingsColor(slot + 1u);
    if (elevation < upperElevation) {
      let blend = (elevation - lowerElevation) / (upperElevation - lowerElevation);
      return mix(getSettingsColor(slot - 3u), color, blend);
    }
  }
  return color;
}`,body:`let hillshade = hillshadeValues[hillshadeValuesOffset + index];
  var shade = mix(1.0, hillshade, settings[settingsOffset + 7u]);
  var isValid = isFiniteValue(hillshade);
  ${t.skyViewFactor?`let skyViewFactor = skyView[skyViewOffset + index];
  isValid = isValid && isFiniteValue(skyViewFactor);
  shade *= mix(1.0, skyViewFactor, settings[settingsOffset + 8u]);`:``}
  ${t.textureShade?`let textureValue = textureShade[textureShadeOffset + index];
  isValid = isValid && isFiniteValue(textureValue);
  shade += ${t.textureShadeFolded?``:`settings[settingsOffset + 9u] * `}textureValue;`:``}
  ${t.curvature?`let curvatureValue = curvatureValues[curvatureValuesOffset + index];
  isValid = isValid && isFiniteValue(curvatureValue);
  shade += settings[settingsOffset + ${U}u] * curvatureValue;`:``}
  let contrastStrength = settings[settingsOffset + 79u];
  if (contrastStrength != 0.0) {
    let low = settings[settingsOffset + 77u];
    let high = settings[settingsOffset + 78u];
    let elevation = elevationValues[elevationValuesOffset + index];
    let ramp = select(select(0.0, 1.0, elevation >= low), smoothstep(low, high, elevation), high > low);
    shade = mix(CONTRAST_PIVOT, shade, mix(1.0 - contrastStrength, 1.0, ramp));
    isValid = isValid && isFiniteValue(shade);
  }
  let relief = clamp(shade * settings[settingsOffset + 10u], 0.0, 1.0);
  ${t.relief?`reliefValues[reliefValuesOffset + index] = select(getQuietNaN(index), relief, isValid);`:``}
  ${t.color?`let tintStrength = settings[settingsOffset + 11u];
  let lightness = clamp(2.0 * hillshade - 1.0, -1.0, 1.0);
  var tint = mix(vec3<f32>(1.0), getSettingsColor(12u), lightness * tintStrength);
  if (lightness < 0.0) {
    tint = mix(vec3<f32>(1.0), getSettingsColor(16u), -lightness * tintStrength);
  }
  let base = getElevationColor(elevationValues[elevationValuesOffset + index]);
  let color = clamp(base * relief * tint, vec3<f32>(0.0), vec3<f32>(1.0));
  colorValues[colorValuesOffset + index] = select(0u, pack4x8unorm(vec4<f32>(color, 1.0)), isValid);`:``}
  ${t.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``}`})}var Y=A({parameters:L,caption:`Elevation and a sky view factor in; a lit relief out, darkened in hollows by the sky view factor.`,createInputs:e=>F(e.world,j(e,65536,180)),build(e,t){let n=P(e,t),{grid:r,band:i,elevation:a,cellCount:o}=n,{skyViewFactor:s}=N(e,n,{directionCount:16,maximumRadius:30}),c=e.allocate(`parameters`,`float32`,80),l=e.allocate(`relief`,`float32`,o),u=e.allocate(`color`,`uint32`,o);return e.graph.add(new K({grid:r,elevation:i,skyViewFactor:s.view,parameters:c.view,output:{relief:l.view,color:u.view}})),{outputs:{elevation:a,relief:l},update:e=>c.write(G({lights:[{azimuthDegrees:e.azimuthDegrees,altitudeDegrees:e.altitudeDegrees}],skyViewStrength:e.skyViewStrength,exposure:e.exposure,zFactor:e.zFactor},r))}},interaction:M(L,{hint:`aim the light`,angle:`azimuthDegrees`,distance:{parameter:`altitudeDegrees`,invert:!0},readout:e=>`light ${e.azimuthDegrees}° · ${e.altitudeDegrees}° up`}),draw:({inputs:e,outputs:t})=>[I(e,t.relief)]});export{Y as default};