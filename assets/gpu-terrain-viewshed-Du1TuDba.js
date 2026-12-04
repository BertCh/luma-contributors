import{n as e,r as t}from"./terrain-binding-preflight-BtK0W7sy.js";import{n,r}from"./vertical-datum-CNu7jLiK.js";import{d as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-raster-buffer-to-texture-C6NRWGHC.js";import{n as o}from"./earth-DODowzP2.js";import{s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as c,i as l,j as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,n as p,r as m}from"./gpu-raster-extrema-pyramid-CFppLtRK.js";import{a as h}from"./raster-grid-metadata-DO6MhI3g.js";import{_ as g,d as _,f as v,i as y,l as b,m as x,n as S,p as C,r as w,v as T}from"./raster-band-utils-CSuUYOxG.js";import{r as E,u as D}from"./raster-grid-004g_EJ0.js";import{i as O,n as k,r as A,t as j}from"./terrain-sight-line-mofQf3AZ.js";var M={hidden:0,visible:1,outOfRange:2,noData:3,marginal:4};function N(e,t,n=new Float32Array(10)){x(`getGPUTerrainViewshedParameterValues`,t),b(`getGPUTerrainViewshedParameterValues`,n,10);let{cellSize:r,northEdge:i,southEdge:a}=E(t);for(let[t,n]of Object.entries({observerColumn:e.observer[0],observerRow:e.observer[1],observerHeight:e.observerHeight??1.7,targetHeight:e.targetHeight??0,maximumDistance:e.maximumDistance??0,curvatureCoefficient:e.curvatureCoefficient??0}))d(`getGPUTerrainViewshedParameterValues`,t,n);if(!r.every(e=>Number.isFinite(e)&&e>0))throw Error(`getGPUTerrainViewshedParameterValues grid cell size must be finite and positive`);return n.set([e.observer[0],e.observer[1],e.observerHeight??1.7,e.targetHeight??0,e.maximumDistance??0,r[0],r[1],e.curvatureCoefficient??0,i,a]),n}function P(e=.13,t=o){return(1-e)/(2*t)}var F=class{id;props;pyramidLayout;constructor(e){this.id=e.id??`terrain-viewshed`,this.props=e;let{id:t}=this;if(e.heightReference!==void 0&&e.heightReference!==`ground`&&e.heightReference!==`absolute`)throw Error(`${t} heightReference must be 'ground' or 'absolute'`);if(e.observerVerticalDatum!==void 0&&e.heightReference!==`absolute`)throw Error(`${t} observerVerticalDatum needs heightReference absolute`);n(t,e.observerVerticalDatum,r(e.elevation,e.elevationVerticalDatum));let{output:i}=e,a=h(t,e.grid);if(D(t,e.cellSizeMode),C(t,e.grid,e.cellSizeMode),x(t,e.grid),!i.visibility&&!i.visibilityTexture)throw Error(`${t} requires at least one output`);if(i.visibility&&(u(i.visibility,[`uint32`],`${t} output.visibility`),i.visibility.length!==a))throw Error(`${t} output.visibility must contain one value per pixel`);if(T(t,e.parameters,10),g(t,`output.visibilityTexture`,i.visibilityTexture,[`r32uint`,`rgba32uint`],e.grid),e.traversal!==void 0&&e.traversal!==`march`&&e.traversal!==`pyramid`)throw Error(`${t} traversal must be 'march' or 'pyramid'`);if(e.toleranceParameters&&T(t,e.toleranceParameters,4,`toleranceParameters`),e.pyramid&&e.traversal!==`pyramid`)throw Error(`${t} pyramid requires traversal 'pyramid'`);e.traversal===`pyramid`&&(this.pyramidLayout=e.pyramid?f(t,e.pyramid,e.grid):m(e.grid,{firstBlockSize:4,footprint:`bilinear`})),v(t,[i.visibility],[...w(e.elevation),e.parameters,...e.toleranceParameters?[e.toleranceParameters]:[]])}getCommandNodes(n){t(n,this.id,this.props,{"canonical elevation":4*this.props.grid.width*this.props.grid.height,"pyramid fused parameters":e(this.props.pyramid?void 0:this.pyramidLayout),pyramid:this.pyramidLayout&&!this.props.pyramid?8*this.pyramidLayout.length:0});let{id:r,props:o}=this,{output:u}=o,{width:d,height:f}=o.grid,p=o.cellSizeMode??`uniform`,m=p===`uniform`?``:k(p);_(r,n,o.elevation,[u.visibilityTexture]),c(r,n,[o.pyramid?.combined,o.parameters,u.visibility,...o.toleranceParameters?[o.toleranceParameters]:[]]);let h=d*f,g=y(n,r,o.elevation,o.grid,!0),v=[...g.nodes],b=u.visibility??i(n,`${r}-visibility`,`uint32`,h),x=g.band.validity;if(o.traversal===`pyramid`||o.toleranceParameters?v.push(...this._getSightLineNodes(n,g.band.storage.values,x,b)):v.push(s(n,{id:`${r}-viewshed`,operation:`GPUTerrainViewshed`,variant:`line-of-sight${p===`uniform`?``:`-${p}`}${o.heightReference===`absolute`?`-absolute`:``}`,bindings:[{name:`elevationValues`,view:g.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:x,type:`u32`,access:`read`},{name:`settings`,view:o.parameters,type:`f32`,access:`read`},{name:`visibilityValues`,view:b,type:`u32`,access:`read_write`}],invocationCount:h,declarations:`const WIDTH: u32 = ${d}u;
const HEIGHT: u32 = ${f}u;
const HIDDEN: u32 = ${M.hidden}u;
const VISIBLE: u32 = ${M.visible}u;
const OUT_OF_RANGE: u32 = ${M.outOfRange}u;
const NO_DATA: u32 = ${M.noData}u;
${S}${m}
${j}
${O}`,body:`let column = index % WIDTH;
  let row = index / WIDTH;
  let observer = vec2<f32>(settings[settingsOffset], settings[settingsOffset + 1u]);
  let observerHeight = settings[settingsOffset + 2u];
  let targetHeight = settings[settingsOffset + 3u];
  let maxDistance = settings[settingsOffset + 4u];
  let cellSize = ${p===`uniform`?`vec2<f32>(settings[settingsOffset + 5u], settings[settingsOffset + 6u])`:`getRayGroundCell(vec2<f32>(settings[settingsOffset + 5u], settings[settingsOffset + 6u]), settings[settingsOffset + 8u], settings[settingsOffset + 9u], 0.5 * (observer.y + f32(row)) + 0.5)`};
  let curvature = settings[settingsOffset + 7u];
  let observerInside = isFiniteValue(observer.x) && isFiniteValue(observer.y) &&
    observer.x >= 0.0 && observer.y >= 0.0 &&
    observer.x <= f32(WIDTH - 1u) && observer.y <= f32(HEIGHT - 1u);
${o.heightReference===`absolute`?``:`  let observerSample = sampleElevation(select(vec2<f32>(0.0), observer, observerInside));
`}  if (!observerInside || !isFiniteValue(observerHeight) || !isFiniteValue(targetHeight) || ${o.heightReference===`absolute`?``:`observerSample.y == 0.0 || `}!isValidPixel(column, row)) {
    visibilityValues[visibilityValuesOffset + index] = NO_DATA;
    return;
  }
  let observerElevation = ${o.heightReference===`absolute`?`observerHeight`:`observerSample.x + observerHeight`};
  let delta = vec2<f32>(f32(column), f32(row)) - observer;
  let targetDistance = length(delta * cellSize);
  if (maxDistance > 0.0 && targetDistance > maxDistance) {
    visibilityValues[visibilityValuesOffset + index] = OUT_OF_RANGE;
    return;
  }
  if (targetDistance == 0.0) {
    visibilityValues[visibilityValuesOffset + index] = VISIBLE;
    return;
  }
  let targetElevation = getElevation(column, row) + targetHeight -
    curvature * targetDistance * targetDistance;
  let targetSlope = (targetElevation - observerElevation) / targetDistance;
  let stepCount = u32(ceil(max(abs(delta.x), abs(delta.y))));
  var visible = true;
  for (var stepIndex = 1u; stepIndex < stepCount; stepIndex++) {
    let fraction = f32(stepIndex) / f32(stepCount);
    let elevationSample = sampleElevation(rayPosition(observer, delta, stepIndex, stepCount));
    // Invalid samples never block.
    if (elevationSample.y == 0.0) { continue; }
    let sampleDistance = targetDistance * fraction;
    let sampleSlope =
      (elevationSample.x - curvature * sampleDistance * sampleDistance - observerElevation) / sampleDistance;
    // A grazing (equal) sight line stays visible.
    if (sampleSlope > targetSlope) {
      visible = false;
      break;
    }
  }
  visibilityValues[visibilityValuesOffset + index] = select(HIDDEN, VISIBLE, visible);`})),u.visibilityTexture){let e=u.visibilityTexture;v.push(...l(n,()=>new a({id:`${r}-visibility-texture`,input:{id:`${r}-visibility-band`,format:`uint32`,storage:{kind:`buffer`,values:b}},output:e,channel:0}).addToGraph(n)))}return v}_getSightLineNodes(e,t,n,r){let{id:a,props:o,pyramidLayout:c}=this,{width:l,height:u}=o.grid,d=o.cellSizeMode??`uniform`,f=d===`uniform`?``:k(d),m=[],h=[{name:`elevationValues`,view:t,type:`f32`,access:`read`},{name:`elevationValidity`,view:n,type:`u32`,access:`read`}];if(c&&o.pyramid)h.push({name:`pyramid`,view:o.pyramid.combined,type:`f32`,access:`read`});else if(c){let r=i(e,`${a}-pyramid`,`float32`,2*c.length);m.push(...p(e,{id:`${a}-pyramid`,layout:c,values:t,validity:n,combined:r})),h.push({name:`pyramid`,view:r,type:`f32`,access:`read`})}return h.push({name:`settings`,view:o.parameters,type:`f32`,access:`read`}),o.toleranceParameters&&h.push({name:`toleranceBand`,view:o.toleranceParameters,type:`f32`,access:`read`}),h.push({name:`visibilityValues`,view:r,type:`u32`,access:`read_write`}),m.push(s(e,{id:`${a}-viewshed`,operation:`GPUTerrainViewshed`,variant:`${o.traversal===`pyramid`?`pyramid`:`tolerance`}${d===`uniform`?``:`-${d}`}${o.heightReference===`absolute`?`-absolute`:``}`,bindings:h,invocationCount:l*u,declarations:A({width:l,height:u,traversal:o.traversal??`march`,layout:c,clearance:!1})+f,body:`let column = index % WIDTH;
  let row = index / WIDTH;
  let observer = vec2<f32>(settings[settingsOffset], settings[settingsOffset + 1u]);
  let observerHeight = settings[settingsOffset + 2u];
  let targetHeight = settings[settingsOffset + 3u];
  let maxDistance = settings[settingsOffset + 4u];
  let cellSize = ${d===`uniform`?`vec2<f32>(settings[settingsOffset + 5u], settings[settingsOffset + 6u])`:`getRayGroundCell(vec2<f32>(settings[settingsOffset + 5u], settings[settingsOffset + 6u]), settings[settingsOffset + 8u], settings[settingsOffset + 9u], 0.5 * (observer.y + f32(row)) + 0.5)`};
  let curvature = settings[settingsOffset + 7u];
  ${o.toleranceParameters?`let toleranceValues = vec4<f32>(
    toleranceBand[toleranceBandOffset], toleranceBand[toleranceBandOffset + 1u],
    toleranceBand[toleranceBandOffset + 2u], toleranceBand[toleranceBandOffset + 3u]);`:`let toleranceValues = vec4<f32>(0.0);`}
  let observerInside = isFiniteValue(observer.x) && isFiniteValue(observer.y) &&
    observer.x >= 0.0 && observer.y >= 0.0 &&
    observer.x <= f32(WIDTH - 1u) && observer.y <= f32(HEIGHT - 1u);
${o.heightReference===`absolute`?``:`  let observerSample = sampleElevation(select(vec2<f32>(0.0), observer, observerInside));
`}  if (!observerInside || !isFiniteValue(observerHeight) || !isFiniteValue(targetHeight) || ${o.heightReference===`absolute`?``:`observerSample.y == 0.0 || `}!isValidPixel(column, row)) {
    visibilityValues[visibilityValuesOffset + index] = NO_DATA;
    return;
  }
  let result = traceSightLine(
    observer, vec2<f32>(f32(column), f32(row)), ${o.heightReference===`absolute`?`observerHeight`:`observerSample.x + observerHeight`},
    getElevation(column, row) + targetHeight, cellSize, curvature, maxDistance, toleranceValues);
  visibilityValues[visibilityValuesOffset + index] = result.code;`})),m}};export{N as i,M as n,P as r,F as t};