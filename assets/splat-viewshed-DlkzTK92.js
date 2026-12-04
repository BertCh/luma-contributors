import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-reduction-3lRYdrui.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{C as i,D as a,F as o,N as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{t as m}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as g}from"./wgsl-common-BKrfDSni.js";import{d as _,s as v,t as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{o as b,s as x}from"./gpu-splat-elevation-profile-BH-LKqGs.js";import{i as S,l as C}from"./splat-camera-BetDbJH-.js";import{i as w,n as T,r as E}from"./splat-composite-nodes-fbUvS-qP.js";import{i as D,r as O}from"./splat-scene-BBLMb_cA.js";import{a as k,c as A,i as j,u as M}from"./splat-frame-port-TZgT9z1c.js";import{s as N}from"./splat-limits-CvlJG0xx.js";import{n as ee}from"./define-run-CmSjKmXo.js";import{r as P}from"./text-fVlFSh6m.js";import{i as F,l as I,n as L,o as R,r as z}from"./graph-k_NDdRny.js";import{n as te}from"./display-DupAEhRQ.js";import{i as ne}from"./scene-B2czsKer.js";import{mn as re}from"./entry-preview-BpX85BBF.js";var B=`gpu-splat-viewshed`,V=`GPUSplatViewshed`,ie=.5,H=4,ae=4294967295,U=[`visibleCount`,`candidateOverflow`],W=[`overflow`,`candidateOverflow`,`complete`,`approximation`],oe=`
${m}
${g}
fn precedesViewshedTarget(
  recordDepth: f32, targetDepth: f32, depthBias: f32, roundingMask: u32
) -> bool {
  let gap = getSplatRounded(targetDepth - recordDepth, roundingMask);
  if (gap != depthBias) { return gap > depthBias; }
  // On a rounded tie, only a positive subtraction residual can pass the strict test.
  return getAdditionRoundingError(targetDepth, -recordDepth, gap) > 0.0;
}`,G=`
${D}
${M}
fn readCamera(word: u32) -> f32 { return camera[cameraOffset + word]; }
fn readViewshedCameraColumn(word: u32) -> vec3f {
  return vec3f(readCamera(word), readCamera(word + 1u), readCamera(word + 2u));
}
fn isFiniteViewshedPoint(point: vec3f) -> bool {
  return isSplatFinite(point.x) && isSplatFinite(point.y) && isSplatFinite(point.z);
}
`,se=8388608;function K(e={},t=B){let n=e.minimumAlpha??.00392156862745098,r=e.visibilityThreshold??ie,i=e.depthBias??0;return w(t,`minimumAlpha`,n),w(t,`visibilityThreshold`,r),f(t,`depthBias`,i),new Float32Array([n,r,i])}var ce=class{id;estimatedCommandNodeCount;spatialContext;frame;targets;output;views;boundViews;targetValidity;targetCount;targetStatus;gridBounds;parameters;literalSettings;maximumTileSplats;constructor(t){let n=r(t,[`id`,`frame`,`targets`,`targetValidity`,`targetCount`,`targetStatus`,`gridBounds`,`spatialContext`,`parameters`,`minimumAlpha`,`visibilityThreshold`,`depthBias`,`maximumTileSplats`,`output`]),i=n.id??B;this.id=i,e(i,n.frame!=null,`frame must be given`);let a=r(n.frame,[`cameraKind`,`width`,`height`,`tileSize`,`rowCount`,`cameraParameters`,`records`,`tileOffsets`,`sceneRows`,`status`]),f={...a,status:j(i,a.status)},{frame:m}=A(i,f);e(i,m.cameraKind!==`slice`,`frame.cameraKind must be 'perspective' or 'orthographic'`),this.frame=m,this.spatialContext=p(i,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`});let{targets:h,parameters:g}=n;l(h,[`float32x3`],`${i} targets`);let _=h.length;c(i,`targets.length`,_,0,se,`GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT`),this.targets=h,this.targetValidity=n.targetValidity,this.targetCount=n.targetCount;let v=k(i,`targetStatus`,n.targetStatus,W);this.targetStatus=v,this.gridBounds=n.gridBounds,this.targetCount!==void 0&&(l(this.targetCount,[`uint32`],`${i} targetCount`),s(i,`targetCount`,this.targetCount,1)),this.targetValidity!==void 0&&(l(this.targetValidity,[`uint32`],`${i} targetValidity`),s(i,`targetValidity`,this.targetValidity,_)),this.gridBounds!==void 0&&(e(i,m.cameraKind===`orthographic`,`gridBounds requires an orthographic frame`),l(this.gridBounds,[`float32`],`${i} gridBounds`),s(i,`gridBounds`,this.gridBounds,4)),this.parameters=g,g?(l(g,[`float32`],`${i} parameters`),s(i,`parameters`,g,3)):this.literalSettings=K(n,i),this.maximumTileSplats=n.maximumTileSplats??4096,c(i,`maximumTileSplats`,this.maximumTileSplats,1,N,`GPU_SPLAT_MAXIMUM_TILE_SPLATS`),e(i,n.output!=null,`output must be given`);let y=r(n.output,[`transmittance`,`targetStatus`,`occluderRows`,`occluderDepths`,`status`]);O(i,y.status,U);let b=r(y.status,U);this.output={...y,status:b};let x={};for(let[t,n,r,a,o]of[[`transmittance`,y.transmittance,`float32`,_,!1],[`targetStatus`,y.targetStatus,`uint32`,_,!1],[`occluderRows`,y.occluderRows,`uint32`,_,!0],[`occluderDepths`,y.occluderDepths,`float32`,_,!0],[`status.visibleCount`,b.visibleCount,`uint32`,1,!1],[`status.candidateOverflow`,b.candidateOverflow,`uint32`,1,!1]])o&&n===void 0||(e(i,n!=null,`output.${t} must be given`),l(n,[r],`${i} output.${t}`),s(i,`output.${t}`,n,a),x[`output.${t}`]=n);let S={targets:h,targetValidity:this.targetValidity,targetCount:this.targetCount,...Object.fromEntries(Object.entries(v).map(([e,t])=>[`targetStatus.${e}`,t])),gridBounds:this.gridBounds,parameters:g,"frame.cameraParameters":m.cameraParameters,"frame.records":m.records,"frame.tileOffsets":m.tileOffsets,"frame.sceneRows":m.sceneRows,...Object.fromEntries(Object.entries(m.status).map(([e,t])=>[`frame.status.${e}`,t]))};d(i,x,S);let C=new Map;for(let[t,n]of Object.entries(x)){let r=n.buffer.defaultBuffer?o(n.buffer.defaultBuffer):n.buffer,a=C.get(r);e(i,a===void 0,`${t} must use a different buffer from ${a}`),C.set(r,t)}this.views=[...Object.values(S),...Object.values(x)];let w=Math.max(1,Math.ceil(Math.log2(_)/8)),T=m.rowCount>0&&m.sceneRows.length>0,E=T&&m.sceneRows.length>this.maximumTileSplats,D=W.map(e=>[`targetStatus.${e}`,v[e]]);this.boundViews={targetCount:this.targetCount,...Object.fromEntries(D),"frame.status.overflow":m.status.overflow,"frame.status.precisionCullCount":m.status.precisionCullCount,"output.status.visibleCount":b.visibleCount,"output.status.candidateOverflow":b.candidateOverflow,"frame.tileOffsets":T&&(_>0||E)?m.tileOffsets:void 0,..._>0&&{targets:h,targetValidity:this.targetValidity,gridBounds:this.gridBounds,parameters:g,"frame.cameraParameters":m.cameraParameters,"frame.records":T?m.records:void 0,"frame.sceneRows":T?m.sceneRows:void 0,...x}};let M=Number(!!this.targetCount||D.some(([,e])=>e!==void 0));this.estimatedCommandNodeCount=_?5+w+Number(!g)+M+Number(m.cameraKind===`orthographic`&&!this.gridBounds):2+Number(E)+M,u(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,frame:o,targets:s,targetValidity:l,targetCount:u,parameters:d,literalSettings:f,maximumTileSplats:p,output:m}=this,g=s.length,S=g*H*Uint32Array.BYTES_PER_ELEMENT;i(e.device,r,`viewshed result scratch`,S,`reduce the target batch size`),c(r,`viewshed result scratch byteLength`,S,0,e.device.limits.maxBufferSize,`device.limits.maxBufferSize`),a(r,e,this.views),h(e,r,this.boundViews);let w=n(e,`${r}-query-positions`,`float32x2`,g),D={id:r,operation:V,frame:o,dispatch:{kind:`positions`,positions:w},maximumTileSplats:p,parameters:d,initialParameterValues:f,candidateOverflow:m.status.candidateOverflow};if(g===0)return[...T(e,E({...D,finish:``})),y(e,{id:`${r}-visible-count`,operation:V,view:m.status.visibleCount,type:`u32`,value:`0u`}),...this.getTargetLossNodes(e)];let O=o.cameraKind===`orthographic`,k=O?this.gridBounds??n(e,`${r}-grid-bounds`,`float32`,4):void 0,A=k&&!this.gridBounds?[x(e,r,o.cameraParameters,k,o.width,o.height)]:[],j=n(e,`${r}-query-data`,`float32x2`,g),M=n(e,`${r}-samples`,`uint32`,g*H),N=n(e,`${r}-visible-flags`,`uint32`,g),ee=v(e,{id:`${r}-project-targets`,operation:V,invocationCount:g,bindings:[_(`camera`,o.cameraParameters),_(`targets`,s),_(`positions`,w,`read_write`),_(`queryData`,j,`read_write`),...l?[_(`targetValidity`,l)]:[],...u?[_(`targetCount`,u)]:[],...k?[_(`gridBounds`,k)]:[]],declarations:O?G+b:G,body:`
let targetAddress = targetsOffset + 3u * index;
let positionAddress = positionsOffset + 2u * index;
let dataAddress = queryDataOffset + 2u * index;
positions[positionAddress] = -1.0;
positions[positionAddress + 1u] = -1.0;
queryData[dataAddress] = 0.0;
queryData[dataAddress + 1u] = 3.0;
${u?`if (index >= targetCount[targetCountOffset]) {
  queryData[dataAddress + 1u] = 5.0;
  return;
}`:``}
${l?`if (targetValidity[targetValidityOffset + index] == 0u) { return; }`:``}
let scenePosition = vec3f(targets[targetAddress], targets[targetAddress + 1u], targets[targetAddress + 2u]);
if (!isFiniteViewshedPoint(scenePosition)) { return; }
let cameraRotation = mat3x3f(
  readViewshedCameraColumn(0u), readViewshedCameraColumn(4u), readViewshedCameraColumn(8u)
);
let translation = readViewshedCameraColumn(12u);
let centre = getSplatCameraSpacePoint(scenePosition, cameraRotation, translation);
if (!isFiniteViewshedPoint(centre)) { return; }
queryData[dataAddress + 1u] = 2.0;
${O?`
if (readCamera(${C.hasNadirBottomElevation}u) == 1.0) {
  let bottomElevation = readCamera(${C.nadirBottomElevation}u);
  if (!isSplatFinite(bottomElevation) || scenePosition.z < bottomElevation) { return; }
} else if (centre.z > readCamera(${C.far}u)) { return; }
`:`if (centre.z > readCamera(${C.far}u)) { return; }`}
let scale = vec2f(readCamera(${C.scaleX}u), readCamera(${C.scaleY}u));
let principal = vec2f(readCamera(${C.principalPointX}u), readCamera(${C.principalPointY}u));
if (!isSplatFinite(scale.x) || !isSplatFinite(scale.y) || any(scale <= vec2f(0.0))) { return; }
${O?`
var pixel = centre.xy * scale + principal;
if (all(cameraRotation[0] == vec3f(1.0, 0.0, 0.0))
    && all(cameraRotation[1] == vec3f(0.0, -1.0, 0.0))
    && all(cameraRotation[2] == vec3f(0.0, 0.0, -1.0))
    && all(scale >= vec2f(0x1p-126f))) {
  let bounds = vec4f(gridBounds[gridBoundsOffset], gridBounds[gridBoundsOffset + 1u],
    gridBounds[gridBoundsOffset + 2u], gridBounds[gridBoundsOffset + 3u]);
  if (!isSplatInsideNadirBounds(scenePosition.xy, bounds)) { return; }
  pixel = vec2f(
    getSplatNadirPixelCoordinate(scenePosition.x, translation.x, scale.x, principal.x, ${o.width}.0),
    getSplatNadirPixelCoordinate(-scenePosition.y, translation.y, scale.y, principal.y, ${o.height}.0)
  );
}
`:`
if (centre.z < 0x1p-126f) { return; }
let pixel = vec2f(
  getSplatPerspectivePixelCoordinate(centre.x, scale.x, centre.z),
  getSplatPerspectivePixelCoordinate(centre.y, scale.y, centre.z)
) + principal;
`}
positions[positionAddress] = pixel.x;
positions[positionAddress + 1u] = pixel.y;
queryData[dataAddress] = centre.z;`}),P=!!(m.occluderRows||m.occluderDepths),F=E({...D,walk:`ordered`,includePreciseCompositing:!0,includeFirstOmittedDepth:!0,inputs:{queryData:j},outputs:{samples:M},declarations:oe,initialize:`
let targetDepth = readQueryData(index).x;
let depthBias = readParameters(2u);
var greatestDrop = vec2f(0.0);
var occluderRow = ${ae}u;
var occluderDepth = 0.0;`,visit:`
if (!precedesViewshedTarget(depth, targetDepth, depthBias, roundingMask)) {
  break;
}
${P?`if (isSplatWeightGreater(visitWeight, greatestDrop)) {
  greatestDrop = visitWeight;
  occluderRow = row;
  occluderDepth = depth;
}`:``}`,finish:`
var targetCode = u32(readQueryData(index).y);
var result = 0.0;
if (!outside) {
  result = transmittance;
  let visibilityThreshold = vec2f(readParameters(1u), 0.0);
  targetCode = select(
    1u, 0u,
    !isSplatBelowFloor(remainingTransparency, visibilityThreshold)
  );
  if (truncated && walkWouldContinue &&
      (!isFiniteValue(firstOmittedDepth) ||
        precedesViewshedTarget(firstOmittedDepth, targetDepth, depthBias, roundingMask))) {
    targetCode = 4u;
  }
}
let address = index * ${H}u;
writeSamples(address, bitcast<u32>(result));
writeSamples(address + 1u, targetCode);
writeSamples(address + 2u, occluderRow);
writeSamples(address + 3u, bitcast<u32>(occluderDepth));`}),{transmittance:I,targetStatus:L,occluderRows:R,occluderDepths:z,status:te}=m;return[...A,ee,...T(e,F),...this.getTargetLossNodes(e),v(e,{id:`${r}-publish`,operation:V,invocationCount:g,bindings:[_(`samples`,M),_(`transmittance`,I,`read_write`),_(`targetStatus`,L,`read_write`),_(`visibleFlags`,N,`read_write`),...R?[_(`occluderRows`,R,`read_write`)]:[],...z?[_(`occluderDepths`,z,`read_write`)]:[]],body:`
let address = samplesOffset + index * ${H}u;
let code = samples[address + 1u];
transmittance[transmittanceOffset + index] = bitcast<f32>(samples[address]);
targetStatus[targetStatusOffset + index] = code;
visibleFlags[visibleFlagsOffset + index] = select(0u, 1u, code == 0u);
${R?`occluderRows[occluderRowsOffset + index] = samples[address + 2u];`:``}
${z?`occluderDepths[occluderDepthsOffset + index] = bitcast<f32>(samples[address + 3u]);`:``}`}),...new t({id:`${r}-visible-count`,operation:`sum`,input:N,output:te.visibleCount}).getCommandNodes(e)]}getTargetLossNodes(e){let t={targetCount:this.targetCount,targetOverflow:this.targetStatus.overflow,targetCandidateOverflow:this.targetStatus.candidateOverflow,targetComplete:this.targetStatus.complete,targetApproximation:this.targetStatus.approximation},n=[t.targetCount&&`targetCount[targetCountOffset] > ${this.targets.length}u`,t.targetOverflow&&`targetOverflow[targetOverflowOffset] != 0u`,t.targetCandidateOverflow&&`targetCandidateOverflow[targetCandidateOverflowOffset] != 0u`,t.targetComplete&&`targetComplete[targetCompleteOffset] == 0u`,t.targetApproximation&&`targetApproximation[targetApproximationOffset] != 0u`].filter(Boolean);return n.length===0?[]:[v(e,{id:`${this.id}-target-loss`,operation:V,invocationCount:1,bindings:[...Object.entries(t).flatMap(([e,t])=>t?[_(e,t)]:[]),_(`candidateOverflow`,this.output.status.candidateOverflow,`read_write`)],body:`if (${n.join(` || `)}) { candidateOverflow[candidateOverflowOffset] = 1u; }`})]}},le=2,ue=32,de=64,q=25*Math.PI/180,J={width:192,height:108},fe=2048,Y=Math.tan(de*Math.PI/360),pe=Y*J.width/J.height,X=Math.atan2(pe,Math.cos(q)-Y*Math.sin(q))*180/Math.PI,me={submission:0,visible:1,inFrame:2,truncated:3,frameOverflow:4,candidateOverflow:5,pairCount:6,precisionCullCount:7,largestTile:8};function he(e,t){let n=ne(e),r=R(n,54),i=F(r.width/r.height,96),a=new Float32Array(i.width*i.height),o=r.height*r.cellSize/i.height,s=r.width*r.cellSize;for(let e=0;e<i.height;e++){let t=r.northEdge-(e+.5)*o;for(let o=0;o<i.width;o++){let c=r.westEdge+(o+.5)*s/i.width;a[e*i.width+o]=n.getGroundElevation(c,t)}}let c=r.width*r.height,l=new Float32Array(c*3);for(let e=0;e<r.height;e++)for(let t=0;t<r.width;t++){let i=e*r.width+t,a=r.westEdge+(t+.5)*r.cellSize,o=r.northEdge-(e+.5)*r.cellSize,s=n.getGroundElevation(a,o);l.set([a,o,s+le],i*3)}let u=s/t.width,d=r.height*r.cellSize/t.height;return{data:n,grid:r,relief:a,reliefSize:i,reliefCellSize:o,targets:l,station:[(n.station[0]-r.westEdge)/u,t.height-(r.northEdge-n.station[1])/d],metresPerWorldX:u,metresPerWorldY:d,bearing:115,targetCount:c}}function Z(e,t,n,r=1){let{station:i,metresPerWorldX:a,metresPerWorldY:o}=e,s=n*Math.PI/180,c=Math.sin(s)/a,l=Math.cos(s)/o,u=c===0?1/0:((c>0?t.width:0)-i[0])/c,d=l===0?1/0:((l>0?t.height:0)-i[1])/l,f=r*Math.min(u,d);return[i[0]+c*f,i[1]+l*f]}function ge(e,t){let n=e.station,r=t*Math.PI/180,i=Math.cos(q);return S({...J,eye:n,target:[n[0]+i*Math.sin(r),n[1]+i*Math.cos(r),n[2]-Math.sin(q)],verticalFieldOfViewDegrees:de,near:ue,far:5*Math.max(e.extent.halfEast,e.extent.halfNorth)})}function _e(e,t,n,r,i){let a=me,o=t.tileOffsets.length-1,s=e.allocate(`viewshed-readout`,`uint32`,Object.keys(a).length);return te(e,{id:`viewshed-readout-snapshot`,count:1,bindings:{submission:{buffer:i,type:`u32`,access:`read`},classifications:{buffer:n,type:`u32`,access:`read`},visibleCount:{buffer:r.visibleCount,type:`u32`,access:`read`},frameOverflow:{buffer:t.status.overflow,type:`u32`,access:`read`},candidateOverflow:{buffer:r.candidateOverflow,type:`u32`,access:`read`},precisionCullCount:{buffer:t.status.precisionCullCount,type:`u32`,access:`read`},tileOffsets:{buffer:t.tileOffsets,type:`u32`,access:`read`},readout:{buffer:s,type:`u32`,access:`read_write`}},body:`
var inFrame = 0u;
var truncated = 0u;
for (var targetRow = 0u; targetRow < ${n.length}u; targetRow++) {
  let code = classifications[classificationsOffset + targetRow];
  let isTruncated = code == 4u;
  let isInFrame = code == 0u ||
    code == 1u || isTruncated;
  inFrame += u32(isInFrame);
  truncated += u32(isTruncated);
}
var largestTile = 0u;
var pairCount = tileOffsets[tileOffsetsOffset];
for (var tile = 0u; tile < ${o}u; tile++) {
  let end = tileOffsets[tileOffsetsOffset + tile + 1u];
  largestTile = max(largestTile, end - pairCount);
  pairCount = end;
}
readout[readoutOffset + ${a.submission}u] = submission[submissionOffset];
readout[readoutOffset + ${a.visible}u] = visibleCount[visibleCountOffset];
readout[readoutOffset + ${a.inFrame}u] = inFrame;
readout[readoutOffset + ${a.truncated}u] = truncated;
readout[readoutOffset + ${a.frameOverflow}u] = frameOverflow[frameOverflowOffset];
readout[readoutOffset + ${a.candidateOverflow}u] = candidateOverflow[candidateOverflowOffset];
readout[readoutOffset + ${a.pairCount}u] = pairCount;
readout[readoutOffset + ${a.precisionCullCount}u] = precisionCullCount[precisionCullCountOffset];
readout[readoutOffset + ${a.largestTile}u] = largestTile;`}),s}var Q=[.2,.76,.59],ve=[.55,.27,.47],ye=[.44,.49,.55],$=[.94,.59,.19],be=[[...Q,.66],[...ve,.6],[...ye,0],[.38,.38,.38,.4],[...$,.8],[.38,.38,.38,.4]],xe=ee({parameters:re,caption:`Synthetic mountain survey. Aim the summit camera at targets 2 m above ground. The lines show the widest extent of the view on the map. Untinted relief is outside the frame. The 32 m near clip excludes the mast below the station. The visible share counts only targets in the frame. A provisional share means some occluders may be missing.`,createInputs:({aspect:e,world:t})=>he(e,t),build(e,t){let{data:n,targetCount:r}=t,{scene:i}=I(e,n),a=L(e,{id:`observer`,scene:i,cameraKind:`perspective`,tileSize:16,pairsPerRow:4,...J});a.writeSettings({lowPassVariance:0});let o=e.upload(`viewshed-targets`,`float32x3`,t.targets),s=e.upload(`ground-relief`,`float32`,t.relief),c=e.upload(`viewshed-settings`,`float32`,K()),l=e.allocate(`transmittance`,`float32`,r),u=e.allocate(`target-status`,`uint32`,r),d=z(e,`viewshed`,[`visibleCount`,`candidateOverflow`]),f=e.allocate(`viewshed-submission`,`uint32`,1),p={tag:0,bearing:-1,visibilityThreshold:0,depthBias:0};return e.graph.add(new ce({frame:a.port,targets:o.view,parameters:c.view,maximumTileSplats:fe,output:{transmittance:l.view,targetStatus:u.view,status:d.views}})),{outputs:{relief:s,targetStatus:u,readout:_e(e,a,u,d.buffers,f),submitted:p},update:({visibilityThreshold:e,depthBias:r})=>{a.writeCamera(ge(n,t.bearing)),c.write(K({visibilityThreshold:e,depthBias:r})),p.tag=p.tag+1>>>0,p.bearing=t.bearing,p.visibilityThreshold=e,p.depthBias=r,f.write(Uint32Array.of(p.tag))}}},interaction:{kind:`aim`,hint:`aim the camera`,rest:({inputs:e,world:t,toUnit:n})=>n(Z(e,t,115,.5)),resolve(e,{inputs:t,outputs:n,peek:r,values:i,world:a,pixelSize:o}){let{bearing:s,station:c,metresPerWorldX:l,metresPerWorldY:u}=t,d=e.x-c[0],f=e.y-c[1],p=Math.atan2(d*l,f*u),m=Math.hypot(d,f)>4*o?(Math.round(p*180/Math.PI)+360)%360:s;t.bearing=m;let{submitted:h}=n,g=r(n.readout),_=me,v=g?.[_.submission]===h.tag&&h.bearing===m&&h.visibilityThreshold===i.visibilityThreshold&&h.depthBias===i.depthBias?g:null,y=`Awaiting visibility`,b=``,x=``;if(v){let e=v[_.inFrame];y=e?`${(100*v[_.visible]/e).toFixed(0)}% visible`:`No targets in view`,(v[_.frameOverflow]||v[_.precisionCullCount]||v[_.candidateOverflow])&&(b=` (provisional)`,v[_.frameOverflow]&&(x+=` · frame pair overflow`),v[_.precisionCullCount]&&(x+=` · projection precision loss`),x||=` · tile overflow`)}return{rerun:m!==s,glyphs:[{shape:`line`,from:c,to:Z(t,a,m-X)},{shape:`line`,from:c,to:Z(t,a,m+X)},{shape:`dot`,at:c}],focus:v?.[_.truncated]??0,readout:`${m}° · ${y}${b}${x}`}}},draw:({inputs:{grid:e,reliefSize:t,reliefCellSize:n},outputs:r,interaction:i})=>[{layer:`raster`,values:r.relief,columns:t.width,rows:t.height,range:[0,250],context:!0,alpha:1,smoothing:!0,hillshade:.88,elevation:1.5/n},{layer:`raster`,values:r.targetStatus,columns:e.width,rows:e.height,categories:be,range:[0,5]},{layer:`text`,...P({entries:[{label:`Visible`,swatch:Q},{label:`Occluded`,swatch:ve},{label:`Outside view`,swatch:ye},...i.focus?[{label:`Truncated`,swatch:$}]:[]]})}]});export{xe as default};