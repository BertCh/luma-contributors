import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,t as r}from"./splat-camera-BetDbJH-.js";import{C as i,D as a,F as o,N as s,O as c,_ as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{d as h,n as g}from"./construction-snapshot-DoJVhTks.js";import{a as _,s as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as y,f as b,l as x,n as S,r as ee,s as C}from"./splat-frame-port-TZgT9z1c.js";import{t as w}from"./gpu-reduction-3lRYdrui.js";import{t as T}from"./binary-search-wgsl-KqEjkes6.js";import{r as E}from"./scan-total-B7xJNn_n.js";import{t as D}from"./sorted-segment-offsets-CEdZBaHs.js";import{t as O}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{a as k}from"./wgsl-common-BKrfDSni.js";import{d as A,s as j,t as te}from"./wgsl-kernel-nodes-fscJqtt3.js";import"./splat-limits-CvlJG0xx.js";import{n as ne,r as re,t as M}from"./splat-scene-BBLMb_cA.js";var N=4194304,P=33554432,F=33554431,I=`GPUSplatFrame`,L={perspective:0,orthographic:1,slice:2};function R(e,t){let{id:n,frame:r,workingPairCount:i}=t,{status:a,rowCount:o,tileOffsets:s}=r,c=()=>te(e,{id:`${n}-clear-tile-offsets`,operation:I,view:s,type:`u32`,value:`0u`});if(o===0)return[H(e,t),c()];let l=h(e,`${n}-rectangles`,`uint32x3`,o),u=h(e,`${n}-row-counts`,`uint32`,o),d=h(e,`${n}-row-offsets`,`uint32`,o),f=h(e,`${n}-projection-loss-rows`,`uint32`,o),p=a.invalidCount?h(e,`${n}-invalid-rows`,`uint32`,o):void 0,m=v(e,`${n}-settings`,t.parameters??t.literalSettings),g=[...m.nodes,z(e,t,m.parameters),V(e,t,l,u,f,p),...E(e,{id:`${n}-scan`,operation:I,counts:u,offsets:d,rowCount:o,total:a.requiredCount}),...new w({id:`${n}-precision-culls`,operation:`sum`,input:f,output:a.precisionCullCount}).getCommandNodes(e),H(e,t)];return a.invalidCount&&p&&g.push(...new w({id:`${n}-invalid-count`,operation:`sum`,input:p,output:a.invalidCount}).getCommandNodes(e)),g.push(...i>0?U(e,t,l,d):[c()]),g}function z(e,{id:t,frame:n,scene:r},i){return j(e,{id:`${t}-project`,operation:I,variant:`project`,bindings:[A(`positions`,r.positions),A(`scales`,r.scales),A(`rotations`,r.rotations),A(`opacities`,r.opacities),A(`camera`,n.cameraParameters),A(`settings`,i),...r.mask?[A(`rowMask`,r.mask)]:[],{...A(`records`,n.records,`read_write`),type:`u32`}],invocationCount:n.rowCount,constants:{FRAME_CAMERA_KIND:L[n.cameraKind],FRAME_WIDTH:n.width,FRAME_HEIGHT:n.height},declarations:b,body:`let record = recordsOffset + index * 8u;
  ${B(`0u`)}
  ${r.mask?`if (rowMask[rowMaskOffset + index] == 0u) { return; }`:``}
  let positionWord = positionsOffset + index * 3u;
  let scaleWord = scalesOffset + index * 3u;
  let rotationWord = rotationsOffset + index * 4u;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let scale = vec3f(scales[scaleWord], scales[scaleWord + 1u], scales[scaleWord + 2u]);
  let rotation = vec4f(rotations[rotationWord], rotations[rotationWord + 1u], rotations[rotationWord + 2u], rotations[rotationWord + 3u]);
  let opacity = opacities[opacitiesOffset + index];
  if (!isSplatRowValid(position, scale, rotation, opacity)) {
    ${n.status.invalidCount?`records[record + 7u] = 0xbf800000u;`:``}
    return;
  }
  let lowPass = settings[settingsOffset];
  let supportSigma = settings[settingsOffset + 1u];
  if (!isSplatFinite(lowPass) || lowPass < 0.0 ||
      !isSplatFinite(supportSigma) || supportSigma <= 0.0) {
    return;
  }
  let projected = projectFrameGaussian(position, scale, rotation, opacity, lowPass, supportSigma);
  if (projected.unresolvedConic) {
    records[record + 7u] = 0x80000000u; // Negative-zero diagnostic, stored as exact bits.
    return;
  }
  if (projected.radius == 0.0) { return; }
  records[record] = bitcast<u32>(projected.mean.x);
  records[record + 1u] = bitcast<u32>(projected.mean.y);
  records[record + 2u] = bitcast<u32>(projected.depth);
  records[record + 3u] = bitcast<u32>(projected.conic.x);
  records[record + 4u] = bitcast<u32>(projected.conic.y);
  records[record + 5u] = bitcast<u32>(projected.conic.z);
  records[record + 6u] = bitcast<u32>(projected.amplitude);
  records[record + 7u] = bitcast<u32>(projected.radius);`})}function B(e){return Array.from({length:8},(t,n)=>`records[record + ${n}u] = ${e};`).join(`
  `)}function V(e,{id:t,frame:n,layout:r},i,a,o,s){return j(e,{id:`${t}-tile-count`,operation:I,variant:`tile-count`,bindings:[{...A(`records`,n.records,`read_write`),type:`u32`},A(`rectangles`,i,`read_write`),A(`rowCounts`,a,`read_write`),A(`projectionLossRows`,o,`read_write`),...s?[A(`invalidRows`,s,`read_write`)]:[]],invocationCount:n.rowCount,declarations:`override FRAME_WIDTH: u32;
override FRAME_HEIGHT: u32;
override FRAME_TILE_SIZE: u32;
override FRAME_TILE_COLUMNS: u32;
override FRAME_TILE_ROWS: u32;

${y}`,constants:{FRAME_WIDTH:n.width,FRAME_HEIGHT:n.height,FRAME_TILE_SIZE:n.tileSize,FRAME_TILE_COLUMNS:r.tileColumns,FRAME_TILE_ROWS:r.tileRows},body:`let record = recordsOffset + index * 8u;
  let radiusWord = records[record + 7u];
  let radius = bitcast<f32>(radiusWord);
  projectionLossRows[projectionLossRowsOffset + index] = select(0u, 1u, radiusWord == 0x80000000u);
  rowCounts[rowCountsOffset + index] = 0u;
  ${s?`// The projection marks input-invalid rows in the radius until this stage publishes it.
  invalidRows[invalidRowsOffset + index] = select(0u, 1u, radius < 0.0);
  if (radius < 0.0) { records[record + 7u] = 0u; }`:``}
  if (radius <= 0.0) { return; }
  let mean = vec2f(bitcast<f32>(records[record]), bitcast<f32>(records[record + 1u]));
  let lower = vec2i(getFrameClippedEndpoint(mean.x, -radius, FRAME_WIDTH),
    getFrameClippedEndpoint(mean.y, -radius, FRAME_HEIGHT));
  let upper = vec2i(getFrameClippedEndpoint(mean.x, radius, FRAME_WIDTH),
    getFrameClippedEndpoint(mean.y, radius, FRAME_HEIGHT));
  if (any(upper < vec2i(0)) || any(lower >= vec2i(i32(FRAME_WIDTH), i32(FRAME_HEIGHT)))) {
    ${B(`0u`)}
    return;
  }
  let tileSize = vec2u(FRAME_TILE_SIZE);
  let minimum = vec2u(max(lower, vec2i(0))) / tileSize;
  let maximum = min(vec2u(upper) / tileSize, vec2u(FRAME_TILE_COLUMNS - 1u, FRAME_TILE_ROWS - 1u));
  let extent = maximum - minimum + vec2u(1u);
  let rectangle = rectanglesOffset + index * 3u;
  rectangles[rectangle] = minimum.x;
  rectangles[rectangle + 1u] = minimum.y;
  rectangles[rectangle + 2u] = extent.x;
  rowCounts[rowCountsOffset + index] = extent.x * extent.y;`})}function H(e,{id:t,frame:n}){let{status:r,rowCount:i,sceneRows:a}=n,o=i===0;return j(e,{id:`${t}-status`,operation:I,variant:`status`,bindings:[A(`count`,r.count,`read_write`),A(`requiredCount`,r.requiredCount,o?`read_write`:`read`),A(`overflow`,r.overflow,`read_write`),...o?[A(`precisionCullCount`,r.precisionCullCount,`read_write`)]:[],...o&&r.invalidCount?[A(`invalidCount`,r.invalidCount,`read_write`)]:[]],invocationCount:1,declarations:o?``:`override FRAME_PAIR_CAPACITY: u32;`,constants:o?{}:{FRAME_PAIR_CAPACITY:a.length},body:o?`count[countOffset] = 0u;
  requiredCount[requiredCountOffset] = 0u;
  overflow[overflowOffset] = 0u;
  precisionCullCount[precisionCullCountOffset] = 0u;
  ${r.invalidCount?`invalidCount[invalidCountOffset] = 0u;`:``}`:`let required = requiredCount[requiredCountOffset];
  count[countOffset] = min(required, FRAME_PAIR_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, required > FRAME_PAIR_CAPACITY);`})}function U(e,{id:t,frame:n,layout:r,workingPairCount:i},a,o){let{tileCount:s,tileColumns:c}=r,l=n=>h(e,`${t}-${n}`,`uint32`,i),u=l(`tile-keys`),d=l(`depth-keys`),f=l(`pair-indices`),p=l(`source-rows`),m=j(e,{id:`${t}-expand-pairs`,operation:I,variant:`expand-pairs`,bindings:[A(`pairCount`,n.status.count),A(`rectangles`,a),A(`rowOffsets`,o),A(`records`,n.records),A(`tileKeys`,u,`read_write`),A(`depthKeys`,d,`read_write`),A(`indices`,f,`read_write`),A(`sourceRows`,p,`read_write`)],invocationCount:i,constants:{FRAME_ROWS:n.rowCount,FRAME_TILE_COLUMNS:c,FRAME_TILE_COUNT:s},declarations:`${k}
${T(`rowOffsets`)}
override FRAME_ROWS: u32;
override FRAME_TILE_COLUMNS: u32;
override FRAME_TILE_COUNT: u32;`,body:`indices[indicesOffset + index] = index;
  if (index >= pairCount[pairCountOffset]) {
    tileKeys[tileKeysOffset + index] = FRAME_TILE_COUNT;
    depthKeys[depthKeysOffset + index] = 0xffffffffu;
    sourceRows[sourceRowsOffset + index] = 0u;
    return;
  }
  // The last row starting at or before the slot owns it. Upper bound also skips
  // repeated offsets from zero-count rows that precede a nonempty row.
  let row = upperBoundRowOffsets(0u, FRAME_ROWS, index) - 1u;
  let localSlot = index - rowOffsets[rowOffsetsOffset + row];
  let rectangle = rectanglesOffset + row * 3u;
  let columns = rectangles[rectangle + 2u];
  let tileX = rectangles[rectangle] + localSlot % columns;
  let tileY = rectangles[rectangle + 1u] + localSlot / columns;
  let depth = records[recordsOffset + row * 8u + 2u];
  // Use one key for both signed zeros, so they tie numerically and retain row order.
  let isZero = (bitcast<u32>(depth) & 0x7fffffffu) == 0u;
  depthKeys[depthKeysOffset + index] = select(getOrderedKey(depth), 0x80000000u, isZero);
  tileKeys[tileKeysOffset + index] = tileY * FRAME_TILE_COLUMNS + tileX;
  sourceRows[sourceRowsOffset + index] = row;`}),g=O(e,{id:`${t}-pair-sort`,operation:I,indices:f,indicesAreIdentity:!0,keys:[{view:u,keyBits:32-Math.clz32(s)},{view:d}]});return[m,...g.nodes,j(e,{id:`${t}-publish-pairs`,operation:I,variant:`publish-pairs`,bindings:[A(`count`,n.status.count),A(`sortedIndices`,g.sortedIndices),A(`sourceRows`,p),A(`sceneRows`,n.sceneRows,`read_write`)],invocationCount:i,body:`if (index < count[countOffset]) {
    let sourceIndex = sortedIndices[sortedIndicesOffset + index];
    sceneRows[sceneRowsOffset + index] = sourceRows[sourceRowsOffset + sourceIndex];
  }`}),D(e,{id:`${t}-tile-offsets`,operation:I,segmentCount:s,sortedKeys:g.sortedPrimaryKeys,segmentOffsets:n.tileOffsets})]}var W=`gpu-splat-frame`,G=[`count`,`requiredCount`,`overflow`,`invalidCount`,`precisionCullCount`],K=16,q=8;function J(t={},n=W){let r=t.lowPassVariance??.3,i=t.supportSigma??3;return p(n,`lowPassVariance`,r,0),p(n,`supportSigma`,i),e(n,Math.fround(i)>0,`supportSigma must be positive in float32`),new Float32Array([r,i])}function Y(e,t=W){let{rowCount:n,width:r,height:i}=e;l(t,`scene rowCount`,n,0,N,`GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT`);let a=x(t,r,i,e.tileSize??16);c(t,`tile count`,a.tileCount,F,`GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT`);let o=n*a.tileCount,{pairCapacity:s=Math.min(n*Math.min(K,a.tileCount),P)}=e;l(t,`output.sceneRows.length`,s,0,P,`GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT`);let u=Math.min(s,o),d=Uint32Array.BYTES_PER_ELEMENT,f=n*8*Float32Array.BYTES_PER_ELEMENT,p=(a.tileCount+1)*d,m=s*d,h=(3+Number(!!e.invalidCount)+Number(!!e.precisionCullCount))*d,g=u*d,_=n*12,v=n*(3+Number(!!e.invalidCount))*d,y=e.callerParameters?0:2*Float32Array.BYTES_PER_ELEMENT,b=(e.precisionCullCount?0:d)+(n===0?0:4*g+_+v+y);return{layout:a,capacity:s,estimatedRequiredCount:o,limited:s<o,worstCasePairCapacity:o<=33554432?o:null,workingPairCount:u,recordsByteLength:f,tileOffsetsByteLength:p,sceneRowsByteLength:m,statusByteLength:h,estimatedOutputBytes:f+p+m+h,estimatedPeakTransientBytes:b,pairScratchColumnByteLength:g,rowRectangleScratchByteLength:_}}var ie=class{id;estimatedCommandNodeCount;spatialContext;scene;frame;capacityPlan;parameters;literalSettings;constructor(t){let n=g(t,[`id`,`scene`,`cameraKind`,`cameraParameters`,`width`,`height`,`tileSize`,`spatialContext`,`parameters`,`lowPassVariance`,`supportSigma`,`output`]);this.id=n.id??W;let{id:r}=this;e(r,!!n.scene,`scene must be given`),this.scene=M(n.scene);let i=ne(r,this.scene);this.spatialContext=m(r,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),e(r,!!n.output,`output must be given`);let a=g(n.output,[`records`,`tileOffsets`,`sceneRows`,`status`]);re(r,a.status,G);let c=g(a.status,G),l=n.tileSize??16,p={...a,status:c,cameraKind:n.cameraKind,cameraParameters:n.cameraParameters,width:n.width,height:n.height,tileSize:l,rowCount:i};this.capacityPlan=Y({rowCount:i,width:p.width,height:p.height,tileSize:l,pairCapacity:a.sceneRows?.length,invalidCount:c.invalidCount!==void 0,precisionCullCount:c.precisionCullCount!==void 0,callerParameters:n.parameters!==void 0},r),C(r,p,this.capacityPlan.layout),this.parameters=n.parameters,this.parameters===void 0?this.literalSettings=J(n,r):(u(this.parameters,[`float32`],`${r} parameters`),s(r,`parameters`,this.parameters,2));let h=this.getOutputViews(p);f(r,h,{"scene.positions":this.scene.positions,"scene.scales":this.scene.scales,"scene.rotations":this.scene.rotations,"scene.opacities":this.scene.opacities,"scene.colors":this.scene.colors,"scene.semanticIds":this.scene.semanticIds,"scene.mask":this.scene.mask,cameraParameters:n.cameraParameters,parameters:this.parameters});let _=new Map;for(let[t,n]of Object.entries(h)){if(!n)continue;let i=n.buffer.defaultBuffer?o(n.buffer.defaultBuffer):n.buffer,a=_.get(i);e(r,a===void 0,`${t} must use a separate output buffer from ${a}`),_.set(i,t)}this.estimatedCommandNodeCount=i===0?2:36+Number(this.literalSettings!==void 0)+q*(c.invalidCount?2:1)+(this.capacityPlan.workingPairCount>0?258:0),d(r,this.estimatedCommandNodeCount),this.frame=Object.freeze({...p,status:Object.freeze({...c,precisionCullCount:c.precisionCullCount??S(r,c.overflow)})})}get port(){return this.frame}getCommandNodes(e){let{id:t,frame:n,scene:r}=this,{layout:o,workingPairCount:s,pairScratchColumnByteLength:c,rowRectangleScratchByteLength:l}=this.capacityPlan;i(e.device,t,`pair scratch`,c,`reduce output.sceneRows.length`),i(e.device,t,`row rectangle scratch`,l,`reduce scene rowCount`);let u={"scene.positions":r.positions,"scene.scales":r.scales,"scene.rotations":r.rotations,"scene.opacities":r.opacities,"scene.mask":r.mask,cameraParameters:n.cameraParameters,parameters:this.parameters},{"output.records":d,"output.sceneRows":f,...p}=this.getOutputViews(),m=n.rowCount>0;return a(t,e,[r.colors,r.semanticIds,...m?[]:[...Object.values(u),d],s>0?void 0:f]),_(e,t,{...m?{...u,"output.records":d}:{},"output.sceneRows":s>0?f:void 0,...p}),R(e,{id:t,frame:n,scene:r,layout:o,parameters:this.parameters,literalSettings:this.literalSettings,workingPairCount:s})}getOutputViews({records:e,sceneRows:t,tileOffsets:n,status:r}=this.frame){return{"output.records":e,"output.tileOffsets":n,"output.sceneRows":t,"output.status.count":r.count,"output.status.requiredCount":r.requiredCount,"output.status.overflow":r.overflow,"output.status.precisionCullCount":r.precisionCullCount,"output.status.invalidCount":r.invalidCount}}};function ae(e,t=160){return{width:Math.max(1,Math.round(t*e)),height:t}}function oe(e,t,n=`scene`){let r=e.upload(`${n}-positions`,`float32x3`,t.positions),i=e.upload(`${n}-scales`,`float32x3`,t.scales),a=e.upload(`${n}-rotations`,`float32x4`,t.rotations),o=e.upload(`${n}-opacities`,`float32`,t.opacities),s=e.upload(`${n}-colors`,`float32x4`,t.colors),c=e.upload(`${n}-classes`,`uint32`,t.semanticIds);return{scene:{positions:r.view,scales:i.view,rotations:a.view,opacities:o.view,colors:s.view,semanticIds:c.view},positions:r,scales:i,rotations:a,opacities:o,colors:s,semanticIds:c}}function X(e,t,n){let r={},i={};for(let a of n)r[a]=e.allocate(`${t}-status-${a}`,`uint32`,1),i[a]=r[a].view;return{views:i,buffers:r}}function se(e,t){let{id:n,scene:i,cameraKind:a,width:o,height:s}=t,c=t.tileSize??8,l=i.positions.length,{tileCount:u}=ee(o,s,c),d=l*(t.pairsPerRow??16),f=e.allocate(`${n}-camera`,`float32`,24),p=e.upload(`${n}-settings`,`float32`,J());if(p.length!==2)throw Error(`splat run frame: unexpected frame parameter length`);let m=e.allocate(`${n}-records`,`float32`,l*8),h=e.allocate(`${n}-tile-offsets`,`uint32`,u+1),g=e.allocate(`${n}-scene-rows`,`uint32`,d),_=X(e,n,[`count`,`requiredCount`,`overflow`,`invalidCount`,`precisionCullCount`]),v=new ie({id:n,scene:i,cameraKind:a,cameraParameters:f.view,parameters:p.view,width:o,height:s,tileSize:c,output:{records:m.view,tileOffsets:h.view,sceneRows:g.view,status:_.views}});return e.graph.add(v),{port:v.port,cameraParameters:f,settings:p,records:m,tileOffsets:h,sceneRows:g,status:_.buffers,pairCapacity:d,tileSize:c,tileColumns:Math.ceil(o/c),tileRows:Math.ceil(s/c),writeCamera(e){if(e.kind!==a)throw Error(`splat run frame ${n}: camera kind is compile-time (${a})`);f.write(r(e))},writeSettings(e){p.write(J(e))}}}var Z={bearing:205,elevation:28};function Q(e){return[0,0,e.extent.top*.26]}function $(e){return e.extent.halfNorth*2.95}function ce(e,t,r=Z){let i=Q(e),a=r.distance??$(e),o=r.bearing*Math.PI/180,s=r.elevation*Math.PI/180,c=a*Math.cos(s);return n({...t,eye:[i[0]+c*Math.sin(o),i[1]+c*Math.cos(o),i[2]+a*Math.sin(s)],target:i,verticalFieldOfViewDegrees:42,near:1,far:e.extent.halfNorth*12})}function le(e,t=160){let n=2*e.extent.halfNorth/t;return{westEdge:-e.extent.halfEast,northEdge:e.extent.halfNorth,cellSize:n,width:Math.max(1,Math.round(2*e.extent.halfEast/n)),height:t}}function ue(e,n){return t(n,{topElevation:e.extent.top,bottomElevation:e.extent.bottom})}export{ue as a,$ as c,ae as i,oe as l,se as n,le as o,X as r,ce as s,Z as t,N as u};