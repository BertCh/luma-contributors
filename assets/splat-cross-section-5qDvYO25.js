import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{d as r,s as i,x as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as o,D as s,N as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as p,n as m,r as h}from"./splat-composite-nodes-fbUvS-qP.js";import{i as g}from"./splat-frame-port-TZgT9z1c.js";import{i as _}from"./splat-limits-CvlJG0xx.js";import{n as v,r as y,t as b}from"./splat-scene-BBLMb_cA.js";import{t as x}from"./splat-weighted-sum-wgsl-C3sv_Iuv.js";import{o as S}from"./splat-camera-BetDbJH-.js";import{n as C}from"./define-run-CmSjKmXo.js";import{r as w}from"./text-fVlFSh6m.js";import{c as T,i as E,n as D}from"./display-DupAEhRQ.js";import{i as O,l as k,n as A,r as j}from"./graph-k_NDdRny.js";import{i as M}from"./scene-B2czsKer.js";import{nr as N}from"./entry-preview-BpX85BBF.js";var P=`gpu-splat-cross-section`,F=`GPUSplatCrossSection`,I=`0xffffffffu`,L=[`candidateOverflow`],R=[`fieldDensity`,`occupancy`,`validity`,`colors`,`dominantFieldRows`,`dominantFieldSemanticIds`,`contributingCount`],z={fieldDensity:`float32`,occupancy:`float32`,validity:`uint32`,colors:`float32x4`,dominantFieldRows:`uint32`,dominantFieldSemanticIds:`uint32`,contributingCount:`uint32`};function B(e={}){return V(P,e)}function V(e,{minimumAlpha:t=_,minimumOpacity:n=_}){return p(e,`minimumAlpha`,t),p(e,`minimumOpacity`,n),new Float32Array([t,n])}var H=class{id;estimatedCommandNodeCount;settings;constructor(t){let r=n(t,[`id`,`frame`,`scene`,`output`,`parameters`,`maximumTileSplats`,`minimumAlpha`,`minimumOpacity`]),i=r.id??P;this.id=i,e(i,r.frame!=null,`frame must be given`);let a=n(r.frame,[`cameraKind`,`width`,`height`,`tileSize`,`rowCount`,`cameraParameters`,`records`,`tileOffsets`,`sceneRows`,`status`]);e(i,a.cameraKind===`slice`,`frame.cameraKind must be slice (use getSplatSliceCamera or getSplatVerticalSectionCamera)`);let o={...a,status:g(i,a.status)};e(i,r.output!=null,`output must be given`);let s=n(r.output,[...R,`status`]);y(i,s.status,L);let f={...s,status:n(s.status,L)};for(let t of[`fieldDensity`,`occupancy`,`validity`])e(i,f[t]!=null,`output.${t} must be given`);e(i,f.status.candidateOverflow!=null,`output.status.candidateOverflow must be given`);let p=Object.fromEntries(R.flatMap(e=>{let t=f[e];return t===void 0?[]:(l(t,[z[e]],`${i} output.${e}`),[[e,t]])})),m=r.scene&&b(r.scene);if(e(i,m!=null||!f.colors&&!f.dominantFieldSemanticIds,`scene must be given for colors or dominantFieldSemanticIds`),m){let e=v(i,m,{colors:!!f.colors,semanticIds:!!f.dominantFieldSemanticIds});c(i,`scene.positions`,{length:e},o.rowCount),d(i,{...Object.fromEntries(Object.entries(p).map(([e,t])=>[`output.${e}`,t])),"output.status.candidateOverflow":f.status.candidateOverflow},Object.fromEntries(Object.entries(m).map(([e,t])=>[`scene.${e}`,t])))}let{parameters:_,maximumTileSplats:x}=r;_&&(l(_,[`float32`],`${i} parameters`),c(i,`parameters`,_,2));let S=_?void 0:V(i,r),C=h({id:i,frame:o,parameters:_,initialParameterValues:S,maximumTileSplats:x,additionalOutputs:p,candidateOverflow:f.status.candidateOverflow,finish:``}),w=C.invocationCount;for(let[e,t]of Object.entries(p))c(i,`output.${e}`,t,w);this.settings={frame:o,output:f,parameters:_,maximumTileSplats:x,scene:m,colorValues:f.colors?m?.colors:void 0,semanticValues:f.dominantFieldSemanticIds?m?.semanticIds:void 0,initialParameterValues:S,pixelCount:w},this.estimatedCommandNodeCount=C.estimatedCommandNodeCount+1,u(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n}=this,{frame:c,output:l,parameters:u,maximumTileSplats:d,scene:p,colorValues:g,semanticValues:_,initialParameterValues:v,pixelCount:y}=this.settings,{fieldDensity:b,occupancy:S,validity:C,colors:w,dominantFieldRows:T,dominantFieldSemanticIds:E,contributingCount:D}=l,O=!!(T||E),k=D?2:1,A=1+Number(!!D)+Number(O),j=c.rowCount>0&&c.sceneRows.length>0,M=j?_:void 0;s(n,e,[...Object.values(p??{}),c.cameraParameters,c.status.count,c.status.requiredCount,c.status.invalidCount,...j?[]:[c.records,c.tileOffsets,c.sceneRows]]),f(e,n,{"frame.records":j?c.records:void 0,"frame.tileOffsets":j?c.tileOffsets:void 0,"frame.sceneRows":j?c.sceneRows:void 0,"frame.status.overflow":c.status.overflow,"frame.status.precisionCullCount":c.status.precisionCullCount,"output.status.candidateOverflow":l.status.candidateOverflow,"output.fieldDensity":b,"output.occupancy":S,"output.validity":C,"output.colors":w,"output.dominantFieldRows":T,"output.dominantFieldSemanticIds":E,"output.contributingCount":D,"scene.colors":j?g:void 0,"scene.semanticIds":M,parameters:u}),o(e.device,n,`section scratch`,y*A*Uint32Array.BYTES_PER_ELEMENT,`reduce frame.width or frame.height`);let N=a(`${n}-pixel-state`,n=>t(e,n,`uint32`,y*A),`${n}-internal-pixel-state`),P=h({id:n,operation:F,frame:c,parameters:u,initialParameterValues:v,maximumTileSplats:d,walk:`unordered`,includePreciseCompositing:!0,inputs:j&&g?{colorValues:g}:void 0,outputs:{fieldDensity:b,pixelState:N,...w?{colors:w}:{}},candidateOverflow:l.status.candidateOverflow,declarations:w?x:void 0,initialize:`
var densitySum = vec2f(0.0);
${w?`
let emptyColorSum = createSplatWeightedAccumulator();
var redSum: SplatWeightedAccumulator = emptyColorSum;
var greenSum: SplatWeightedAccumulator = emptyColorSum;
var blueSum: SplatWeightedAccumulator = emptyColorSum;`:``}
${O?`var dominantRow = ${I}; var dominantValue = 0.0;`:``}
`,visit:`
addSplatCompensated(&densitySum, rawAlpha);
${w?`
if (rawAlpha > 0.0) {
  let sourceColor = readColorValues(row).rgb;
  let finite = vec3<bool>(
    isSplatFinite(sourceColor.r), isSplatFinite(sourceColor.g), isSplatFinite(sourceColor.b)
  );
  let color = select(vec3f(0.0), sourceColor, finite);
  let weightedColor = rawAlpha * color;
  redSum = addSplatWeightedValue(redSum, color.r, weightedColor.r, roundingMask);
  greenSum = addSplatWeightedValue(greenSum, color.g, weightedColor.g, roundingMask);
  blueSum = addSplatWeightedValue(blueSum, color.b, weightedColor.b, roundingMask);
}`:``}
${O?`
if (rawAlpha > 0.0 && (rawAlpha > dominantValue || (rawAlpha == dominantValue && row < dominantRow))) {
  dominantValue = rawAlpha;
  dominantRow = row;
}`:``}
`,finish:`
let valid = hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask);
let stateWord = index * ${A}u;
let totalDensity = getSplatCompensated(densitySum);
writeFieldDensity(index, select(0.0, totalDensity, valid));
// Occupancy is nonnegative. Use its spare sign bit to carry validity without growing scratch.
let packedOccupancy = select(0u, (bitcast<u32>(opacity) & 0x7fffffffu) | 0x80000000u, valid);
writePixelState(stateWord, packedOccupancy);
${D?`writePixelState(stateWord + 1u, select(0u, contributionCount, valid));`:``}
${O?`
writePixelState(stateWord + ${k}u, select(${I}, dominantRow, valid));`:``}
${w?`
var rgb = vec3f(0.0);
if (valid && totalDensity >= 0x1p-126f) {
  let red = getSplatWeightedNumerator(redSum, totalDensity, roundingMask);
  let green = getSplatWeightedNumerator(greenSum, totalDensity, roundingMask);
  let blue = getSplatWeightedNumerator(blueSum, totalDensity, roundingMask);
  let colorSum = vec3f(red.x, green.x, blue.x);
  let mean = colorSum / totalDensity;
  let redMean = roundSplatWeightedQuotient(redSum, red.x, totalDensity, mean.r);
  let greenMean = roundSplatWeightedQuotient(greenSum, green.x, totalDensity, mean.g);
  let blueMean = roundSplatWeightedQuotient(blueSum, blue.x, totalDensity, mean.b);
  rgb = vec3f(
    restoreSplatWeightedMean(redSum, redMean, red.y),
    restoreSplatWeightedMean(greenSum, greenMean, green.y),
    restoreSplatWeightedMean(blueSum, blueMean, blue.y)
  );
}
writeColors(index, vec4f(rgb, select(0.0, opacity, valid)));`:``}
`}),L=m(e,P,`${n}-internal-settings`);return L.push(i(e,{id:`${n}-publish`,operation:F,invocationCount:y,bindings:[r(`pixelState`,N),r(`occupancy`,S,`read_write`),r(`validity`,C,`read_write`),...D?[r(`contributingCount`,D,`read_write`)]:[],...T?[r(`dominantFieldRows`,T,`read_write`)]:[],...M?[r(`semanticValues`,M)]:[],...E?[r(`dominantFieldSemanticIds`,E,`read_write`)]:[]],body:`
let stateWord = pixelStateOffset + index * ${A}u;
let packedOccupancy = pixelState[stateWord];
occupancy[occupancyOffset + index] = bitcast<f32>(packedOccupancy & 0x7fffffffu);
validity[validityOffset + index] = packedOccupancy >> 31u;
${D?`contributingCount[contributingCountOffset + index] = pixelState[stateWord + 1u];`:``}
${O?`let dominantRow = pixelState[stateWord + ${k}u];`:``}
${T?`dominantFieldRows[dominantFieldRowsOffset + index] = dominantRow;`:``}
${E&&M?`
var dominantSemantic = ${I};
if (dominantRow != ${I}) {
  dominantSemantic = semanticValues[semanticValuesOffset + dominantRow];
}
dominantFieldSemanticIds[dominantFieldSemanticIdsOffset + index] = dominantSemantic;`:E?`dominantFieldSemanticIds[dominantFieldSemanticIdsOffset + index] = ${I};`:``}
`})),L}};function U(e,t){let n=e.allocate(`section-image`,`float32x4`,t.length);return D(e,{id:`section-premultiply`,count:t.length,bindings:{colors:{buffer:t,type:`f32`,access:`read`},image:{buffer:n,type:`f32`,access:`read_write`}},body:`let source = colorsOffset + 4u * index;
let destination = imageOffset + 4u * index;
let opacity = colors[source + 3u];
image[destination] = colors[source] * opacity;
image[destination + 1u] = colors[source + 1u] * opacity;
image[destination + 2u] = colors[source + 2u] * opacity;
image[destination + 3u] = opacity;`}),n}function W(e,t,n,r,i){let a=e.allocate(`section-probe`,`float32`,4+t.length);return D(e,{id:`section-probe-copy`,count:t.length,bindings:{density:{buffer:t,type:`f32`,access:`read`},camera:{buffer:n,type:`f32`,access:`read`},settings:{buffer:r,type:`f32`,access:`read`},candidateOverflow:{buffer:i,type:`u32`,access:`read`},probe:{buffer:a,type:`f32`,access:`read_write`}},body:`if (index == 0u) {
  // Eastward columns and downward rows give a north-facing normal.
  probe[probeOffset] = -camera[cameraOffset + 14u];
  probe[probeOffset + 1u] = settings[settingsOffset];
  probe[probeOffset + 2u] = settings[settingsOffset + 1u];
  probe[probeOffset + 3u] = f32(candidateOverflow[candidateOverflowOffset]);
}
probe[probeOffset + 4u + index] = density[densityOffset + index];`}),a}var G=3.5,K=550,q=600,J=2,Y=C({parameters:N,caption:`Move an east–west plane through the synthetic mountain. Field density colors saturate at 2. Switch to colors to see the scene attributes.`,createInputs({aspect:e}){let t=M(e),n=O(e),r=t.summit[0]-.625,i=r-(Math.floor(n.width/2+r/G)+.5)*G,a=t.summit[1]-.65;return{data:t,size:n,west:i,restNorth:a,north:a}},build(e,t){let{data:n,size:r,west:i}=t,a=k(e,n),o=A(e,{id:`section-frame`,scene:a.scene,cameraKind:`slice`,...r,pairsPerRow:9}),s=r.width*r.height,c=e.upload(`section-settings`,`float32`,B()),l=e.allocate(`section-density`,`float32`,s),u=e.allocate(`section-occupancy`,`float32`,s),d=e.allocate(`section-validity`,`uint32`,s),f=e.allocate(`section-colors`,`float32x4`,s),p=j(e,`section`,[`candidateOverflow`]);e.graph.add(new H({frame:o.port,scene:a.scene,parameters:c.view,maximumTileSplats:n.count,output:{fieldDensity:l.view,occupancy:u.view,validity:d.view,colors:f.view,status:p.views}}));let m=U(e,f),h=E(e,`section-density-display`,l,d);return{outputs:{image:m,density:h,probe:W(e,h,o.cameraParameters,c,p.buffers.candidateOverflow)},update(e){let{north:n}=t;o.writeCamera(S({start:[i,n],end:[i+r.width*G,n],topElevation:K,bottomElevation:K-r.height*G,pixelSize:G}).camera),c.write(B({minimumAlpha:e.minimumAlpha/255,minimumOpacity:e.minimumOpacity/255}))}}},interaction:{kind:`place`,hint:`move the section`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=t.restNorth+2*Math.round((.5-e.unitY)*q/2),s=o!==t.north;t.north=o;let{column:c,row:l,index:u}=T(t.size,i,e.x,e.y),d=t.west+(c+.5)*G,f=K-(l+.5)*G,p=a(n.probe),m=p?.[0]===Math.fround(o)&&p[1]===Math.fround(r.minimumAlpha/255)&&p[2]===Math.fround(r.minimumOpacity/255),h=m?p[4+u]:void 0,g=m&&p[3]?` (overflow)`:``,_=h===void 0?`sampling…`:Number.isFinite(h)?`fieldDensity ${h.toFixed(2)}`:`no intersection`,v=`east ${d.toFixed(0)} m · ${f.toFixed(0)} m up`;return{rerun:s,glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`north ${o.toFixed(0)} m${g} · ${_} · ${v}`}}},draw:({inputs:e,outputs:t,values:n,theme:r})=>{let i={columns:e.size.width,rows:e.size.height};return n.output===1?[{...i,layer:`image`,colors:t.image,smoothing:!0}]:[{...i,layer:`raster`,values:t.density,range:[-2,J]},{layer:`text`,...w({title:`Field density`,entries:[{label:`≥2`,swatch:r.ramp[r.ramp.length-1]}]})}]}});export{Y as default};