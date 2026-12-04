import{R as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-raster-DyQ7IG51.js";import{D as o,I as s,N as c,_ as l,g as u,h as d,i as f,j as p,v as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./prepared-recipe-BXtVhXfU.js";import{t as v}from"./recipe-builder-1vyvzFhJ.js";import{c as y}from"./raster-band-utils-CSuUYOxG.js";import{t as ee}from"./gpu-terrain-height-above-drainage-C5qnT6W_.js";import{i as te}from"./terrain-flow-tracing-Cf_CPa6a.js";import{r as b}from"./terrain-binding-preflight-BtK0W7sy.js";import{a as x,n as S}from"./raster-grid-metadata-DO6MhI3g.js";import{t as C}from"./gpu-raster-connected-components-B1uxVTd-.js";import{d as w,s as T,t as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as D,s as O}from"./wgsl-common-BKrfDSni.js";import{i as k,n as A,r as j}from"./gpu-terrain-flow-C8mRtIt-.js";import{n as M,t as N}from"./gpu-terrain-watersheds-ysfRlNSK.js";import{t as ne}from"./band-calibration-encoding-Bs9iw7RE.js";import{t as P}from"./static-inundation-elevation-BCSr6Lky.js";import{t as F}from"./raster-band-CkYV6eRc.js";import{t as I}from"./gpu-raster-grid-Czdi1kaA.js";import{n as L}from"./define-run-CmSjKmXo.js";import{a as R}from"./pointer-overlay-BrluZLp7.js";import{ht as z}from"./entry-preview-BpX85BBF.js";var B=`GPUTerrainStaticInundation`;function V(e){return`
${O}
${D}
fn isUsableStage(stage: f32) -> bool {
  return isFiniteValue(stage)${e===`hand`?` && stage >= 0.0`:``};
}

${re}`}var H=`
const CLASSIFICATION_WORDS = 2u;
const KNOWN = 1u;
const BELOW_STAGE = 2u;
const DEPTH_OVERFLOW = 4u;`,re=`
${H}
const MAXIMUM_DEPTH: f32 = 3.402823466e38;
struct StageCell {
  depth: f32,
  flags: u32,
}

fn classifyStageCell(stage: f32, referenceHeight: f32, observed: bool, blocked: bool) -> StageCell {
  if (!isUsableStage(stage) || !observed || !isFiniteValue(referenceHeight)) {
    return StageCell(0.0, 0u);
  }
  if (blocked || referenceHeight >= stage) { return StageCell(0.0, KNOWN); }

  // A positive difference can exceed MAXIMUM_DEPTH only across zero. If the larger
  // magnitude exceeds half the limit, MAXIMUM_DEPTH - larger is exact (Sterbenz).
  if (stage > 0.0 && referenceHeight < 0.0) {
    let larger = max(stage, -referenceHeight);
    let smaller = min(stage, -referenceHeight);
    if (larger > MAXIMUM_DEPTH * 0.5) {
      let remaining = bitcast<u32>(MAXIMUM_DEPTH - larger) & 0x7fffffffu;
      if (bitcast<u32>(smaller) > remaining) {
        return StageCell(0.0, KNOWN | BELOW_STAGE | DEPTH_OVERFLOW);
      }
    }
  }
  return StageCell(stage - referenceHeight, KNOWN | BELOW_STAGE);
}`;function U(e,{id:t,mode:n,parameters:r,output:i},a){let{converged:o,complete:s,iterationLimitReached:c}=i.status,l=n===`connected-stage`;return T(e,{id:`${t}-status`,operation:B,variant:`${n}-status`,invocationCount:1,bindings:[w(`stageParameters`,r),w(`converged`,o),w(`complete`,s,`read_write`),...a?[w(`elevationComplete`,a)]:[],...l?[w(`iterationLimitReached`,c,`read_write`)]:[]],declarations:V(n),body:`
  let finished = converged[convergedOffset] != 0u;
  let elevationUsable = ${a?`elevationComplete[elevationCompleteOffset] != 0u`:`true`};
  complete[completeOffset] = select(0u, 1u,
    finished && elevationUsable && isUsableStage(stageParameters[stageParametersOffset]));
  ${l?`iterationLimitReached[iterationLimitReachedOffset] = select(1u, 0u, finished);`:``}`})}function W({output:e}){return[w(`wetExtent`,e.wetExtent,`read_write`),w(`inundationDepth`,e.depth,`read_write`),w(`cellValidity`,e.validity,`read_write`),w(`complete`,e.status.complete,`atomic`)]}var G=`
  let depthOverflow = wet && (flags & DEPTH_OVERFLOW) != 0u;
  let usable = known && !depthOverflow;
  if (depthOverflow) { atomicStore(&complete[completeOffset], 0u); }
  wetExtent[wetExtentOffset + index] = select(0u, 1u, wet);
  inundationDepth[inundationDepthOffset + index] = select(
    getQuietNaN(), select(0.0, potentialDepth, wet), usable
  );
  cellValidity[cellValidityOffset + index] = select(0u, 1u, usable);`;function ie(e,t,r){let{id:i,grid:a,barrierMask:o,sourceMask:s,parameters:c,output:l}=t,{width:u,height:d}=a,p=u*d,m=`${i}-internal`,h=n(e,`${m}-classification`,`uint32`,2*p),g=n(e,`${m}-foreground`,`uint32`,p),_=n(e,`${m}-labels`,`uint32`,p),v=n(e,`${m}-label-validity`,`uint32`,p),y=n(e,`${m}-source-roots`,`uint32`,p),ee=T(e,{id:`${i}-threshold`,operation:B,variant:`connected-stage-threshold`,invocationCount:p,bindings:[w(`stageParameters`,c),w(`elevation`,r.band.storage.values),w(`elevationValidity`,r.band.validity),...o?[w(`barrierMask`,o)]:[],w(`classification`,h,`read_write`),w(`foreground`,g,`read_write`)],declarations:V(t.mode),body:`
  let cell = classifyStageCell(stageParameters[stageParametersOffset],
    elevation[elevationOffset + index], elevationValidity[elevationValidityOffset + index] != 0u,
    ${o?`barrierMask[barrierMaskOffset + index] != 0u`:`false`});
  let base = classificationOffset + CLASSIFICATION_WORDS * index;
  classification[base] = bitcast<u32>(cell.depth);
  classification[base + 1u] = cell.flags;
  foreground[foregroundOffset + index] = select(0u, 1u, (cell.flags & BELOW_STAGE) != 0u);`}),te=new C({id:`${m}-components`,width:u,height:d,input:{id:`foreground`,format:`uint32`,storage:{kind:`buffer`,values:g}},output:_,outputValidity:v,converged:l.status.converged,iterationCount:l.status.iterationCount,connectivity:t.connectivity,maximumIterations:t.maximumIterations}),b=f(e,()=>te.addToGraph(e)),x=E(e,{id:`${i}-clear-source-roots`,operation:B,view:y,type:`u32`,value:`0u`}),S=T(e,{id:`${i}-mark-source-roots`,operation:B,variant:`mark-source-roots`,invocationCount:p,bindings:[w(`sourceMask`,s),w(`labels`,_),w(`sourceRoots`,y,`atomic`)],body:`
  if (sourceMask[sourceMaskOffset + index] == 0u) { return; }
  let label = labels[labelsOffset + index];
  let root = select(index, max(label, 1u) - 1u, label != 0u);
  atomicStore(&sourceRoots[sourceRootsOffset + root], 1u);`}),D=T(e,{id:`${i}-publish`,operation:B,variant:`connected-stage-publish`,invocationCount:p,bindings:[w(`classification`,h),w(`labels`,_),w(`sourceRoots`,y),w(`converged`,l.status.converged),...W(t)],declarations:`${O}\n${H}`,body:`
  let base = classificationOffset + CLASSIFICATION_WORDS * index;
  let potentialDepth = bitcast<f32>(classification[base]);
  let flags = classification[base + 1u];
  let label = labels[labelsOffset + index];
  let finished = converged[convergedOffset] != 0u;
  let root = select(index, max(label, 1u) - 1u, finished && label != 0u);
  let eligible = (flags & BELOW_STAGE) != 0u;
  let wet = eligible && sourceRoots[sourceRootsOffset + root] != 0u && (!finished || label != 0u);
  let known = (flags & KNOWN) != 0u && (!eligible || finished || wet);
  ${G}`});return[ee,...b,x,S,U(e,t,r.complete),D]}function ae(e,t,n,r){let{id:i,grid:a,parameters:o,barrierMask:s}=t;return[U(e,t,r),T(e,{id:`${i}-publish`,operation:B,variant:`hand-publish`,invocationCount:a.width*a.height,bindings:[w(`stageParameters`,o),w(`heightAboveDrainage`,n),...s?[w(`barrierMask`,s)]:[],...W(t)],declarations:V(t.mode),body:`
  let cell = classifyStageCell(stageParameters[stageParametersOffset],
    heightAboveDrainage[heightAboveDrainageOffset + index], true,
    ${s?`barrierMask[barrierMaskOffset + index] != 0u`:`false`});
  let potentialDepth = cell.depth;
  let flags = cell.flags;
  let known = (flags & KNOWN) != 0u;
  let wet = (flags & BELOW_STAGE) != 0u;
  ${G}`})]}var K=class{props;elevation;id;estimatedCommandNodeCount;constructor(e,t){this.props=e,this.elevation=t,this.id=e.id,this.estimatedCommandNodeCount=e.mode===`connected-stage`?7+3*e.maximumIterations:2,m(e.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{props:t,elevation:n}=this,{grid:r,output:i,parameters:a,barrierMask:o}=t,s={parameters:a,barrierMask:o,elevationComplete:n.complete,wetExtent:i.wetExtent,depth:i.depth,validity:i.validity,complete:i.status.complete,converged:i.status.converged};return t.mode===`connected-stage`?(b(e,this.id,{...s,elevation:n.band.storage.values,elevationValidity:n.band.validity,sourceMask:t.sourceMask,iterationCount:i.status.iterationCount,iterationLimitReached:i.status.iterationLimitReached},{"classification scratch":r.width*r.height*2*4}),ie(e,t,n)):(b(e,this.id,{...s,heightAboveDrainage:t.heightAboveDrainage}),ae(e,t,t.heightAboveDrainage,n.complete))}},q=`GPUTerrainStaticInundation`;function oe(e,t,r){let{id:i,grid:a,elevation:o,flowDirections:s,streams:c,heightAboveDrainage:l}=r,u=a.width*a.height,d=n(e,`${i}-internal-d8-directions`,`uint32`,u),f=n(e,`${i}-internal-d8-terminals`,`uint32`,u);t.addGlue(`d8-drainage-directions`,T(e,{id:`${i}-d8-drainage-directions`,operation:q,variant:`d8-drainage-directions`,invocationCount:u,bindings:[w(`elevation`,o.storage.values),w(`elevationValidity`,o.validity),w(`flowDirections`,s),w(`streams`,c),w(`directions`,d,`read_write`)],declarations:D,body:`
  let stream = streams[streamsOffset + index];
  var direction = flowDirections[flowDirectionsOffset + index];
  if (direction == ${A}u ||
      elevationValidity[elevationValidityOffset + index] == 0u ||
      !isFiniteValue(elevation[elevationOffset + index])) {
    direction = ${A}u;
  } else if (stream == ${j}u) {
    direction = ${k}u;
  } else if (stream != 0u) {
    direction = 0u;
  }
  directions[directionsOffset + index] = direction;`})),t.add(new N({id:`${i}-internal-watersheds`,grid:a,flowDirections:d,directionEncoding:r.directionEncoding,maximumIterations:r.maximumIterations,output:{labels:f,status:r.status}})),t.addGlue(`d8-height-above-drainage`,T(e,{id:`${i}-d8-height-above-drainage`,operation:q,variant:`d8-height-above-drainage`,invocationCount:u,bindings:[w(`elevation`,o.storage.values),w(`streams`,c),w(`terminals`,f),w(`heightAboveDrainage`,l,`read_write`)],declarations:O,body:`
  let terminal = terminals[terminalsOffset + index];
  var height = getQuietNaN();
  if (terminal < ${M}u && streams[streamsOffset + terminal] != 0u) {
    height = elevation[elevationOffset + index] - elevation[elevationOffset + terminal];
  }
  heightAboveDrainage[heightAboveDrainageOffset + index] = height;`}));let p=r.maximumIterations??32;return 8+p*(r.maximumIterations===void 0?1:2)+Math.ceil(p/4)}var se=`terrain-static-inundation`;function ce(e,n=se){let{mode:r,stage:i}=e;return t(n,r===`connected-stage`||r===`hand`,`mode must be 'connected-stage' or 'hand'`),g(n,`stage`,i,r===`hand`?0:-1/0),new Float32Array([i])}function J(e,t,n,r,i){p(n,[r],`${e} ${t}`),c(e,t,n,i)}function le(e,t){return _(e,ue(e,t),fe)}function Y(e,t,n){for(let[r,i]of Object.entries(n))(d(i)||u(i))&&o(`${t} ${r}`,e,[i])}function ue(e,n){let{mode:a}=n,o=r(n,[`id`,`grid`,`elevation`,`parameters`,`barrierMask`,`output`]),s=o.id??`terrain-static-inundation`;t(s,a===`connected-stage`||a===`hand`,`mode must be 'connected-stage' or 'hand'`),t(s,Array.isArray(o.grid?.affine),`grid must provide six affine coefficients`);let c=S(o.grid);t(s,o.elevation?.storage!=null,`elevation must provide a raster band with storage`);let l=y(o.elevation);l.storage.kind===`texture`&&t(s,l.storage.view?.texture.graph===e,`elevation.storage.view must belong to the target graph`),t(s,o.output!=null,`output must provide wetExtent, depth, validity and status`);let u=r(o.output,[`wetExtent`,`depth`,`validity`,`status`]);t(s,u.status!=null,`output.status must provide complete and three iteration views`);let d=i(s,u.status,[`complete`,`converged`,`iterationCount`,`iterationLimitReached`]),f=Object.freeze({...u,status:d}),{parameters:p,barrierMask:m}=o,h={id:s,grid:c,elevation:l,parameters:p,barrierMask:m,output:f};if(Y(e,s,{"elevation.storage.values":l.storage.kind===`buffer`?l.storage.values:void 0,"elevation.validity":l.validity,parameters:p,barrierMask:m,...de(f)}),a===`connected-stage`){let t=r(n,[`sourceMask`,`connectivity`,`maximumIterations`]);return Y(e,s,{sourceMask:t.sourceMask}),{...h,...t,mode:a}}let g=r(n,[`flowDirections`,`flowFractions`,`directionEncoding`,`streams`,`maximumIterations`]);return Y(e,s,{flowDirections:g.flowDirections,flowFractions:g.flowFractions,streams:g.streams}),{...h,...g,mode:a}}function X(e){return{"output.status.complete":e.complete,"output.status.converged":e.converged,"output.status.iterationCount":e.iterationCount,"output.status.iterationLimitReached":e.iterationLimitReached}}function de(e){return{"output.depth":e.depth,"output.wetExtent":e.wetExtent,"output.validity":e.validity,...X(e.status)}}function fe(i,o){let{id:c,mode:u,grid:d,elevation:f,parameters:p,barrierMask:_,output:y}=o,{complete:S,...C}=r(y.status,[`complete`,`converged`,`iterationCount`,`iterationLimitReached`]);t(c,i.device.type===`webgpu`,`graph.device.type must be webgpu`);let w=x(c,d);t(c,!!f.id,`elevation.id must be nonempty`),new a({id:c,metadata:d,bands:[{...f,id:`elevation`}]}),f.storage.kind===`texture`&&t(c,(f.storage.view.texture.usage&e.SAMPLE)!==0,`elevation.storage.view.texture.usage must include Texture.SAMPLE`),f.scale!==void 0&&g(c,`elevation.scale`,f.scale),f.offset!==void 0&&g(c,`elevation.offset`,f.offset);let T=f.format===`float32`?void 0:ne(f.format,f.scale??1,f.offset??0);T&&g(c,`elevation centered offset`,T.offset),J(c,`parameters`,p,`float32`,1),_&&J(c,`barrierMask`,_,`uint32`,w),J(c,`output.depth`,y.depth,`float32`,w),J(c,`output.wetExtent`,y.wetExtent,`uint32`,w),J(c,`output.validity`,y.validity,`uint32`,w);for(let[e,t]of Object.entries(X(y.status)))J(c,e,t,`uint32`,1);let E=de(y),D=new Set;for(let[e,n]of Object.entries(E)){let r=s(n);t(c,!D.has(r),`${e} must use a separate output buffer`),D.add(r)}let O={"elevation.storage.values":f.storage.kind===`buffer`?f.storage.values:void 0,"elevation.validity":f.validity,parameters:p,barrierMask:_},k=new v(i);if(u===`connected-stage`){let e=o.connectivity??4,n=o.maximumIterations??Math.ceil(Math.log2(w))+2;t(c,e===4||e===8,`connectivity must be 4 or 8`),l(c,`maximumIterations`,n,1,64),J(c,`sourceMask`,o.sourceMask,`uint32`,w);let r={...O,sourceMask:o.sourceMask};h(c,E,r),b(i,c,{...r,...E},{"classification scratch":w*2*4});let a=P(i,c,d,f,T);k.addGlue(`prepare-elevation`,a.nodes);let s=k.add(new K({...o,connectivity:e,maximumIterations:n},a)),u=a.nodes.length+s.estimatedCommandNodeCount;return m(c,u),{contributors:k.contributors,outputs:y,intermediates:{},status:{stages:[{stage:`connected-components`,status:C},{stage:`static-inundation-screen`,status:{complete:S}}]},estimatedCommandNodeCount:u}}let{flowDirections:A,flowFractions:j,directionEncoding:M,streams:N,maximumIterations:F}=o;t(c,!!A!=!!j,`flowDirections and flowFractions require exactly one routing input`),t(c,!j||M===void 0,`directionEncoding requires flowDirections`),te(c,M),J(c,`streams`,N,`uint32`,w),A&&J(c,`flowDirections`,A,`uint32`,w),j&&J(c,`flowFractions`,j,`float32`,w*8);let I={...O,flowDirections:A,flowFractions:j,streams:N};h(c,E,I),b(i,c,{...I,...E},{"per-cell scratch":w*4});let L=P(i,c,d,f,T);k.addGlue(`prepare-elevation`,L.nodes);let R=n(i,`${c}-internal-hand`,`float32`,w),z=A?oe(i,k,{id:c,grid:d,elevation:L.band,flowDirections:A,streams:N,maximumIterations:F,directionEncoding:M,heightAboveDrainage:R,status:C}):k.add(new ee({id:`${c}-internal-drainage`,grid:d,elevation:L.band,flowFractions:j,streams:N,maximumIterations:F,output:{heightAboveDrainage:R,status:C}})).estimatedCommandNodeCount,B=k.add(new K({...o,heightAboveDrainage:R},L)),V=L.nodes.length+z+B.estimatedCommandNodeCount;return m(c,V),{contributors:k.contributors,outputs:y,intermediates:{heightAboveDrainage:R},status:{stages:[{stage:`height-above-drainage`,status:C},{stage:`static-inundation-screen`,status:{complete:S}}]},estimatedCommandNodeCount:V}}var Z=7,Q=5,$=35,pe=-99,me=L({parameters:z,rebuildOn:[`connectivity`],buildCache:2,caption:`An original levee basin. Eight neighbors let water cross the diagonal at the missing cell.`,createInputs(){let e=Float32Array.of(1,1,9,0,9,9,9,1,1,9,9,9,9,0,9,1,1,1,9,9,1,9,0,2,pe,NaN,9,3,9,0,0,9,9,9,1),t=new Uint32Array($).fill(1);t[8]=0;let n=new Uint32Array($);n[1]=1,n[13]=1;let r=new Uint32Array($);return r[16]=1,{elevation:e,observed:t,sources:n,barriers:r}},build(e,t,n){let r=I({width:Z,height:Q,cellSize:[2,3]}),i=e.upload(`elevation`,`float32`,t.elevation),a=e.upload(`observed`,`uint32`,t.observed),o=e.upload(`sources`,`uint32`,t.sources),s=e.upload(`barriers`,`uint32`,t.barriers),c=e.allocate(`stage`,`float32`,1),l=e.allocate(`wet-extent`,`uint32`,$),u=e.allocate(`depth`,`float32`,$);return le(e.graph,{mode:`connected-stage`,grid:r,elevation:F(i.view,r,{validity:a.view,noDataValue:pe,scale:.5,offset:2}),parameters:c.view,barrierMask:s.view,sourceMask:o.view,connectivity:n.connectivity===1?8:4,output:{wetExtent:l.view,depth:u.view,validity:e.allocate(`validity`,`uint32`,$).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit`,`uint32`,1).view}}}),{outputs:{elevation:i,wetExtent:l,depth:u},update:e=>c.write(ce({mode:`connected-stage`,stage:e.stage}))}},interaction:R(z,{kind:`level`,hint:`raise the water`,y:`stage`,decorate:(e,t,{world:n})=>({glyphs:[{shape:`line`,from:[0,t.y],to:[n.width,t.y],dashed:!0}],readout:`stage ${e.stage.toFixed(2)} m`})}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.elevation,columns:Z,rows:Q,ramp:`grey`,range:[0,9]},{layer:`raster`,values:e.wetExtent,columns:Z,rows:Q,categories:[[0,0,0,0],[.1,.48,.9,.65]]},{layer:`raster`,values:e.depth,columns:Z,rows:Q,ramp:`sequential`,range:[0,5],fade:!0}]});export{me as default};