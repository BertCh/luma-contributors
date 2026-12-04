import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,N as n,O as r,_ as i,j as a,o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as h}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{r as g,t as _}from"./gpu-pointcloud-rasterize-CFciuAqQ.js";import{t as v}from"./gpu-sort-DJW-ayr2.js";import{t as y}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as b}from"./sorted-segment-sums-CXGMYNg_.js";import{c as x,f as S,i as C,r as w,t as T}from"./wgsl-common-BKrfDSni.js";import{d as E,s as D,t as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as k}from"./binary-search-wgsl-KqEjkes6.js";import{n as A}from"./uint64-wgsl-j3I60ZlC.js";import{n as j}from"./define-run-CmSjKmXo.js";import{a as M}from"./pointer-overlay-BrluZLp7.js";import{dh as N}from"./entry-preview-BpX85BBF.js";var P=`gpu-pointcloud-plot-metrics`,F=o(128),I=2**22;function L(t){let n=P,{heightThreshold:r,percentileProbabilities:a}=t;l(n,`heightThreshold`,r),e(n,Array.isArray(a),`percentileProbabilities must be an array`),i(n,`percentileProbabilities.length`,a.length,1,32);let o=new Float32Array(1+a.length);o[0]=r;for(let e=0;e<a.length;e++){let t=a[e];l(n,`percentileProbabilities[${e}]`,t,0,1),o[e+1]=t}return o}var R=`GPUPointCloudPlotMetrics`,z=`
${A}
${T}

fn readSortedHeight(row: u32) -> f32 {
  return decodeOrderedKey(sortedHeights[sortedHeightsOffset + row]);
}

fn interpolatePercentile(first: u32, count: u32, probabilityWord: u32) -> f32 {
  let exponent = (probabilityWord >> 23u) & 0xffu;
  let significand = (probabilityWord & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  // Type 7 uses zero-based rank (count - 1) * probability. Derive the integral part from
  // the exact binary32 significand product so rounding a large rank cannot change its bracket.
  let shift = 150u - max(exponent, 1u);
  let product = multiplyUint32Wide(count - 1u, significand);
  let integral = shiftRightUint64(product, shift);
  let remainder = subtractUint64(product, shiftLeftUint64(integral, shift));
  let lower = readSortedHeight(first + integral.y);
  if (all(remainder == vec2u(0u))) { return lower; }
  let upper = readSortedHeight(first + integral.y + 1u);
  if (lower == upper) { return lower; }
  // The smaller weight must be normal on the interpolation route. A device can
  // flush a subnormal weight even if its product with a height would be normal.
  if (shift > 126u && remainder.x == 0u && remainder.y < (1u << (shift - 126u))) {
    return getNaN();
  }
  let fraction = ldexp(uint64ToFloat(remainder), -i32(shift));
  var complement = 1.0 - fraction;
  if (fraction >= 0.5) {
    // The product uses fewer than 64 bits, so a weight of at least one half
    // guarantees that 2^shift fits. Subtract before converting either word to f32.
    let denominator = shiftLeftUint64(vec2u(0u, 1u), shift);
    let complementWords = subtractUint64(denominator, remainder);
    complement = ldexp(uint64ToFloat(complementWords), -i32(shift));
  }
  // Subtracting heights with opposite signs could overflow. With the same sign the
  // difference is bounded and anchoring at the closer endpoint retains small changes.
  if (lower < 0.0 && upper > 0.0) {
    return lower * complement + upper * fraction;
  }
  if (fraction <= 0.5) { return clamp(fma(upper - lower, fraction, lower), lower, upper); }
  return clamp(fma(lower - upper, complement, upper), lower, upper);
}`;function B(e,t,n,r){let{areas:i,parameters:a,output:o}=n,s=i.length,c=a.length-1,l=E,u=r?[l(`segmentOffsets`,r.segmentOffsets),l(`sortedHeights`,r.sortedHeights)]:[];return[D(e,{id:`${t}-publish-population`,operation:R,variant:`population`,invocationCount:s,bindings:[...u,...r?[{name:`parameters`,view:a,type:`u32`,access:`read`}]:[],{name:`areas`,view:i,type:`u32`,access:`read`},l(`pointCountOut`,o.pointCount,`read_write`),l(`validityOut`,o.validity,`read_write`),l(`densityOut`,o.pointDensity,`read_write`),l(`coverOut`,o.canopyCover,`read_write`)],declarations:`
${w}
${S}
${r?`${C}
${x}
${k(`sortedHeights`)}`:``}`,body:`
  var cover = getNaN();
  ${r?`
  let first = segmentOffsets[segmentOffsetsOffset + index];
  let last = segmentOffsets[segmentOffsetsOffset + index + 1u];
  let count = last - first;
  let thresholdWord = parameters[parametersOffset];
  if (count > 0u && isFiniteValueBits(thresholdWord)) {
    let thresholdKey = getZeroNormalizedOrderedKeyFromBits(thresholdWord);
    let firstAbove = upperBoundSortedHeights(first, last, thresholdKey);
    cover = f32(last - firstAbove) / f32(count);
  }`:`let count = 0u;`}
  let areaWord = areas[areasOffset + index];
  var density = getNaN();
  // An area of at least count * 2^-127 bounds density at 2^127 before division.
  // Counts are exact f32 integers. For count == 1, encode the subnormal limit directly.
  var minimumAreaWord = 0u;
  if (count == 1u) {
    minimumAreaWord = 0x00400000u;
  } else if (count > 1u) {
    minimumAreaWord = bitcast<u32>(ldexp(f32(count) * 0.5, -126));
  }
  if (areaWord > 0u && areaWord < 0x7f800000u && areaWord >= minimumAreaWord) {
    var quotient: f32;
    if (areaWord < 0x800000u) {
      // Scale a positive subnormal area by 2^126 before dividing.
      let normalizedArea = ldexp(f32(areaWord), -23);
      quotient = ldexp(f32(count) / normalizedArea, 126);
    } else {
      quotient = f32(count) / bitcast<f32>(areaWord);
    }
    density = quotient;
  }
  pointCountOut[pointCountOutOffset + index] = count;
  validityOut[validityOutOffset + index] = u32(count > 0u);
  densityOut[densityOutOffset + index] = density;
  coverOut[coverOutOffset + index] = cover;`}),D(e,{id:`${t}-publish-percentiles`,operation:R,variant:`percentiles`,invocationCount:s*c,bindings:[...u,...r?[{name:`parameters`,view:a,type:`u32`,access:`read`}]:[],l(`percentileOut`,o.heightPercentile,`read_write`)],declarations:`
${w}
${r?`${z}
const PROBABILITY_COUNT: u32 = ${c}u;`:``}`,body:`
  ${r?`var percentile = getNaN();
  let groupRow = index / PROBABILITY_COUNT;
  let probabilityRow = index % PROBABILITY_COUNT;
  let probabilityWord = parameters[parametersOffset + 1u + probabilityRow];
  let first = segmentOffsets[segmentOffsetsOffset + groupRow];
  let count = segmentOffsets[segmentOffsetsOffset + groupRow + 1u] - first;
  if (count > 0u && (probabilityWord <= 0x3f800000u || probabilityWord == 0x80000000u)) {
    percentile = interpolatePercentile(first, count, probabilityWord);
  }
  percentileOut[percentileOutOffset + index] = percentile;`:`percentileOut[percentileOutOffset + index] = getNaN();`}`}),D(e,{id:`${t}-publish-return-ratios`,operation:R,variant:`return-ratios`,invocationCount:s*15,bindings:[...r?.returnCounts?[l(`returnCounts`,r.returnCounts),l(`segmentOffsets`,r.segmentOffsets)]:[],l(`returnRatioOut`,o.returnRatio,`read_write`)],declarations:w,body:`
  ${r?.returnCounts?`var ratio = getNaN();
  let groupRow = index / 15u;
  let count = segmentOffsets[segmentOffsetsOffset + groupRow + 1u] -
    segmentOffsets[segmentOffsetsOffset + groupRow];
  if (count > 0u) { ratio = f32(returnCounts[returnCountsOffset + index]) / f32(count); }
  returnRatioOut[returnRatioOutOffset + index] = ratio;`:`returnRatioOut[returnRatioOutOffset + index] = getNaN();`}`})]}var V=`GPUPointCloudPlotMetrics`;function H(e){let{membership:t,sourceStatus:n}=e,r=t.status,i=t.kind===`polygons`&&r?.candidateOverflow!==void 0?void 0:r?.overflow;return[[`sourceStatus.complete`,`sourceComplete`,n?.complete,`== 1u`],[`membership.status.complete`,`membershipComplete`,r?.complete,`== 1u`],[`membership.status.overflow`,`membershipOverflow`,i,`== 0u`],[`membership.status.candidateOverflow`,`membershipCandidateOverflow`,r?.candidateOverflow,`== 0u`],[`membership.status.unresolvedCount`,`membershipUnresolvedCount`,r?.unresolvedCount,`== 0u`],[`membership.status.uncertainCount`,`membershipUncertainCount`,r?.uncertainCount,`== 0u`],[`membership.status.antimeridianUncertainCount`,`antimeridianUncertainCount`,r?.antimeridianUncertainCount,`== 0u`],[`membership.status.poleUncertainCount`,`poleUncertainCount`,r?.poleUncertainCount,`== 0u`]]}function U(e,t,n,r){let i=n.areas.length,a=[];if(i>0){let i=r>0?W(e,t,n,r,a):void 0;a.push(...B(e,t,n,i))}let o=E,s=H(n);return a.push(D(e,{id:`${t}-completeness`,operation:V,variant:`completeness`,invocationCount:1,bindings:[...s.flatMap(([,e,t])=>t?[o(e,t)]:[]),o(`completeOut`,n.output.status.complete,`read_write`)],body:`completeOut[completeOutOffset] = u32(true${s.filter(([,,e])=>e!==void 0).map(([,e,,t])=>` && ${e}[${e}Offset] ${t}`).join(``)});`})),a}function W(e,t,n,r,i){let{membership:a,elevations:o,sourceRows:s,returnNumber:c,mask:l}=n,d=n.areas.length,f=`${t}-internal`,p=u(e,`${f}-height-keys`,`uint32`,r),m=u(e,`${f}-group-keys`,`uint32`,r),h=u(e,`${f}-heights-by-height`,`uint32`,r),g=u(e,`${f}-groups-by-height`,`uint32`,r),_=u(e,`${f}-sorted-groups`,`uint32`,r),w=u(e,`${f}-sorted-heights`,`uint32`,r),T=u(e,`${f}-segment-offsets`,`uint32`,d+1),k=c?u(e,`${f}-return-counts`,`uint32`,d*15):void 0;k&&i.push(O(e,{id:`${t}-clear-return-counts`,operation:V,view:k,type:`u32`,value:`0u`}));let A=E,j=a.kind===`cells`?a.cellRows:a.featurePolygonMembership;return i.push(D(e,{id:`${t}-pack-memberships`,operation:V,variant:a.kind,invocationCount:r,bindings:[A(`memberships`,j),{name:`elevations`,view:o,type:`u32`,access:`read`},...s?[A(`sourceRows`,s)]:[],...l?[A(`pointMask`,l)]:[],...c?[A(`returnNumbers`,c)]:[],...k?[A(`returnCounts`,k,`atomic`)]:[],A(`heightKeys`,p,`read_write`),A(`groupKeys`,m,`read_write`)],declarations:`
${S}
${C}
${x}
const GROUP_COUNT: u32 = ${d}u;
const SOURCE_COUNT: u32 = ${o.length}u;`,body:`
  groupKeys[groupKeysOffset + index] = GROUP_COUNT;
  heightKeys[heightKeysOffset + index] = 0u;
  ${a.kind===`cells`?`let pointRow = index;
  let groupRow = memberships[membershipsOffset + index];
  if (groupRow >= GROUP_COUNT) { return; }`:`if (memberships[membershipsOffset + index] == 0u) { return; }
  let pointRow = index / GROUP_COUNT;
  let groupRow = index % GROUP_COUNT;`}
  let sourceRow = ${s?`sourceRows[sourceRowsOffset + pointRow]`:`pointRow`};
  if (sourceRow >= SOURCE_COUNT) { return; }
  ${l?`if (pointMask[pointMaskOffset + sourceRow] == 0u) { return; }`:``}
  let elevationWord = elevations[elevationsOffset + sourceRow];
  if (!isFiniteValueBits(elevationWord)) { return; }
  groupKeys[groupKeysOffset + index] = groupRow;
  heightKeys[heightKeysOffset + index] = getZeroNormalizedOrderedKeyFromBits(elevationWord);
  ${k?`let returnClass = returnNumbers[returnNumbersOffset + sourceRow];
  if (returnClass >= 1u && returnClass <= 15u) {
    atomicAdd(&returnCounts[returnCountsOffset + groupRow * 15u + returnClass - 1u], 1u);
  }`:``}`})),i.push(...new v({id:`${f}-sort-height`,keys:p,values:m,outputKeys:h,outputValues:g}).getCommandNodes(e)),i.push(...new v({id:`${f}-sort-group`,keys:g,values:h,outputKeys:_,outputValues:w,keyBits:b(d)}).getCommandNodes(e)),i.push(y(e,{id:`${t}-segment-offsets`,operation:V,segmentCount:d,sortedKeys:_,segmentOffsets:T})),{segmentOffsets:T,sortedHeights:w,returnCounts:k}}var G=[`complete`,`overflow`,`candidateOverflow`,`unresolvedCount`,`uncertainCount`,`antimeridianUncertainCount`,`poleUncertainCount`],K=[[`pointCount`,`uint32`],[`validity`,`uint32`],[`canopyCover`,`float32`],[`pointDensity`,`float32`],[`heightPercentile`,`float32`],[`returnRatio`,`float32`]],q=class{id;estimatedCommandNodeCount;props;membershipCount;constructor(t){let o=d(t,[`id`,`membership`,`elevations`,`sourceRows`,`sourceStatus`,`mask`,`returnNumber`,`areas`,`parameters`,`output`]),l=o.id??`gpu-pointcloud-plot-metrics`;this.id=l;let u={id:l,contributor:`GPUPointCloudPlotMetrics`};e(l,o.membership!=null&&typeof o.membership==`object`,`membership.kind must be 'cells' or 'polygons'`);let p=d(o.membership,[`kind`,`status`]);e(l,p.status===void 0||p.status!==null&&typeof p.status==`object`,`membership.status must be a record`);let h=p.status&&d(p.status,G);e(l,p.kind===`cells`||p.kind===`polygons`,`membership.kind must be 'cells' or 'polygons'`);let _;if(p.kind===`cells`){e(l,h?.uncertainCount===void 0,`membership.status.uncertainCount is supported only for the polygon join legacy status`);for(let t of[`antimeridianUncertainCount`,`poleUncertainCount`])e(l,h?.[t]===void 0,`membership.status.${t} is supported only for polygon membership`);let{grid:t,cellRows:n}=d(o.membership,[`grid`,`cellRows`]);e(l,typeof t==`object`&&!!t,`grid must be provided for cell membership`);let r=d(t,[`width`,`height`,`affine`,`pixelInterpretation`]),i=Array.isArray(r.affine)?Object.freeze([...r.affine]):r.affine,a=Object.freeze({...r,affine:i});g(l,a),_=Object.freeze({kind:`cells`,grid:a,cellRows:n,status:h})}else{let{featurePolygonMembership:e}=d(o.membership,[`featurePolygonMembership`]);_=Object.freeze({kind:`polygons`,featurePolygonMembership:e,status:h})}e(l,o.sourceStatus===void 0||o.sourceStatus!==null&&typeof o.sourceStatus==`object`,`sourceStatus must be a record`);let v=o.sourceStatus&&d(o.sourceStatus,[`complete`]);e(l,o.output!=null&&typeof o.output==`object`,`output must contain packed destinations`);let y=d(o.output,[`pointCount`,`validity`,`canopyCover`,`pointDensity`,`heightPercentile`,`returnRatio`,`status`]);e(l,y.status!=null&&typeof y.status==`object`,`output.status must contain a one-row uint32 complete view`);let b=Object.freeze({...y,status:f(l,y.status,[`complete`])}),x=Object.freeze({...o,membership:_,sourceStatus:v,output:b});this.props=x,a(x.elevations,[`float32`],u,`elevations`),a(x.areas,[`float32`],u,`areas`),a(x.parameters,[`float32`],u,`parameters`),i(l,`elevations.length`,x.elevations.length,0,I),i(l,`areas.length`,x.areas.length,0,F),i(l,`parameters.length`,x.parameters.length,2,33),x.sourceRows!==void 0&&a(x.sourceRows,[`uint32`],u,`sourceRows`);let S=x.sourceRows?.length??x.elevations.length;i(l,`membership point rows`,S,0,I),_.kind===`cells`?(a(_.cellRows,[`uint32`],u,`membership.cellRows`),n(l,`membership.cellRows`,_.cellRows,S),n(l,`areas`,x.areas,_.grid.width*_.grid.height),this.membershipCount=S):(a(_.featurePolygonMembership,[`uint32`],u,`membership.featurePolygonMembership`),this.membershipCount=S*x.areas.length,r(l,`membership.featurePolygonMembership row count`,this.membershipCount,I),n(l,`membership.featurePolygonMembership`,_.featurePolygonMembership,this.membershipCount));for(let e of[`mask`,`returnNumber`]){let t=x[e];t!==void 0&&(a(t,[`uint32`],u,e),n(l,e,t,x.elevations.length))}for(let[e,t]of K){let r=b[e];a(r,[t],u,`output.${e}`);let i=e===`heightPercentile`?x.parameters.length-1:e===`returnRatio`?15:1;n(l,`output.${e}`,r,x.areas.length*i)}a(b.status.complete,[`uint32`],u,`output.status.complete`),n(l,`output.status.complete`,b.status.complete,1);for(let[e,t]of Object.entries(this.getInputStatusViews()))t!==void 0&&(a(t,[`uint32`],u,e),n(l,e,t,1));let C=this.getBoundOutputViews();m(l,C,{separateDispatches:!0}),x.areas.length>0&&m(l,{"output.pointCount":b.pointCount,"output.validity":b.validity,"output.canopyCover":b.canopyCover,"output.pointDensity":b.pointDensity},{strictAlignedBindings:!0}),c(l,C,this.getInputViews()),this.estimatedCommandNodeCount=this.membershipCount>0?263:4,s(l,this.estimatedCommandNodeCount)}getCommandNodes(e){let n=this.getInputViews(),r=this.getOutputViews();t(this.id,e,[...Object.values(n),...Object.values(r)]);let{areas:i,elevations:a}=this.props,o=a.length>0?this.membershipCount:0,s=o>0?this.getDataInputViews():i.length>0?{areas:i}:{},c=Object.fromEntries(H(this.props).map(([e,,t])=>[e,t]));return p(e,this.id,{...s,...c,...this.getBoundOutputViews()}),o>0&&h(e,this.id,{"membership sort words":o*4,"group offsets":(this.props.areas.length+1)*4,...this.props.returnNumber?{"return counts":this.props.areas.length*15*4}:{}}),U(e,this.id,this.props,o)}getInputStatusViews(){let{membership:e,sourceStatus:t}=this.props;return{"sourceStatus.complete":t?.complete,"membership.status.complete":e.status?.complete,"membership.status.overflow":e.status?.overflow,"membership.status.candidateOverflow":e.status?.candidateOverflow,"membership.status.unresolvedCount":e.status?.unresolvedCount,"membership.status.uncertainCount":e.status?.uncertainCount,"membership.status.antimeridianUncertainCount":e.status?.antimeridianUncertainCount,"membership.status.poleUncertainCount":e.status?.poleUncertainCount}}getInputViews(){return{...this.getDataInputViews(),...this.getInputStatusViews()}}getDataInputViews(){let{membership:e,elevations:t,sourceRows:n,mask:r,returnNumber:i,areas:a,parameters:o}=this.props;return{...e.kind===`cells`?{"membership.cellRows":e.cellRows}:{"membership.featurePolygonMembership":e.featurePolygonMembership},elevations:t,sourceRows:n,mask:r,returnNumber:i,areas:a,parameters:o}}getBoundOutputViews(){return this.props.areas.length>0?this.getOutputViews():{"output.status.complete":this.props.output.status.complete}}getOutputViews(){let{output:e}=this.props,{pointCount:t,validity:n,canopyCover:r,pointDensity:i,heightPercentile:a,returnRatio:o,status:s}=e;return{"output.pointCount":t,"output.validity":n,"output.canopyCover":r,"output.pointDensity":i,"output.heightPercentile":a,"output.returnRatio":o,"output.status.complete":s.complete}}},J=[0,.08,.49,.92],Y=[.51,.08,1,.92],X=j({parameters:N,createInputs({random:e,world:t}){let n=Math.max(6,Math.round(12*t.width*.49/.84)),r={width:n,height:12,affine:[1,0,0,0,-1,12],pixelInterpretation:`area`},i=[],a=[],o=[],s=[];for(let r=0;r<12;r++)for(let c=0;c<n;c++){let l=.5+.19*Math.sin(c/n*2*Math.PI),u=Math.abs((r+.5)/12-l);if(u>.3&&e()<.65)continue;let d=5+15*Math.max(0,1-u/.35);for(let l=0;l<9;l++){let u=c+.1+.8*e(),f=r+.1+.8*e(),p=l%4,m=Math.round(d*(1-.17*p)+6*e()-3);i.push(u,12-f,m),a.push(m),o.push(p),s.push(u/n*t.width*J[2],J[3]-f/12*(J[3]-J[1]))}}return{grid:r,positions:Float32Array.from(i),elevations:Float32Array.from(a),returnNumbers:Uint32Array.from(o),dots:Float32Array.from(s)}},build(e,{grid:t,positions:n,elevations:r,returnNumbers:i,dots:a},o){let s=t.width*t.height,c=t=>e.allocate(t,`float32`,s),l=e.allocate(`cell-rows`,`uint32`,r.length),u=e.allocate(`bin-complete`,`uint32`,1);e.graph.add(new _({mode:`bin`,grid:t,positions:e.upload(`positions`,`float32x3`,n).view,output:{pointCount:e.allocate(`bin-count`,`uint32`,s).view,minimum:c(`minimum`).view,maximum:c(`maximum`).view,mean:c(`mean`).view,standardDeviation:c(`standard-deviation`).view,idw:c(`idw`).view,validity:e.allocate(`bin-validity`,`uint32`,s).view,cellRows:l.view,status:{complete:u.view}}}));let d=e=>L({heightThreshold:e.heightThreshold,percentileProbabilities:[e.percentileProbabilities]}),f=e.upload(`plot-settings`,`float32`,d(o)),p=c(`canopy-cover`),m=c(`height-percentile`);return e.graph.add(new q({membership:{kind:`cells`,grid:t,cellRows:l.view,status:{complete:u.view}},elevations:e.upload(`elevations`,`float32`,r).view,returnNumber:e.upload(`return-numbers`,`uint32`,i).view,areas:e.upload(`areas`,`float32`,new Float32Array(s).fill(1)).view,parameters:f.view,output:{pointCount:e.allocate(`point-count`,`uint32`,s).view,validity:e.allocate(`validity`,`uint32`,s).view,canopyCover:p.view,pointDensity:c(`point-density`).view,heightPercentile:m.view,returnRatio:e.allocate(`return-ratio`,`float32`,s*15).view,status:{complete:e.allocate(`metrics-complete`,`uint32`,1).view}}})),{outputs:{dots:e.upload(`dots`,`float32x2`,a),cover:p,percentile:m},update:e=>f.write(d(e))}},interaction:M(N,{kind:`pad`,hint:`move threshold and percentile`,x:`percentileProbabilities`,y:`heightThreshold`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`Above ${e.heightThreshold} m · P${Math.round(100*e.percentileProbabilities)}`})}),draw:({inputs:{grid:e},outputs:t})=>[{layer:`dots`,context:!0,positions:t.dots,radius:1.3},{layer:`raster`,columns:e.width,rows:e.height,panel:J,values:t.cover,range:[0,1]},{layer:`raster`,columns:e.width,rows:e.height,panel:Y,values:t.percentile,range:[0,24]}]});export{X as default};