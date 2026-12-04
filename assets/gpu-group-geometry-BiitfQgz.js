import{c as e,d as t,n}from"./construction-snapshot-DoJVhTks.js";import{n as r,t as i}from"./partition-provenance-DvIAbKph.js";import{b as a,s as o}from"./spatial-context-DmS4L1rK.js";import{t as s}from"./gpu-sort-DJW-ayr2.js";import{s as c,t as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as u,n as d}from"./sorted-segment-sums-CXGMYNg_.js";import{n as f}from"./sorted-segment-offsets-CEdZBaHs.js";import{C as p,D as m,_ as h,d as g,j as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as y}from"./gpu-geographic-distribution-DORT2j2V.js";import{o as b}from"./wgsl-common-BKrfDSni.js";import{a as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as S}from"./geographic-distribution-validation-BXgIOa9a.js";var C=`GPUGroupGeometry`,w=Object.freeze({...o,measure:`distance`}),T=2**24-1,E=4096,D=4294967295,O=[`labelsComplete`,`counts`,`bounds`,`meanCenters`,`weightedCenters`,`weightSums`,`medoidIndices`,`ellipses`,`standardDistances`,`status`],k=[`id`,`spatialContext`,`positions`,`labels`,`labelsComplete`,`groupCount`,`noiseLabel`,`weights`,`parameters`,`medoidMaximumGroupSize`,`output`],A=[`overflow`];function j(t){let r=n(t,k),i=n(r.output,O);return Object.freeze({...r,...r.spatialContext?{spatialContext:e(r.spatialContext)}:{},output:Object.freeze({...i,...i.status?{status:n(i.status,A)}:{}})})}var M=class{id;partitionProvenance;props;spatialContext;groupCount;medoidMaximumGroupSize;constructor(e){let t=j(e);this.id=t.id??`group-geometry`,this.props=t,this.partitionProvenance=i(this.id,t.labelsComplete,t.output.labelsComplete),this.spatialContext=a(this.id,t.spatialContext,w);let{id:n}=this,{output:r}=t;_(t.positions,[`float32x2`],`${n} positions`);let o=t.positions.length;if(o<1)throw Error(`${n} needs at least one row`);if(o>T)throw Error(`${n} supports fewer than 2^24 rows`);if(_(t.labels,[`uint32`],`${n} labels`),t.labels.length!==o)throw Error(`${n} labels length must equal positions length`);if(t.weights&&(_(t.weights,[`float32`],`${n} weights`),t.weights.length!==o))throw Error(`${n} weights length must equal positions length`);if(_(t.parameters,[`float32`],`${n} parameters`),t.parameters.length<8)throw Error(`${n} parameters must hold 8 float32 values`);this.groupCount=t.groupCount,h(n,`groupCount`,this.groupCount,1,T),t.noiseLabel!==void 0&&h(n,`noiseLabel`,t.noiseLabel,0),this.medoidMaximumGroupSize=t.medoidMaximumGroupSize??E,h(n,`medoidMaximumGroupSize`,this.medoidMaximumGroupSize);let s=this.groupCount,c=[[`labelsComplete`,r.labelsComplete,[`uint32`],1],[`counts`,r.counts,[`uint32`],s],[`bounds`,r.bounds,[`float32x4`],s],[`meanCenters`,r.meanCenters,[`float32x2`],s],[`weightedCenters`,r.weightedCenters,[`float32x2`],s],[`weightSums`,r.weightSums,[`float32`],s],[`medoidIndices`,r.medoidIndices,[`uint32`],s],[`ellipses`,r.ellipses,[`float32`],s*3],[`standardDistances`,r.standardDistances,[`float32`],s],[`overflow`,r.status?.overflow,[`uint32`],1]],l=0;for(let[e,t,r,i]of c)if(t&&(e!==`labelsComplete`&&l++,_(t,r,`${n} output.${e}`),t.length<i))throw Error(`${n} output.${e} must hold at least ${i} rows`);if(l===0)throw Error(`${n} needs at least one output`);if((r.weightedCenters||r.weightSums)&&!t.weights)throw Error(`${n} output.weightedCenters and output.weightSums require weights`);if(r.status?.overflow&&!r.medoidIndices)throw Error(`${n} output.status.overflow requires output.medoidIndices`);v(n,c.map(([,e])=>e),[t.positions,t.labels,t.weights,t.parameters,t.labelsComplete]),S(n,{},Object.fromEntries(c.map(([e,t])=>[e,t])),[{reads:{},writes:{medoidIndices:r.medoidIndices,overflow:r.status?.overflow}}])}getCommandNodes(e){let{props:n,id:i,groupCount:a,medoidMaximumGroupSize:o}=this,{output:h,positions:_,labels:v,weights:S,parameters:w}=n,{status:T,...E}=h,O=!!(h.ellipses||h.standardDistances),k=!!(h.meanCenters||h.weightedCenters||h.weightSums||O),A=!!(h.weightedCenters||h.weightSums||O);x(e,i,{positions:_,labels:v,weights:A?S:void 0,parameters:k?w:void 0,...E,overflow:T?.overflow});let j=_.length;for(let[t,n]of[[`group row scratch`,4*(j<=256?g(j):j)],[`group offsets scratch`,4*(a+1)],...k?[[`geographic mean scratch`,8*a],...h.ellipses?[[`geographic ellipse scratch`,12*a]]:[],...a<=64?[[`geographic grouped partial scratch`,12*a*Math.min(1024,Math.max(1,Math.ceil(j/256)))]]:[]]:[]])p(e.device,i,t,n,`reduce row or group counts`);m(i,e,[_,v,S,w,...Object.values(E),T?.overflow]);let M=_.length,N=(n,r)=>t(e,`${i}-${n}`,`float32`,r),P=(n,r)=>t(e,`${i}-${n}`,`uint32`,r),F=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),I=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read_write`}),L=(t,n,r,o,s=``)=>c(e,{id:`${i}-${t}`,operation:C,variant:t,bindings:r,invocationCount:n,declarations:`const GROUP_COUNT: u32 = ${a}u;\n${s}`,body:o}),R=r(e,i,n.labelsComplete,h.labelsComplete),z=P(`group-keys`,M),B=P(`row-indices`,M),V=P(`group-counts`,a),H=n.noiseLabel!==void 0&&n.noiseLabel<a?`valid = valid && label != ${n.noiseLabel}u;`:``;R.push(L(`keys`,M,[F(`positions`,_,`f32`),F(`labels`,v,`u32`),I(`groupKeys`,z,`u32`),I(`rowIndices`,B,`u32`)],`let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let label = labels[labelsOffset + index];
  var valid = (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u && (bitcast<u32>(y) & 0x7f800000u) != 0x7f800000u;
  valid = valid && label < GROUP_COUNT;
  ${H}
  groupKeys[groupKeysOffset + index] = select(GROUP_COUNT, label, valid);
  rowIndices[rowIndicesOffset + index] = index;`));let U=P(`sorted-keys`,M),W=P(`sorted-indices`,M),G=P(`segment-offsets`,a+1);R.push(...new s({id:`${i}-sort`,keys:z,values:B,outputKeys:U,outputValues:W,keyBits:u(a)}).getCommandNodes(e),...f(e,{id:i,operation:C,groupCount:a,sortedGroupKeys:U,segmentOffsets:G,counts:V}));let K=!!(h.bounds||h.medoidIndices),q=K?N(`sorted-x`,M):void 0,J=K?N(`sorted-y`,M):void 0,Y=h.medoidIndices?N(`sorted-magnitudes`,M):void 0;if(q&&J&&R.push(L(`gather`,M,[F(`sortedIndices`,W,`u32`),F(`positions`,_,`f32`),I(`sortedX`,q),I(`sortedY`,J),...Y?[F(`sortedKeys`,U,`u32`),F(`segmentOffsets`,G,`u32`),I(`magnitudes`,Y)]:[]],`let row = sortedIndices[sortedIndicesOffset + index];
  let x = positions[positionsOffset + row * 2u];
  let y = positions[positionsOffset + row * 2u + 1u];
  sortedX[sortedXOffset + index] = x;
  sortedY[sortedYOffset + index] = y;
  ${Y?`let group = sortedKeys[sortedKeysOffset + index];
  var magnitude = 0.0;
  if (group < GROUP_COUNT) {
    // An anchor measures the spread, so a large common origin does not trigger scaling.
    let first = segmentOffsets[segmentOffsetsOffset + group];
    let anchor = positionsOffset + 2u * sortedIndices[sortedIndicesOffset + first];
    magnitude = max(medoidAnchorSpread(x, positions[anchor]),
      medoidAnchorSpread(y, positions[anchor + 1u]));
  }
  magnitudes[magnitudesOffset + index] = magnitude;`:``}`,Y?`fn medoidAnchorSpread(value: f32, anchor: f32) -> f32 {
  let valueBits = bitcast<u32>(value);
  let anchorBits = bitcast<u32>(anchor);
  let magnitude = max(valueBits & 0x7fffffffu, anchorBits & 0x7fffffffu);
  if (magnitude >= 0x7f000000u && ((valueBits ^ anchorBits) & 0x80000000u) != 0u) {
    // This estimate may halve a huge spread, but it still triggers group downscaling.
    return abs(ldexp(value, -1i) - ldexp(anchor, -1i));
  }
  return abs(value - anchor);
}`:``)),h.bounds&&q&&J){let t=(t,n,r)=>{let o=N(`bounds-${t}`,a);return R.push(d(e,{id:`${i}-bounds-${t}`,operation:C,segmentCount:a,input:n,segmentOffsets:G,output:o,reduction:r})),o},n=t(`min-x`,q,`min`),r=t(`min-y`,J,`min`),o=t(`max-x`,q,`max`),s=t(`max-y`,J,`max`);R.push(L(`publish-bounds`,a,[F(`counts`,V,`u32`),F(`minX`,n,`f32`),F(`minY`,r,`f32`),F(`maxX`,o,`f32`),F(`maxY`,s,`f32`),I(`bounds`,h.bounds)],`let isEmpty = counts[countsOffset + index] == 0u;
  let nan = getQuietNaN(index);
  bounds[boundsOffset + index * 4u] = select(minX[minXOffset + index], nan, isEmpty);
  bounds[boundsOffset + index * 4u + 1u] = select(minY[minYOffset + index], nan, isEmpty);
  bounds[boundsOffset + index * 4u + 2u] = select(maxX[maxXOffset + index], nan, isEmpty);
  bounds[boundsOffset + index * 4u + 3u] = select(maxY[maxYOffset + index], nan, isEmpty);`,b))}if(h.counts&&R.push(L(`publish-counts`,a,[F(`counts`,V,`u32`),I(`countsOut`,h.counts,`u32`)],`countsOut[countsOutOffset + index] = counts[countsOffset + index];`)),h.meanCenters||O&&!S){let n=h.meanCenters??t(e,`${i}-mean-centers`,`float32x2`,a);R.push(...new y({id:`${i}-unweighted`,positions:_,groupIds:z,groupCount:a,parameters:w,output:{meanCenters:n,ellipses:S?void 0:h.ellipses,standardDistances:S?void 0:h.standardDistances}}).getCommandNodes(e))}if(S&&(h.weightedCenters||h.weightSums||O)&&R.push(...new y({id:`${i}-weighted`,positions:_,weights:S,groupIds:z,groupCount:a,parameters:w,output:{meanCenters:h.weightedCenters??t(e,`${i}-weighted-centers`,`float32x2`,a),weightSums:h.weightSums,ellipses:h.ellipses,standardDistances:h.standardDistances}}).getCommandNodes(e)),h.medoidIndices&&q&&J&&Y){let t=N(`medoid-costs`,M),n=N(`medoid-group-magnitudes`,a);R.push(d(e,{id:`${i}-medoid-magnitude`,operation:C,segmentCount:a,input:Y,segmentOffsets:G,output:n,reduction:`max`}),L(`medoid-cost`,M,[F(`sortedKeys`,U,`u32`),F(`segmentOffsets`,G,`u32`),F(`sortedX`,q,`f32`),F(`sortedY`,J,`f32`),F(`groupMagnitudes`,n,`f32`),I(`costs`,t)],`let group = sortedKeys[sortedKeysOffset + index];
  var cost = 0.0;
  if (group < GROUP_COUNT) {
    let begin = segmentOffsets[segmentOffsetsOffset + group];
    let end = segmentOffsets[segmentOffsetsOffset + group + 1u];
    if (end - begin <= MEDOID_MAXIMUM_GROUP_SIZE) {
      let x = sortedX[sortedXOffset + index];
      let y = sortedY[sortedYOffset + index];
      let spreadBits = bitcast<u32>(groupMagnitudes[groupMagnitudesOffset + group]);
      let exponent = i32(spreadBits >> 23u);
      // A pairwise displacement is at most four times the largest anchor estimate.
      // Bring a large estimate below 2^61 before subtracting and squaring.
      let downshift = 187i - exponent;
      // Below 2^-63 bring a nonzero spread close to one before squaring.
      let upshift = 127i - max(1i, exponent);
      for (var other = begin; other < end; other++) {
        let otherX = sortedX[sortedXOffset + other];
        let otherY = sortedY[sortedYOffset + other];
        var dx: f32;
        var dy: f32;
        if (exponent >= 188i) {
          dx = ldexp(otherX, downshift) - ldexp(x, downshift);
          dy = ldexp(otherY, downshift) - ldexp(y, downshift);
        } else {
          dx = otherX - x;
          dy = otherY - y;
          if (exponent < 64i && spreadBits != 0u) {
            dx = ldexp(dx, upshift);
            dy = ldexp(dy, upshift);
          }
        }
        cost += sqrt(dx * dx + dy * dy);
      }
    }
  }
  costs[costsOffset + index] = cost;`,`const MEDOID_MAXIMUM_GROUP_SIZE: u32 = ${o}u;`)),h.status?.overflow&&R.push(l(e,{id:`${i}-zero-overflow`,operation:C,view:h.status.overflow,type:`u32`,value:`0u`,componentCount:1}));let r=[F(`segmentOffsets`,G,`u32`),F(`costs`,t,`f32`),F(`sortedIndices`,W,`u32`),I(`medoids`,h.medoidIndices,`u32`)];h.status?.overflow&&r.push(I(`overflow`,h.status.overflow,`atomic<u32>`)),R.push(L(`medoid-select`,a,r,`let begin = segmentOffsets[segmentOffsetsOffset + index];
  let end = segmentOffsets[segmentOffsetsOffset + index + 1u];
  var best = NO_MEDOID;
  if (end - begin > MEDOID_MAXIMUM_GROUP_SIZE) {
    ${h.status?.overflow?`atomicStore(&overflow[overflowOffset], 1u);`:``}
  } else if (end > begin) {
    var bestCost = costs[costsOffset + begin];
    best = sortedIndices[sortedIndicesOffset + begin];
    for (var row = begin + 1u; row < end; row++) {
      let cost = costs[costsOffset + row];
      if (cost < bestCost) {
        bestCost = cost;
        best = sortedIndices[sortedIndicesOffset + row];
      }
    }
  }
  medoids[medoidsOffset + index] = best;`,`const MEDOID_MAXIMUM_GROUP_SIZE: u32 = ${o}u;
const NO_MEDOID: u32 = ${D}u;`))}return R}};export{M as t};