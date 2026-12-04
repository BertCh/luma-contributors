import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./spatial-analysis-packed-kernel-DJjak8tZ.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-sort-DJW-ayr2.js";import{n as a}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as o}from"./sorted-segment-sums-CXGMYNg_.js";import{d as s,l as c}from"./wgsl-common-BKrfDSni.js";import{t as l}from"./scaled-quotient-wgsl-UDyhQag6.js";import{C as u,D as d,O as f,_ as p,j as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as g}from"./geographic-distribution-validation-BXgIOa9a.js";import{b as _}from"./spatial-context-DmS4L1rK.js";import{n as v}from"./define-run-CmSjKmXo.js";import{d as y}from"./inputs-whB07slW.js";import{c as b}from"./text-fVlFSh6m.js";import{Up as x}from"./entry-preview-BpX85BBF.js";var S=256,C=360,w=4294967295,T=65535,E=4294967295,D={"positive-x-counter-clockwise":`delta`,"positive-x-clockwise":`vec2f(delta.x, -delta.y)`,"positive-y-counter-clockwise":`vec2f(delta.y, -delta.x)`,"positive-y-clockwise":`delta.yx`},O=`
struct RoseDisplacement {
  delta: vec2f,
  scaled: bool,
}

fn roseDifferenceNeedsScaling(start: f32, end: f32) -> bool {
  let startBits = bitcast<u32>(start);
  let endBits = bitcast<u32>(end);
  let magnitude = max(startBits & 0x7fffffffu, endBits & 0x7fffffffu);
  return ((startBits ^ endBits) & 0x80000000u) != 0u && magnitude >= 0x7f000000u;
}

fn scaleRoseComponent(value: f32, shift: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return value; }
  let exponent = i32(magnitude >> 23u);
  if (exponent + shift <= 0i) {
    // A component that scales below the normal range is too small to affect the length.
    return ldexp(value, shift);
  }
  if (exponent == 0i) {
    // A subnormal is an integer significand times 2^-149.
    let significandBits = bitcast<u32>(f32(magnitude));
    return bitcast<f32>((bits & 0x80000000u) | (significandBits - (u32(149i - shift) << 23u)));
  }
  // Rebias in integer bits so reassociation cannot restore an out-of-range subtraction or square.
  return bitcast<f32>(bits + (u32(shift) << 23u));
}

fn scaleRoseDelta(delta: vec2f, shift: i32) -> vec2f {
  return vec2f(scaleRoseComponent(delta.x, shift), scaleRoseComponent(delta.y, shift));
}

fn scaleUpRoseDifference(start: f32, end: f32, difference: f32) -> f32 {
  let magnitude = max(bitcast<u32>(start) & 0x7fffffffu, bitcast<u32>(end) & 0x7fffffffu);
  // Below 2^-102, adjacent float32 endpoints can differ by a subnormal. Recompute that
  // difference with scaled operands in case the initial subtraction flushed to zero.
  if (magnitude < 0x0c800000u) {
    return scaleRoseComponent(end, 96i) - scaleRoseComponent(start, 96i);
  }
  return scaleRoseComponent(difference, 96i);
}

fn getRoseDelta(start: vec2f, end: vec2f) -> RoseDisplacement {
  var delta: vec2f;
  if (roseDifferenceNeedsScaling(start.x, end.x) || roseDifferenceNeedsScaling(start.y, end.y)) {
    // Halve both axes before subtracting when a component may overflow.
    delta = scaleRoseDelta(end, -1i) - scaleRoseDelta(start, -1i);
  } else {
    delta = end - start;
  }
  // In the ordinary range [2^-63, 2^63), the dominant component's square is
  // normal and the sum of two squares is finite.
  let exponent = bitcast<u32>(max(abs(delta.x), abs(delta.y))) & 0x7f800000u;
  if (exponent >= 0x5f000000u) { return RoseDisplacement(scaleRoseDelta(delta, -66i), true); }
  if (exponent < 0x20000000u) {
    return RoseDisplacement(vec2f(
      scaleUpRoseDifference(start.x, end.x, delta.x),
      scaleUpRoseDifference(start.y, end.y, delta.y)
    ), true);
  }
  return RoseDisplacement(delta, false);
}
`,k=class{id;props;groupCount;spatialContext;constructor(t){t={...t,circular:{...t.circular},output:{...t.output}},this.id=t.id??`rose-statistic`,this.props=t,this.spatialContext=_(this.id,t.spatialContext),this.groupCount=t.groupCount??1;let{id:n,groupCount:r}=this;if(m(t.starts,[`float32x2`],`${n} starts`),m(t.ends,[`float32x2`],`${n} ends`),t.ends.length!==t.starts.length)throw Error(`${n} ends length must equal starts length`);for(let[e,r]of[[`weights`,t.weights],[`groupIds`,t.groupIds],[`mask`,t.mask]])if(r&&(e===`weights`?m(r,[`float32`],`${n} ${e}`):m(r,[`uint32`],`${n} ${e}`),r.length!==t.starts.length))throw Error(`${n} ${e} length must equal starts length`);if(p(n,`starts.length`,t.starts.length,0,w),p(n,`groupCount`,r),f(n,`groupCount * summary stride`,r*5,E),f(n,`groupCount * circular.binCount`,r*t.circular.binCount,E),!t.groupIds&&r!==1)throw Error(`${n} groupIds are required for multiple groups`);if(t.circular.mode!==`directional`&&t.circular.mode!==`axial`)throw Error(`${n} circular.mode is invalid`);e(n,[`radians`,`degrees`].includes(t.circular.angleUnit),`circular.angleUnit must be 'radians' or 'degrees'`),e(n,Object.hasOwn(D,t.circular.origin),`circular.origin must be one of ${Object.keys(D).join(`, `)}`),p(n,`circular.binCount`,t.circular.binCount,2,C);let{summary:i,bins:a}=t.output;if(m(i,[`float32`],`${n} output.summary`),m(a,[`float32`],`${n} output.bins`),i.length<r*5)throw Error(`${n} output.summary is too short`);if(a.length<r*t.circular.binCount)throw Error(`${n} output.bins are too short`);let o={starts:t.starts,ends:t.ends,weights:t.weights,groupIds:t.groupIds,mask:t.mask},s=!!t.groupIds&&r>1;g(n,o,t.output,[{reads:{...o,groupIds:s?void 0:t.groupIds,mask:s?void 0:t.mask},writes:t.output}])}getCommandNodes(e){let{id:f,props:p,groupCount:m}=this;t(e,f,p.output),d(f,e,[p.starts,p.ends,p.weights,p.groupIds,p.mask,p.output.summary,p.output.bins]),h(e,f,{starts:p.starts,ends:p.ends,weights:p.weights,groupIds:p.groupIds,mask:p.mask,...p.output}),p.groupIds&&m>1&&(u(e.device,f,`group sort scratch`,p.starts.length*4,`reduce starts length`),u(e.device,f,`group offsets scratch`,(m+1)*4,`reduce groupCount`));let g=p.starts.length,_=!!p.groupIds&&m>1,v=[],y=[];if(_){let t=r(e,`${f}-group-sort-keys`,`uint32`,g),s=r(e,`${f}-group-sort-indices`,`uint32`,g),c=r(e,`${f}-group-sorted-keys`,`uint32`,g),l=r(e,`${f}-group-sorted-rows`,`uint32`,g),u=r(e,`${f}-group-offsets`,`uint32`,m+1);v.push(n(e,{id:`${f}-group-sort-prepare`,operation:`GPURoseStatistic`,variant:`group-sort-prepare`,invocationCount:g,bindings:[{name:`groupIds`,view:p.groupIds,type:`u32`,access:`read`},...p.mask?[{name:`mask`,view:p.mask,type:`u32`,access:`read`}]:[],{name:`sortKeys`,view:t,type:`u32`,access:`read_write`},{name:`sortIndices`,view:s,type:`u32`,access:`read_write`}],declarations:`const GROUP_COUNT: u32 = ${m}u;`,body:`let key = min(groupIds[groupIdsOffset + index], GROUP_COUNT);
  sortKeys[sortKeysOffset + index] = ${p.mask?`select(key, GROUP_COUNT, mask[maskOffset + index] == 0u)`:`key`};
  sortIndices[sortIndicesOffset + index] = index;`}),...new i({id:`${f}-group-sort`,keys:t,values:s,outputKeys:c,outputValues:l,keyBits:o(m)}).getCommandNodes(e),...a(e,{id:`${f}-groups`,operation:`GPURoseStatistic`,groupCount:m,sortedGroupKeys:c,segmentOffsets:u})),y=[{name:`sortedRows`,view:l,type:`u32`,access:`read`},{name:`groupOffsets`,view:u,type:`u32`,access:`read`}]}let b=[{name:`starts`,view:p.starts,type:`f32`,access:`read`},{name:`ends`,view:p.ends,type:`f32`,access:`read`},...p.weights?[{name:`weights`,view:p.weights,type:`f32`,access:`read`}]:[],..._?y:[...p.groupIds?[{name:`groupIds`,view:p.groupIds,type:`u32`,access:`read`}]:[],...p.mask?[{name:`mask`,view:p.mask,type:`u32`,access:`read`}]:[]],{name:`summary`,view:p.output.summary,type:`f32`,access:`read_write`},{name:`bins`,view:p.output.bins,type:`f32`,access:`read_write`}],x=p.circular.mode===`axial`,C=_?`false`:`${p.mask?`mask[maskOffset + row] == 0u || `:``}${p.groupIds?`groupIds[groupIdsOffset + row] != group || `:``}false`,w=_?`if (lane == 0u) {
    segmentBegin = 0u;
    segmentEnd = 0u;
    if (isActiveGroup) {
      segmentBegin = groupOffsets[groupOffsetsOffset + group];
      segmentEnd = groupOffsets[groupOffsetsOffset + group + 1u];
    }
  }
  let beginPosition = workgroupUniformLoad(&segmentBegin);
  let endPosition = workgroupUniformLoad(&segmentEnd);
  for (var tile = beginPosition; tile < endPosition;) {
    let position = tile + lane;
    let hasRow = lane < endPosition - tile;
    var row = 0u;
    if (hasRow) { row = sortedRows[sortedRowsOffset + position]; }`:`for (var tile = 0u; tile < ROWS;) {
    let row = tile + lane;
    let hasRow = isActiveGroup && lane < ROWS - tile;`;return v.push(n(e,{id:`${f}-reduce`,operation:`GPURoseStatistic`,variant:_?`${p.circular.mode}-segmented`:p.circular.mode,workgroupSize:S,invocationCount:Math.min(m,T)*S,guardIndex:!1,bindings:b,declarations:`const ROWS: u32 = ${g}u;\nconst GROUP_COUNT: u32 = ${m}u;\nconst LANES: u32 = ${S}u;\nconst BIN_COUNT: u32 = ${p.circular.binCount}u;\nconst PI: f32 = 3.141592653589793;\nconst PERIOD: f32 = ${x?`PI`:`2.0 * PI`};\n${s}\n${c}
${l}
${O}
var<workgroup> tileBin: array<u32, ${S}>;
var<workgroup> tileWeight: array<f32, ${S}>;
var<workgroup> sharedCount: array<u32, ${S}>;
var<workgroup> sharedWeight: array<f32, ${S}>;
var<workgroup> sharedCosine: array<f32, ${S}>;
var<workgroup> sharedSine: array<f32, ${S}>;
var<workgroup> sharedDirectionCosine: array<f32, ${S}>;
var<workgroup> sharedDirectionSine: array<f32, ${S}>;${_?`
var<workgroup> segmentBegin: u32;
var<workgroup> segmentEnd: u32;`:``}`,body:`let lane = localInvocationIndex;
for(var group=workgroupIndex;group<GROUP_COUNT;group+=INVOCATION_COUNT / LANES){
  let isActiveGroup = group < GROUP_COUNT;
  let binBase = binsOffset + group * BIN_COUNT;
  if (isActiveGroup) {
    for (var bin = lane; bin < BIN_COUNT; bin += LANES) { bins[binBase + bin] = 0.0; }
  }
  var count = 0u;
  var weightTotal = 0.0;
  var cosine = 0.0;
  var sine = 0.0;
  var directionCosine = 0.0;
  var directionSine = 0.0;
  ${w}
    var rowBin = 0xffffffffu;
    var rowWeight = 0.0;
    if (hasRow) {
      if (!(${C})) {
        let start = vec2f(starts[startsOffset + row * 2u], starts[startsOffset + row * 2u + 1u]);
        let end = vec2f(ends[endsOffset + row * 2u], ends[endsOffset + row * 2u + 1u]);
        let weight = ${p.weights?`weights[weightsOffset + row]`:`1.0`};
        if (isFiniteFloat(start.x) && isFiniteFloat(start.y) &&
            isFiniteFloat(end.x) && isFiniteFloat(end.y) && any(start != end) &&
            weight > 0.0 && isFiniteFloat(weight)) {
          let displacement = getRoseDelta(start, end);
          let delta = displacement.delta;
          let lengthSquared = dot(delta, delta);
          // Transform the vector, rather than a rounded atan2 result. Opposite axial vectors
          // now reach atan2 with identical bits, including signed-zero cardinal components.
          var direction = ${D[p.circular.origin]};
          ${x?`if(direction.y<0.0||(direction.y==0.0&&direction.x<0.0)){direction=-direction;}`:``}
          direction=select(direction,vec2<f32>(0.0),direction==vec2<f32>(0.0));
          var angle = guardedAtan2(direction.y, direction.x);
          if (angle < 0.0) { angle += 2.0 * PI; }
          // Curated formula binding: phi is the doubled axial angle, with a 2*pi period.
          let circularAngle = ${x?`2.0 * angle`:`angle`};
          let unitDirection=direction/sqrt(lengthSquared);
          let cosineAngle = ${x?`(unitDirection.x-unitDirection.y)*(unitDirection.x+unitDirection.y)`:`unitDirection.x`};
          let sineAngle = ${x?`2.0*unitDirection.x*unitDirection.y`:`unitDirection.y`};
          if (displacement.scaled) {
            // Clamp the bounded angular moments before weighting so reassociation cannot
            // multiply an unnormalized component by weight.
            cosine += weight * clamp(cosineAngle, -1.0, 1.0);
            sine += weight * clamp(sineAngle, -1.0, 1.0);
          } else {
            cosine += weight * cosineAngle;
            sine += weight * sineAngle;
          }
          directionCosine += cosineAngle;
          directionSine += sineAngle;
          weightTotal += weight;
          count++;
          var binPosition = (circularAngle / (2.0 * PI)) * f32(BIN_COUNT);
          let nearestBoundary=round(binPosition);
          // Snap only the f32 uncertainty interval around an integer bin boundary (four ULPs).
          if(abs(binPosition-nearestBoundary)<=4.76837158203125e-7*max(1.0,abs(binPosition))){binPosition=nearestBoundary;}
          rowBin = u32(floor(binPosition)) % BIN_COUNT;
          rowWeight = weight;
        }
      }
    }
    tileBin[lane] = rowBin;
    tileWeight[lane] = rowWeight;
    workgroupBarrier();
    if (isActiveGroup) {
      for (var bin = lane; bin < BIN_COUNT; bin += LANES) {
        var added = 0.0;
        for (var other = 0u; other < LANES; other++) {
          if (tileBin[other] == bin) { added += tileWeight[other]; }
        }
        bins[binBase + bin] += added;
      }
    }
    workgroupBarrier();
    if(${_?`endPosition`:`ROWS`}-tile<=LANES){break;}
    tile+=LANES;
  }
  sharedCount[lane] = count;
  sharedWeight[lane] = weightTotal;
  sharedCosine[lane] = cosine;
  sharedSine[lane] = sine;
  sharedDirectionCosine[lane] = directionCosine;
  sharedDirectionSine[lane] = directionSine;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      sharedCount[lane] += sharedCount[lane + stride];
      sharedWeight[lane] += sharedWeight[lane + stride];
      sharedCosine[lane] += sharedCosine[lane + stride];
      sharedSine[lane] += sharedSine[lane + stride];
      sharedDirectionCosine[lane] += sharedDirectionCosine[lane + stride];
      sharedDirectionSine[lane] += sharedDirectionSine[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u && isActiveGroup) {
    let base = summaryOffset + group * 5u;
    summary[base] = f32(sharedCount[0]);
    if (sharedWeight[0] > 0.0 && isFiniteFloat(sharedWeight[0])) {
      let totalWeight = sharedWeight[0];
      let meanCosine = getScaledQuotient(sharedCosine[0],totalWeight,1.0,0);
      let meanSine = getScaledQuotient(sharedSine[0],totalWeight,1.0,0);
      var meanAngle = guardedAtan2(meanSine, meanCosine);
      if (meanAngle < 0.0) { meanAngle += 2.0 * PI; }
      ${x?`meanAngle *= 0.5;`:``}
      let resultant = clamp(length(vec2<f32>(meanCosine,meanSine)), 0.0, 1.0);
      let outputMean = ${p.circular.angleUnit===`degrees`?`meanAngle * (180.0 / PI)`:`meanAngle`};
      summary[base + 1u] = select(outputMean,0.0,outputMean>=${p.circular.angleUnit===`degrees`?x?`180.0`:`360.0`:`PERIOD`});
      summary[base + 2u] = resultant;
      summary[base + 3u] = 1.0 - resultant;
      let validCount = f32(sharedCount[0]);
      let rayleighZ = (sharedDirectionCosine[0] * sharedDirectionCosine[0] +
        sharedDirectionSine[0] * sharedDirectionSine[0]) / validCount;
      summary[base + 4u] = rayleighZ;
    } else {
      let nan = bitcast<f32>(0x7fc00000u | (group & 0u));
      for (var slot = 1u; slot < 5u; slot++) { summary[base + slot] = nan; }
    }
  }
  // Lane zero must finish consuming shared moments before the next group reuses them.
  workgroupBarrier();
}`})),v.flat()}},A=.4,j=.06,M=4;function N(e,t,n){return(Math.atan2(e[t*4+3]-e[t*4+1],e[t*4+2]-e[t*4])%n+n)%n}var P=v({parameters:x,caption:`Vessel headings in San Francisco Bay, as a rose of bars by direction; hover a bar for its legs.`,createInputs:({world:e,random:t})=>{let n={width:e.width*.5,height:e.height};return{...y(t,n,16,25),center:[e.width*.75,e.height/2]}},build(e,t,n){let r=t.segments,i=[],a=[],o=[];for(let e=0;e<t.count;e++){let[t,s,c,l]=r.subarray(e*4,e*4+4);Math.hypot(c-t,l-s)<=n.minimumLength||(i.push(t,s),a.push(c,l),o.push(t,s,c,l))}let s=e.allocate(`bins`,`float32`,n.binCount);return e.graph.add(new k({starts:e.upload(`starts`,`float32x2`,Float32Array.from(i)).view,ends:e.upload(`ends`,`float32x2`,Float32Array.from(a)).view,circular:{mode:n.mode===0?`directional`:`axial`,angleUnit:`radians`,origin:`positive-x-counter-clockwise`,binCount:n.binCount},output:{summary:e.allocate(`summary`,`float32`,5).view,bins:s.view}})),{outputs:{bins:s,segments:e.upload(`segments`,`float32x4`,r),highlight:e.upload(`highlight`,`float32x4`,new Float32Array(t.count*4).fill(NaN)),kept:Float32Array.from(o)}}},async afterRun({outputs:e,inputs:t,values:n,upload:r}){let i=await e.bins.buffer.readAsync(),a=new Float32Array(i.buffer,i.byteOffset,n.binCount),o=Math.max(...a,1),s=n.mode===1,c=s?2:1,l=s?Math.PI:Math.PI*2,u=[],d=[],f=[];for(let e=0;e<c;e++)for(let r=0;r<n.binCount;r++){let i=j+.34*(a[r]/o),s=u.length/2;u.push(t.center[0],t.center[1]);for(let a=0;a<=M;a++){let o=e*Math.PI+(r+a/M)/n.binCount*l;u.push(t.center[0]+Math.cos(o)*i,t.center[1]+Math.sin(o)*i)}for(let e=0;e<M;e++)d.push(s,s+1+e,s+2+e),f.push(r)}return{counts:a,vertices:r(`rose-vertices`,`float32x2`,Float32Array.from(u)),indices:r(`rose-indices`,`uint32`,Uint32Array.from(d)),owners:r(`rose-owners`,`uint32`,Uint32Array.from(f)),triangleCount:f.length}},interaction:{kind:`probe`,hint:`point at a direction`,rest:({inputs:e,toUnit:t})=>t([e.center[0]+A*.7,e.center[1]+A*.3]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=r.mode===1,o=a?Math.PI:Math.PI*2,s=(Math.atan2(e.y-t.center[1],e.x-t.center[0])%o+o)%o,c=Math.min(r.binCount-1,Math.floor(s/o*r.binCount)),l=new Float32Array(n.highlight.length*4).fill(NaN),u=0;for(let e=0;e<n.kept.length/4;e++){let t=N(n.kept,e,o);Math.min(r.binCount-1,Math.floor(t/o*r.binCount))===c&&(l.set(n.kept.subarray(e*4,e*4+4),u*4),u++)}n.highlight.write(l);let d=i(n.bins),f=d?j+.34*(d[c]/Math.max(...d,1)):A,p=[t.center[0],t.center[1]];for(let e of a?[0,Math.PI]:[0])for(let n=0;n<=M;n++){let i=e+(c+n/M)/r.binCount*o;p.push(t.center[0]+Math.cos(i)*f,t.center[1]+Math.sin(i)*f)}let m=c*360/r.binCount*(a?.5:1),h=360/r.binCount*(a?.5:1);return{focus:c,glyphs:[{shape:`ring`,at:t.center,radius:A,dashed:!0},{shape:`polyline`,points:p,closed:!0}],readout:`${m.toFixed(0)}° to ${(m+h).toFixed(0)}° · ${u} legs`}}},draw:({outputs:e,inputs:t,extra:n})=>[{layer:`lines`,context:!0,segments:e.segments,count:t.count,color:[.3,.55,.95,.75]},{layer:`lines`,segments:e.highlight,count:t.count,radius:2.2,color:[1,.85,.3,1]},{layer:`polygons`,positions:n.vertices,indices:n.indices,owners:n.owners,values:e.bins,triangleCount:n.triangleCount,ramp:`sequential`},{layer:`text`,...b({labels:[[`E`,1,0],[`N`,0,1],[`W`,-1,0],[`S`,0,-1]].map(([e,n,r])=>({text:e,at:[t.center[0]+n*.44,t.center[1]+r*.44],role:`label`}))})}]});export{P as default};