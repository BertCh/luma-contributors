import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,n,r}from"./trajectory-binding-validation-wnXxmVgH.js";import{i}from"./geometry-storage-validation-B30NLr5Y.js";import{c as a,d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{b as l,s as u}from"./spatial-context-DmS4L1rK.js";import{C as d,D as f,N as p,O as m,P as h,_ as g,j as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as v,t as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as b,o as x}from"./trajectory-common-pdQAJP1C.js";import{d as S,f as C,p as w}from"./trajectory-metrics-kernels-BoQp61qN.js";import{i as T,r as E}from"./trajectory-overlap-clock-wgsl-Dk_RWBOD.js";import{r as D,t as O}from"./movement-common-CynR-2Ys.js";import{n as k}from"./define-run-CmSjKmXo.js";import{d as A,o as j,s as M}from"./pointer-overlay-BrluZLp7.js";import{c as N,l as P,r as F,u as I}from"./movement-_Ltf_jN0.js";import{n as L,t as R}from"./units-Boef4ppn.js";import{u as z}from"./entry-preview-BpX85BBF.js";var B=`GPUTrajectoryRecursions`,V=65536,H=class{id;rowCount;radiusCount;maximumTrackSegments;props;constructor(n){let o=s(n,[`id`,`positions`,`timestamps`,`trackOffsets`,`spatialContext`,`temporalContext`,`radii`,`maximumTrackSegments`,`output`]),{status:d,...f}=s(o.output,[`revisits`,`residenceTimes`,`firstPassageTimes`,`firstPassageCensored`,`status`]),v=o.id??`trajectory-recursions`,y={...o,spatialContext:o.spatialContext&&a(o.spatialContext),temporalContext:x(o.temporalContext),output:{...f,status:d&&c(v,d,[`candidateOverflow`])}};l(v,y.spatialContext,u);let{positions:S,timestamps:C,trackOffsets:w,radii:T,output:E}=y;_(S,[`float32x2`],`${v} positions`),_(C,[`float32`,`uint32x2`],`${v} timestamps`),_(w,[`uint32`],`${v} trackOffsets`),this.rowCount=S.length,g(v,`fix count`,this.rowCount,0),p(v,`timestamps`,C,this.rowCount),b(v,C,y.temporalContext),e(v,w.length>=1,`trackOffsets must contain at least one terminal row`),_(T,[`float32`],`${v} radii`),this.radiusCount=T.length,g(v,`radius count`,this.radiusCount,1,32),this.maximumTrackSegments=y.maximumTrackSegments??4096,g(v,`maximumTrackSegments`,this.maximumTrackSegments),m(v,`maximumTrackSegments`,this.maximumTrackSegments,V),e(v,!!(E.revisits||E.residenceTimes||E.firstPassageTimes),`output must request revisits, residenceTimes or firstPassageTimes`);let D=this.rowCount*this.radiusCount;for(let[e,t,n]of[[`revisits`,E.revisits,`uint32`],[`residenceTimes`,E.residenceTimes,`float32`],[`firstPassageTimes`,E.firstPassageTimes,`float32`],[`firstPassageCensored`,E.firstPassageCensored,`uint32`]])t&&(_(t,[n],`${v} output.${e}`),p(v,`output.${e}`,t,D));e(v,!E.firstPassageCensored||!!E.firstPassageTimes,`output.firstPassageCensored requires output.firstPassageTimes`);let O=E.status?.candidateOverflow;if(O!==void 0){let t=`output.status.candidateOverflow`;e(v,O?.format===`uint32`&&O.length===1,`${t} must contain exactly one uint32 row`),_(O,[`uint32`],`${v} ${t}`)}this.id=v,this.props=y;let k={"output.revisits":E.revisits,"output.residenceTimes":E.residenceTimes},A={"output.firstPassageTimes":E.firstPassageTimes,"output.firstPassageCensored":E.firstPassageCensored},j={positions:S,timestamps:C,radii:T};h(v,k,j),h(v,A,j),r(this.id,this.props.output),t(this.id,[k,A]),i(v,[S,C,w,T],this.getOutputViews())}getOutputViews(){let{output:e}=this.props;return[e.revisits,e.residenceTimes,e.firstPassageTimes,e.firstPassageCensored,e.status?.candidateOverflow]}getCommandNodes(e){n(e,this.id,this.props);let{id:t,props:r,rowCount:i,radiusCount:a,maximumTrackSegments:s}=this,{positions:c,timestamps:l,trackOffsets:u,radii:p,output:m}=r;f(t,e,[c,l,u,p,...this.getOutputViews()]),d(e.device,t,`output.revisits`,i*a*4,`use fewer fixes or radii per graph`);let h=o(e,`${t}-row-starts`,`uint32`,i),g=o(e,`${t}-row-ends`,`uint32`,i),_=o(e,`${t}-row-tracks`,`uint32`,i),b=C(r),x=`${w(b)}
${T}
${E(b)}
const RADIUS_COUNT: u32 = ${a}u;
const CAP: u32 = ${s}u;
fn fixPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

// Segments [low, high) of the row's track that the row examines.
fn getWindow(row: u32) -> vec2<u32> {
  let start = rowStarts[rowStartsOffset + row];
  let end = rowEnds[rowEndsOffset + row];
  let segmentCount = end - start - 1u;
  if (segmentCount <= CAP) {
    return vec2<u32>(start, start + segmentCount);
  }
  let wanted = select(start, row - CAP / 2u, row >= start + CAP / 2u);
  let low = min(wanted, end - 1u - CAP);
  return vec2<u32>(low, low + CAP);
}

fn getRecursionQuadratic(pathStart: vec2<f32>, pathEnd: vec2<f32>, center: vec2<f32>, radius: f32) -> vec4<f32> {
  let step = pathEnd - pathStart;
  let offset = pathStart - center;
  let a = dot(step, step);
  let b = 2.0 * dot(offset, step);
  let c = dot(offset, offset) - radius * radius;
  return vec4<f32>(a, b, c, b * b - 4.0 * a * c);
}
// Parameters of the closed disc inside a segment: (first, last, 1) or (0, 0, 0) when it misses.
fn getInsideInterval(quadratic: vec4<f32>) -> vec3<f32> {
  let a = quadratic.x;
  let b = quadratic.y;
  let c = quadratic.z;
  if (a == 0.0) {
    return select(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 1.0), c <= 0.0);
  }
  let discriminant = quadratic.w;
  if (discriminant < 0.0) {
    return vec3<f32>(0.0);
  }
  let root = sqrt(discriminant);
  let first = max((-b - root) / (2.0 * a), 0.0);
  let last = min((-b + root) / (2.0 * a), 1.0);
  return select(vec3<f32>(0.0), vec3<f32>(first, last, 1.0), first <= last);
}
fn needsRecursionRecovery(
  start: vec2<f32>, end: vec2<f32>, center: vec2<f32>, radius: f32, segment: u32, span: f32,
  quadratic: vec4<f32>
) -> bool {
  if (!isTrajectoryIntervalFinite(radius) ||
      !isTrajectoryIntervalFinite(getTrajectoryIntervalExtent(start)) ||
      !isTrajectoryIntervalFinite(getTrajectoryIntervalExtent(end)) ||
      !isTrajectoryIntervalFinite(getTrajectoryIntervalExtent(center))) { return false; }
  let extent = max(getTrajectoryIntervalExtent(start - center), getTrajectoryIntervalExtent(end - center));
  let motion = getTrajectoryIntervalExtent(end - start);
  return (!isTrajectoryIntervalFinite(span) || needsTrajectoryCircleRecovery(extent, motion, radius) ||
      (quadratic.x == 0.0 && isTrajectoryRadiusAmbiguous(quadratic.z, radius * radius)) ||
      (quadratic.x > 0.0 && isTrajectoryDiscriminantAmbiguous(quadratic.w, quadratic.y * quadratic.y,
        4.0 * quadratic.x * quadratic.z))) &&
    isWideTrajectoryTimeFinite(segment) && isWideTrajectoryTimeFinite(segment + 1u);
}
fn recoverRecursionInterval(
  start: vec2<f32>, end: vec2<f32>, center: vec2<f32>, radius: f32, segment: u32
) -> TrajectoryCircleInterval {
  let origin = getIntervalPoint(center);
  return recoverTrajectoryCircle(subtractIntervalPoints(getIntervalPoint(start), origin),
    subtractIntervalPoints(getIntervalPoint(end), origin), getIntervalInteger(1u, 0, 0u), radius,
    getWideTrajectoryTimeDifference(segment + 1u, segment));
}`,k={name:`rowStarts`,view:h,type:`u32`,access:`read`},A={name:`rowEnds`,view:g,type:`u32`,access:`read`},j=[...D(e,{id:`${t}-row-bounds`,operation:B,trackOffsets:u,rowCount:i,rowStarts:h,rowEnds:g,rowTracks:_})];return(m.revisits||m.residenceTimes)&&j.push(v(e,{id:`${t}-visits`,operation:B,variant:b,invocationCount:i*a,bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},...S(r),k,A,{name:`radii`,view:p,type:`f32`,access:`read`},...m.revisits?[{name:`revisits`,view:m.revisits,type:`u32`,access:`read_write`}]:[],...m.residenceTimes?[{name:`residenceTimes`,view:m.residenceTimes,type:`f32`,access:`read_write`}]:[]],declarations:x,body:`
  let row = index / RADIUS_COUNT;
  let radius = radii[radiiOffset + index % RADIUS_COUNT];
  var visits = 0u;
  var residence = 0.0;
  if (rowEnds[rowEndsOffset + row] != ${O} && radius > 0.0) {
    let center = fixPosition(row);
    let window = getWindow(row);
    for (var segment = window.x; segment < window.y; segment = segment + 1u) {
      let pathStart = fixPosition(segment);
      let pathEnd = fixPosition(segment + 1u);
      let duration = timeDifferenceRows(segment + 1u, segment);
      let quadratic = getRecursionQuadratic(pathStart, pathEnd, center, radius);
      if (needsRecursionRecovery(pathStart, pathEnd, center, radius, segment, duration, quadratic)) {
        let interval = recoverRecursionInterval(pathStart, pathEnd, center, radius, segment);
        let outside = interval.startOutside != 0u;
        if ((segment == window.x && !outside) || (interval.hit != 0u && outside)) {
          visits = visits + 1u;
        }
        if (interval.hit != 0u && duration > 0.0) {
          residence = residence + convertPlanarDistanceValue(interval.duration);
        }
        continue;
      }
      let outside = distance(pathStart, center) > radius;
      if (segment == window.x && !outside) {
        visits = visits + 1u;
      }
      let interval = getInsideInterval(quadratic);
      if (interval.z != 0.0) {
        if (outside) {
          visits = visits + 1u;
        }
        if (duration > 0.0) {
          residence = residence + (interval.y - interval.x) * duration;
        }
      }
    }
  }
${m.revisits?`  revisits[revisitsOffset + index] = select(0u, visits - 1u, visits > 0u);`:``}
${m.residenceTimes?`  residenceTimes[residenceTimesOffset + index] = residence;`:``}`})),m.firstPassageTimes&&j.push(v(e,{id:`${t}-passage`,operation:B,variant:b,invocationCount:i*a,bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},...S(r),k,A,{name:`radii`,view:p,type:`f32`,access:`read`},{name:`passageTimes`,view:m.firstPassageTimes,type:`f32`,access:`read_write`},...m.firstPassageCensored?[{name:`censored`,view:m.firstPassageCensored,type:`u32`,access:`read_write`}]:[]],declarations:x,body:`
  let row = index / RADIUS_COUNT;
  let radius = radii[radiiOffset + index % RADIUS_COUNT];
  var passage = 0.0;
  var isCensored = 1u;
  let trackEnd = rowEnds[rowEndsOffset + row];
  if (trackEnd != ${O} && radius > 0.0) {
    let center = fixPosition(row);
    let window = getWindow(row);
    let last = min(window.y, trackEnd - 1u);
    var found = false;
    for (var segment = max(row, window.x); segment < last; segment = segment + 1u) {
      let pathStart = fixPosition(segment);
      let pathEnd = fixPosition(segment + 1u);
      let duration = timeDifferenceRows(segment + 1u, segment);
      let quadratic = getRecursionQuadratic(pathStart, pathEnd, center, radius);
      if (needsRecursionRecovery(pathStart, pathEnd, center, radius, segment, duration, quadratic)) {
        let interval = recoverRecursionInterval(pathStart, pathEnd, center, radius, segment);
        if (interval.endOutside == 0u) { continue; }
        passage = addIntervalClock(getWideTrajectoryTimeDifference(segment, row), interval.exit);
      } else {
        if (!(distance(pathEnd, center) > radius)) { continue; }
        // The segment starts inside the disc and ends outside: it leaves at the larger root.
        let interval = getInsideInterval(quadratic);
        passage = timeDifferenceRows(segment, row) + interval.y * duration;
      }
      isCensored = 0u;
      found = true;
      break;
    }
    if (!found) {
      passage = timeDifferenceRows(last, row);
    }
  }
  passageTimes[passageTimesOffset + index] = passage;
${m.firstPassageCensored?`  censored[censoredOffset + index] = isCensored;`:`  _ = isCensored;`}`})),m.status?.candidateOverflow&&j.push(y(e,{id:`${t}-candidate-reset`,operation:B,view:m.status.candidateOverflow,type:`u32`,value:`0u`,componentCount:1}),v(e,{id:`${t}-candidate-overflow`,operation:B,variant:`overflow`,invocationCount:i,bindings:[k,A,{name:`candidateOverflow`,view:m.status.candidateOverflow,type:`atomic<u32>`,access:`read_write`}],declarations:`const CAP: u32 = ${s}u;`,body:`
  let end = rowEnds[rowEndsOffset + index];
  if (end != ${O} && end - rowStarts[rowStartsOffset + index] - 1u > CAP) {
    atomicStore(&candidateOverflow[candidateOverflowOffset], 1u);
  }`})),j}},U=6,W=k({parameters:z,caption:`Six Bay vessel tracks. Each fix is colored by the chosen column for the circle of radii[0] around it; the ring is drawn around the busiest fix. Distances and speeds are approximate: the frame stretches x and y differently.`,createInputs:({world:e})=>{let t=F(e,U),n=0,r=-1;for(let e=0;e<t.rowCount;e++){let i=0;for(let n=0;n<t.rowCount;n++)i+=+(Math.hypot(t.positions[e*2]-t.positions[n*2],t.positions[e*2+1]-t.positions[n*2+1])<.06);i>r&&(n=e,r=i)}return{...t,anchor:n}},build(e,t){let n=I(e,t),r=e.allocate(`radii`,`float32`,1),i=e.allocate(`revisits`,`uint32`,t.rowCount),a=e.allocate(`residence-times`,`float32`,t.rowCount),o=e.allocate(`first-passage-times`,`float32`,t.rowCount),s=e.allocate(`censored`,`uint32`,t.rowCount);return e.graph.add(new H({positions:n.positions.view,timestamps:n.timestamps.view,trackOffsets:n.trackOffsets.view,radii:r.view,output:{revisits:i.view,residenceTimes:a.view,firstPassageTimes:o.view,firstPassageCensored:s.view}})),{outputs:{segments:e.upload(`segments`,`float32x4`,t.segments),positions:n.positions,revisits:i,residenceTimes:a,firstPassageTimes:o,censored:s},update:e=>r.write(Float32Array.of(e.radius))}},async afterRun({outputs:e,values:t,upload:n}){let r=Math.round(t.metric);return{shown:n(`shown`,`float32`,r===0?Float32Array.from(await P(e.revisits)):await N(r===1?e.residenceTimes:e.firstPassageTimes))}},interaction:{kind:`reach`,hint:`reach from the anchor`,rest:({toUnit:e,inputs:t})=>e([t.positions[t.anchor*2]+z[0].default,t.positions[t.anchor*2+1]]),resolve(e,{inputs:t,outputs:n,peek:r}){let i=[t.positions[t.anchor*2],t.positions[t.anchor*2+1]],a=M(z,`radius`),o=A(a,j(Math.hypot(e.x-i[0],e.y-i[1]),a.min,a.max)),s=r(n.revisits),c=r(n.residenceTimes),l=r(n.firstPassageTimes),u=r(n.censored);return{values:{radius:o},glyphs:[{shape:`ring`,at:i,radius:o},{shape:`line`,from:i,to:[e.x,e.y],dashed:!0}],readout:s&&c&&l&&u?`radius ${R(o,t.metersPerUnit)} · ${s[t.anchor]} revisits · ${L(c[t.anchor])} inside · leaves in ${L(l[t.anchor])}${u[t.anchor]?`+`:``}`:`radius ${R(o,t.metersPerUnit)}`}}},draw:({inputs:e,outputs:t,extra:n,values:r})=>[{layer:`lines`,context:!0,segments:t.segments,count:e.segmentCount},...n?[{layer:`dots`,positions:t.positions,values:n.shown,radius:8,range:[0,[6,120,60][Math.round(r.metric)]]}]:[]]});export{W as default};