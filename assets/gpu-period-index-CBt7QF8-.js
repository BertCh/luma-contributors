import{t as e}from"./dataframe-constructor-contracts-CI-L3HK3.js";import{i as t,t as n}from"./graph-chunk-groups-Dy8Uitqd.js";import{t as r}from"./dggs-gpu-polygons-MqDhj8cE.js";import{t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{l as a,r as o}from"./analysis-validation-error-CvcPbFHS.js";import{n as s}from"./temporal-context-xddVhAJD.js";import{n as c}from"./status-MPS6789t.js";import{N as l,_ as u,h as d,j as f,u as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g,i as _,o as v,r as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./temporal-reduction-word-division-DIM5475u.js";import{t as S}from"./time-words-C7J95AWO.js";import{n as C}from"./uint64-wgsl-j3I60ZlC.js";function w(e,t,n,r,i){o(e,Number.isInteger(n),`${t}.year must be an integer; received ${n}`),u(e,`${t}.month`,r,1,12);let a=n%4==0&&(n%100!=0||n%400==0),s=r===2?a?29:28:[4,6,9,11].includes(r)?30:31,c=`${n}-${String(r).padStart(2,`0`)}-${String(i).padStart(2,`0`)}`;o(e,Number.isInteger(i)&&i>=1&&i<=s,`${t}.day must be in 1..${s} for ${c}; received ${i}`)}function T(e,t,n){w(`period-index-calendar`,`fields`,e,t,n);let r=t<=2?e-1:e,i=Math.trunc((r>=0?r:r-399)/400),a=r-i*400,o=(t+9)%12,s=Math.trunc((153*o+2)/5)+n-1,c=a*365+Math.trunc(a/4)-Math.trunc(a/100)+s;return i*146097+c-719468}function E(e,t){let{year:n,month:r=1,day:i=1,hour:a=0}=t;switch(e){case`year`:return n;case`quarter`:return n*4+Math.trunc((r-1)/3);case`month`:return n*12+r-1;case`week`:case`day`:return T(n,r,i);case`hour`:return T(n,r,i)*24+a}}function D(e){return(e.interval??1)*(e.calendarUnit===`week`?7:1)}function O(e,t){u(e,`periods.step steps per period (MAXIMUM_CALENDAR_STEPS_PER_PERIOD)`,D(t),1,2147483647)}function k(e,t,n){[`day`,`week`,`hour`].includes(t)&&w(e,`periods.origin`,n.year,n.month??1,n.day??1),u(e,`periods.origin step index (MINIMUM_CALENDAR_STEP_INDEX..MAXIMUM_CALENDAR_STEP_INDEX)`,E(t,n),-2147483648,2147483647)}var A=`GPUPeriodIndex`,j=256,M=Object.freeze({encodings:Object.freeze([`int64-words`]),unixEpoch:!0}),N=[`year`,`quarter`,`month`,`week`,`day`,`hour`],P=(1n<<63n)-1n,F=-(1n<<63n),I=4294967295,L=4294967294,R=4294967293,z=[`id`,`temporalContext`,`periods`,`columns`,`timestamps`,`mask`,`output`],B=class{id;props;rowCount;temporalContext;estimatedCommandNodeCount;chunkPlan;constructor(t){let n=t,r=e(t.id??`period-index`,n,z);this.id=r.id??`period-index`,this.props=r;let i=this.id,{periods:g,output:v}=r;if(this.temporalContext=s(i,r.temporalContext,M),o(i,g.kind===`calendar`||g.kind===`fixed`,`periods.kind must be 'calendar' or 'fixed'; received ${g.kind}`),u(i,`periods.count`,g.count,1,R),this.rowCount=g.kind===`calendar`?this.validateCalendar(g):this.validateFixed(g),this.rowCount<1)throw Error(`${i} needs at least one row`);if(r.mask){for(let e of p(r.mask))f(e,[`uint32`],`${i} mask`);l(i,`mask`,r.mask,this.rowCount)}for(let e of p(v.periods))f(e,[`uint32`],`${i} output.periods`);o(i,v.periods.length>=this.rowCount,`output.periods must hold one row per input row`),c(i,{invalidCount:v.status?.invalidCount}),h(i,this.getOutputViews(),this.getInputViews());let b=d(v.periods)&&v.periods.length>this.rowCount?new a(v.periods.buffer,{...v.periods,length:this.rowCount}):v.periods;_(i,{periods:b,invalidCount:v.status?.invalidCount});let x=g.kind===`calendar`?g.step.calendarUnit:void 0;this.chunkPlan=y(i,{...g.kind===`fixed`?{timestamps:r.timestamps}:{calendarYear:r.columns.year,calendarMonth:x===`year`?void 0:r.columns.month,calendarDay:[`week`,`day`,`hour`].includes(x)?r.columns.dayOfMonth:void 0,calendarHour:x===`hour`?r.columns.hour:void 0},rowMask:r.mask,periodsOut:b}),this.estimatedCommandNodeCount=Number(!!v.status?.invalidCount)+this.chunkPlan.nonemptyChunkCount,m(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{props:a,id:o,chunkPlan:s}=this,{periods:c,output:l}=a;v(e,o,s),g(e,o,{invalidCount:l.status?.invalidCount}),t(e,o,1+Number(!!a.mask)+Number(!!l.status?.invalidCount)+(c.kind===`fixed`?1:1+Number(c.step.calendarUnit!==`year`)+Number([`week`,`day`,`hour`].includes(c.step.calendarUnit))+Number(c.step.calendarUnit===`hour`)),j);for(let t of s.chunks)t.length>0&&i(o,t.length,j,e.device.limits.maxComputeWorkgroupsPerDimension);let u=[],d=l.status?.invalidCount;d&&u.push(b(e,{id:`${o}-clear-invalid-count`,operation:A,view:d,componentCount:1,type:`u32`,value:`0u`}));let f=(e,t,n)=>({name:e,view:t,type:n,access:`read`});for(let t of s.chunks){if(t.length===0)continue;let i=[],s,l;if(c.kind===`calendar`){let{calendarUnit:e}=c.step,n=e!==`year`,o=[`week`,`day`,`hour`].includes(e),u=e===`hour`;i.push(f(`calendarYear`,t.views.calendarYear,`i32`)),n&&i.push(f(`calendarMonth`,t.views.calendarMonth,`u32`)),o&&i.push(f(`calendarDay`,t.views.calendarDay,`u32`)),u&&i.push(f(`calendarHour`,t.views.calendarHour,`u32`));let d={year:`year`,quarter:`year * 4 + (month - 1) / 3`,month:`year * 12 + month - 1`,week:`daysFromCivil(year, month, day)`,day:`daysFromCivil(year, month, day)`,hour:``}[e],p=u?`addUint64(multiplyUint64ByUint32(calendarStepWords(daysFromCivil(year, month, day)), 24u), vec2<u32>(0u, u32(hour)))`:`calendarStepWords(${d})`,m=E(e,c.origin),[h,g]=r(BigInt(m));s=`${V}\n${C}
const ORIGIN_STEP_WORDS = vec2<u32>(${g}u, ${h}u);`,l=`let year = calendarYear[calendarYearBase + index];
  ${n?`let month = i32(calendarMonth[calendarMonthBase + index]);`:``}
  ${o?`let day = i32(calendarDay[calendarDayBase + index]);`:``}
  ${u?`let hour = i32(calendarHour[calendarHourBase + index]);`:``}
  let isTimeValid = year != bitcast<i32>(0x80000000u);
  var period = ${I}u;
  if (isTimeValid${a.mask?` && rowMask[rowMaskBase + index] != 0u`:``}) {
    let stepWords = ${p};
    period = ${L}u;
    if (compareInt64(stepWords, ORIGIN_STEP_WORDS) >= 0i) {
      let stepOffset = subtractUint64(stepWords, ORIGIN_STEP_WORDS);
      let division = divideUint64ByUint32(stepOffset, ${D(c.step)}u);
      let candidate = division.quotient;
      if (candidate.x == 0u && candidate.y < ${c.count}u) {
        period = candidate.y;
      }
    }
  }`}else{let[e,n]=r(c.origin),[o,u]=r(BigInt(c.width));i.push(f(`timestamps`,t.views.timestamps,`u32`)),s=`${S}\n${x}
const ORIGIN_WORDS = vec2<u32>(${e}u, ${n}u);
const WIDTH_WORDS = vec2<u32>(${o}u, ${u}u);`,l=`let time = vec2<u32>(timestamps[timestampsBase + 2u * index], timestamps[timestampsBase + 2u * index + 1u]);
  var period = ${I}u;
  if (${a.mask?`rowMask[rowMaskBase + index] != 0u`:`true`}) {
    period = ${L}u;
    if (timeWordsCompare(time, ORIGIN_WORDS) >= 0i) {
      // time >= origin, so the unsigned 64-bit difference is exact even beyond 2^63.
      let division = divideTimeDifference(timeWordsSubtract(time, ORIGIN_WORDS), WIDTH_WORDS);
      if (!division.overflow && division.quotient < ${c.count}u) {
        period = division.quotient;
      }
    }
  }`}a.mask&&i.push(f(`rowMask`,t.views.rowMask,`u32`)),i.push({name:`periodsOut`,view:t.views.periodsOut,type:`u32`,access:`read_write`}),d&&i.push({name:`invalidCountOut`,view:d,type:`atomic<u32>`,access:`read_write`}),u.push(n(e,{id:`${o}-periods-chunk-${t.chunkIndex}`,operation:A,variant:c.kind,bindings:i,invocationCount:t.length,workgroupSize:j,declarations:s,body:`if (index >= getChunkParameter(1u)) { return; }
  ${i.filter(e=>![`invalidCountOut`,`chunkParameters`].includes(e.name)).map(e=>`let ${e.name}Base = arrayLength(&${e.name}) - ${e.name===`timestamps`?`2u * `:``}getChunkParameter(1u);`).join(`
  `)}
  ${l}
  periodsOut[periodsOutBase + index] = period;${d?`
  if (period == ${L}u) {
    atomicAdd(&invalidCountOut[invalidCountOutOffset], 1u);
  }`:``}`}))}return u}validateCalendar(e){let{id:t}=this,{columns:n}=this.props,{calendarUnit:r,interval:i=1}=e.step;o(t,N.includes(r)&&Number.isInteger(i)&&i>=1,`periods.step needs a calendar unit and a positive integer interval`),O(t,e.step),o(t,n!==void 0,`calendar periods need columns`);let a={year:!0,month:r!==`year`,dayOfMonth:[`week`,`day`,`hour`].includes(r),hour:r===`hour`};for(let e of p(n.year))f(e,[`sint32`],`${t} columns.year`);let s=n.year.length;for(let e of[`month`,`dayOfMonth`,`hour`]){let i=n[e];if(a[e]){o(t,i!==void 0,`columns.${e} is required for a ${r} step`);for(let n of p(i))f(n,[`uint32`],`${t} columns.${e}`);l(t,`columns.${e}`,i,s)}}let{origin:c}=e;for(let[e,n,r,i]of[[`year`,c.year,-1e6,1e6],[`month`,c.month??1,1,12],[`day`,c.day??1,1,31],[`hour`,c.hour??0,0,23]])o(t,Number.isInteger(n)&&n>=r&&n<=i,`periods.origin.${e} must be an integer in ${r}..${i}`);return k(t,r,c),s}validateFixed(e){let{id:t}=this,{timestamps:n}=this.props,{width:r,origin:i}=e;o(t,n!==void 0,`fixed periods need timestamps`);for(let e of p(n))f(e,[`uint32x2`],`${t} timestamps`);return o(t,(typeof r==`bigint`||Number.isSafeInteger(r))&&BigInt(r)>=1n&&BigInt(r)<=P,`periods.width must be a positive integer below 2^63`),o(t,typeof i==`bigint`&&i>=F&&i<=P,`periods.origin must be a signed Int64 bigint`),n.length}getInputViews(){let{props:e}=this,{columns:t}=e;return[e.timestamps,e.mask,t?.year,t?.month,t?.dayOfMonth,t?.hour].filter(e=>!!e)}getOutputViews(){let{output:e}=this.props;return[e.periods,e.status?.invalidCount].filter(e=>!!e)}},V=`fn daysFromCivil(year: i32, month: i32, day: i32) -> i32 {
  let adjustedYear = select(year, year - 1, month <= 2);
  let era = select(adjustedYear, adjustedYear - 399, adjustedYear < 0) / 400;
  let yearOfEra = adjustedYear - era * 400;
  let shiftedMonth = (month + 9) % 12;
  let dayOfYear = (153 * shiftedMonth + 2) / 5 + day - 1;
  let dayOfEra = yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear;
  return era * 146097 + dayOfEra - 719468;
}

// Shared uint64 arithmetic uses (high, low); sign-extend before multiplying hours or subtracting.
fn calendarStepWords(step: i32) -> vec2<u32> {
  return vec2<u32>(select(0u, 0xffffffffu, step < 0), bitcast<u32>(step));
}`;export{O as a,k as i,R as n,L as r,B as t};