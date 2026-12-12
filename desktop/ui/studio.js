"use strict";
const $ = id => document.getElementById(id);
const $$ = selector => [...document.querySelectorAll(selector)];
const modes = {
  Ref2VA: ["文字生音视频", "描述角色的声音，并在动作段内写入台词。模型会同时生成说话声与画面。"],
  RefA2V: ["录音驱动视频", "角色跟随驱动录音的原话与节奏。录音较短时，有效时间线会随之缩短。"],
  RefA2VA: ["参考音色说话", "参考录音提供音色；在动作段中填写希望角色说的新台词。"]
};
const labels = {queued:"排队中",running:"生成中",done:"已完成",failed:"失败",cancelled:"已取消",interrupted:"中断"};
const state = {queueWrites:0,mode:"Ref2VA", assets:{}, rows:[{end_frame:89,motion_text:""}], tab:"create",
  jobs:[], current:null, clips:[], lastClip:0, finished:null, settings:null};
const basename = p => String(p || "").split(/[\\/]/).pop();
const field = () => ({RefA2V:"audio_path",RefA2VA:"ref_audio_path"})[state.mode];
function formatBytes(value) {
  if(value<1000)return value+" B";
  if(value<1e6)return (value/1e3).toFixed(2)+" KB";
  if(value<1e9)return (value/1e6).toFixed(2)+" MB";
  return (value/1e9).toFixed(2)+" GB";
}
const pending = new Map();
const cueDrafts=new Map(), stoppingJobs=new Set(), pendingCues=new Set(), retryingJobs=new Set();
const historyPageSize=30;
let historyLimit=historyPageSize;
const number = id => $(id).value.trim() ? Number($(id).value) : NaN;
const active = job => ["running","queued"].includes(job?.status);
const selected = () => state.jobs.find(j=>j.id===state.current);
let loadVersion=0, jobVersion=0, transferVersion=0;
function busyAssets() {return pending.has("reference_image") || (!!field()&&pending.has(field()));}
function controls() {
  const loading=state.inputRequest===loadVersion;
  for(const id of ["quick","generate","export"]) $(id).disabled=loading || !!state.submitting || busyAssets() || !!state.saving;
  const job=selected();
  const stopping=stoppingJobs.has(state.current);
  $("stop").disabled=!active(job) || stopping;
  $("stop").textContent=stopping && active(job)?"停止中":"停止";
  const locked=job?.frames && job.done>=Math.ceil(job.frames/17);
  $("cue").disabled=!$("liveText").value.trim() || pendingCues.has(state.current) || job?.status!=="running" || locked || stopping;
  $("liveText").disabled=!!locked;
  $("liveText").placeholder=locked?"导出范围内的动作已全部开始":"例如，抬起左手并挥手";
}
async function api(path, options={}) {
  const args = {...options};
  if (args.body && !(args.body instanceof FormData)) {
    args.headers = {"Content-Type":"application/json"};
    args.body = JSON.stringify(args.body);
  }
  let r;
  try {r=await fetch("/api/"+path, args);}
  catch(e) {
    if(e.name==="AbortError")throw e;
    throw Error("无法连接本机工作台，请确认程序仍在运行后重试");
  }
  if (!r.ok) {
    const data = await r.json().catch(()=>({}));
    throw Error(typeof data.detail==="string"?data.detail:"操作失败，请检查输入与本机工作台连接");
  }
  return r.json();
}
async function enqueueRequest(path,body) {
  state.queueWrites++;
  try {return await api(path,{method:"POST",body});}
  finally {state.queueWrites--;}
}
function message(text,page=state.tab) {
  const id={create:"notice",jobs:"queueNotice",settings:"settingsNotice"}[page];
  $(id).textContent=text;
}
function act(button, fn) {
  button.addEventListener("click", async () => {
    const page=state.tab;
    button.disabled=true;
    try { await fn(); } catch (e) { message(e.message,page); }
    finally { button.disabled=false; controls(); transferControls(); }
  });
}
const monitor=document.querySelector(".monitor");
const screenBox=monitor.querySelector(".screen");
function fitPreview() {
  if(state.tab!=="create")return;
  if(innerWidth<=760) {
    monitor.style.removeProperty("max-height");
    screenBox.style.removeProperty("--available-height");
    return;
  }
  const top=monitor.getBoundingClientRect().top;
  const room=Math.max(195,Math.floor(document.querySelector("footer").getBoundingClientRect().top-top-10));
  const chrome=monitor.offsetHeight+(monitor.scrollHeight-monitor.clientHeight)-screenBox.offsetHeight;
  monitor.style.maxHeight=room+"px";
  screenBox.style.setProperty("--available-height",Math.max(110,room-chrome-2)+"px");
}
let layoutFrame;
function scheduleLayout() {
  if(layoutFrame)return;
  layoutFrame=requestAnimationFrame(()=>{layoutFrame=null;fitPreview();});
}
const layoutObserver=new ResizeObserver(scheduleLayout);
for(const item of $$("#create .page-title,.draft-strip,#modelWarning,footer,.monitor > :not(.screen)"))layoutObserver.observe(item);
window.addEventListener("scroll",scheduleLayout,{passive:true});
window.addEventListener("resize",scheduleLayout);
function tab(name) {
  if(state.tab==="create" && name!=="create") {flushDraft();state.resumeVideo=!$("video").paused;}
  state.tab=name;
  $$(".page").forEach(el=>el.hidden=el.id!==name);
  $$("nav button").forEach(el=>el.setAttribute("aria-current",el.dataset.tab===name?"page":"false"));
  if(name!=="create") { $("listen").pause(); $("video").pause(); }
  else if(state.resumeVideo) {
    state.resumeVideo=false;
    if($("video").getAttribute("src")) $("video").play().catch(()=>{});
  }
  window.scrollTo(0,0);
  message("");
  fitPreview();
  (name==="settings"?pollDownload():refreshJobs()).catch(e=>message(e.message));
}
function setMode(mode) {
  state.mode=mode;
  $$("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.mode===mode)));
  $("modeHint").textContent=modes[mode][1];
  $("summary").textContent=modes[mode][0];
  $("audioBox").hidden=!field();
  $("audioLabel").textContent=mode==="RefA2V"?"驱动录音（原话）":"音色参考（新台词）";
  showAssets();
}
function showAssets() {
  const img=state.assets.reference_image, audio=state.assets[field()];
  $("imageName").textContent=img?.name||"选择或拖入图片";
  $("audioDrop").querySelector("small").textContent=audio?.duration?"时长 "+audio.duration.toFixed(2)+" 秒 · 点击更换":"WAV、MP3、FLAC 等";
  $("audioName").textContent=audio?.name||"选择或拖入声音";
  $("audioName").title=audio?.name||"";
  $("imageName").title=img?.name||"";
  for(const [file,id] of [[img,"imageName"],[audio,"audioName"]]) {
    $(id).classList.toggle("warn",!!file && !file.url);
    if(file && !file.url) $(id).textContent="素材不可用，请重选 · "+file.name;
  }
  for(const [element,file,clear,kind] of [[$("refThumb"),img,"clearImage","reference_image"],[$("listen"),audio,"clearAudio",field()]]) {
    const checking=pending.has(kind);
    $(clear).hidden=!file&&!checking;
    $(clear).textContent=checking?"取消上传":clear==="clearImage"?"移除图片":"移除录音";
    if(checking) $(clear==="clearImage"?"imageName":"audioName").textContent="正在检查素材…";
    element.hidden=!file?.url;
    if((element.getAttribute("src")||"")!==(file?.url||"")) {
      if(element.pause) element.pause();
      if(file?.url) element.src=file.url;
      else element.removeAttribute("src");
      if(element.load) element.load();
    }
  }
  timing();controls();
}
$("listen").onloadedmetadata=()=>{
  const audio=state.assets[field()], p=$("listen");
  if(audio?.url && !audio.duration && new URL(audio.url,location.href).href===p.currentSrc && Number.isFinite(p.duration)) {
    audio.duration=p.duration;showAssets();
  }
};
function abortUpload(kind) {
  pending.get(kind)?.abort();
  pending.delete(kind);
}
async function upload(file,kind) {
  if(!file || !kind) return;
  loadVersion++;
  const data=new FormData();data.append("file",file);
  abortUpload(kind);
  const controller=new AbortController();
  pending.set(kind,controller);showAssets();message("");
  try {
    const result=await api("media?kind="+kind,{method:"POST",body:data,signal:controller.signal});
    if(pending.get(kind)!==controller) return;
    state.assets[kind]=result;markDraft();
  } catch(e) {
    if(pending.get(kind)===controller && (kind==="reference_image"||kind===field())) message(e.message,"create");
  } finally {
    if(pending.get(kind)===controller) {pending.delete(kind);showAssets();}
  }
}
for(const event of ["dragover","drop"]) document.addEventListener(event,e=>e.preventDefault());
function bindUpload(id,drop,key,clear) {
  $(id).onchange=()=>{upload($(id).files[0],key());$(id).value="";};
  $(drop).ondragover=e=>{e.preventDefault();$(drop).classList.add("over");};
  $(drop).ondragleave=()=>$(drop).classList.remove("over");
  $(drop).ondrop=e=>{
    e.preventDefault();$(drop).classList.remove("over");
    if(e.dataTransfer.files.length!==1) {message("请一次拖入一个素材文件");return;}
    upload(e.dataTransfer.files[0],key());
  };
  $(clear).onclick=()=>{
    const kind=key();loadVersion++;
    if(pending.has(kind)) {abortUpload(kind);showAssets();message("已取消上传");return;}
    delete state.assets[kind];showAssets();markDraft();message("");
  };
}
function segmentFrames(length,last,fps) {
  const tail=last?5:0;
  return 17*Math.floor((Math.floor(length*24/fps)-tail)/17)+tail;
}
function timing() {
  let previous=-1,total=0,error="",invalid=null;
  const fps=number("fps"),trim=number("trim"),boxes=$$(".segment");
  if(!(fps>=.01 && fps<=1000)) {error="源帧率应在 0.01 到 1000 之间";invalid=$("fps");}
  state.rows.forEach((row,i)=>{
    const tail=i===state.rows.length-1?5:0;
    const frames=segmentFrames(row.end_frame-previous,!!tail,fps);
    const ok=Number.isSafeInteger(row.end_frame)&&Number.isSafeInteger(frames)&&frames>=17+tail;
    const box=boxes[i];
    const secondsInput=state.seconds&&box?.querySelector("input");
    if(!error && (!ok || !Number.isSafeInteger(total+frames) || (secondsInput && (!(Number(secondsInput.value)>0) || secondsInput.dataset.invalid)))) {
      error=state.seconds?"第 "+(i+1)+" 段时长无效，请输入有效秒数":"第 "+(i+1)+" 段末帧至少填 "+(previous+Math.ceil((17+tail)*fps/24));
      invalid=box?.querySelector("input");
    }
    if(box) {
      box.querySelector("small").textContent=error?"待调整":(frames/24).toFixed(2)+" 秒";
      box.querySelector("input").setAttribute("aria-invalid",String(box.contains(invalid)));
    }
    if(box)box.dataset.start=total;
    total+=frames;previous=row.end_frame;
  });
  let note="";
  const seconds=state.mode==="RefA2V"&&state.assets.audio_path?.duration;
  if(seconds>0) {
    // The engine rounds up to a whole 32 kHz sample before counting 24 fps frames.
    const raw=seconds*32000;
    const samples=Math.ceil(raw-Number.EPSILON*raw);
    const limit=17*Math.max(1,Math.ceil((Math.ceil(samples*24/32000)-5)/17))+5;
    if(limit<total) {total=limit;note=" · 已按驱动录音缩短";}
  }
  if(!error && (!Number.isSafeInteger(trim)||trim<0||trim>total)) {
    error="导出帧数应为 0 到 "+total+" 的整数";invalid=$("trim");
  }
  const actual=trim||total;
  let omitted=0;
  for(const box of boxes) {
    // The last five frames extend the final active motion. A user trim may still cut within a chunk.
    const skip=!error && Number(box.dataset.start)>=Math.min(actual,total-5);
    box.classList.toggle("skipped",skip);
    if(skip) {omitted++;box.querySelector("small").textContent="不在导出范围";}
  }
  if(omitted)note+=" · 末尾 "+omitted+" 段不导出";
  $("timing").textContent=error||("对齐后 "+total+" 帧"+note+(trim?" · 导出 "+actual+" 帧":"")+" · "+(actual/24).toFixed(2)+" 秒 · 24 fps");
  $("timing").classList.toggle("warn",!!error||omitted>0);
  $("summarySmall").textContent=$("width").value+" × "+$("height").value+" · "+(error?"请检查参数":(actual/24).toFixed(2)+" 秒");
  return {error,invalid};
}
function invalid(el,text) {
  const details=el.closest("details");
  if(details) details.open=true;
  el.focus({preventScroll:true}); el.scrollIntoView({block:"center"}); throw Error(text);
}
function button(text,fn,cls="quiet") {
  const b=document.createElement("button");b.textContent=text;b.className=cls;act(b,fn);return b;
}
function lengths(deleting=-1) {
  if(state.seconds && deleting<0) {
    const result=timing();
    if(result.error && result.invalid!==$("trim"))invalid(result.invalid,result.error);
  }
  return state.rows.map((r,n)=>{
    if(n===deleting)return null;
    const length=r.end_frame-(n?state.rows[n-1].end_frame:-1);
    if(!Number.isSafeInteger(r.end_frame)||!Number.isSafeInteger(length)||length<=0) invalid($$(".segment input")[n],"请先修正第 "+(n+1)+" 段末帧");
    return {length,last:n===state.rows.length-1,motion_text:r.motion_text};
  });
}
function rememberRows() {
  state.previousRows=structuredClone(state.rows);$("undoRows").hidden=false;
  state.previousUnfinished=snapshot().unfinished;
}
function arrange(list,focus,unfinished) {
  const fps=number("fps");
  if(!(fps>=.01 && fps<=1000))invalid($("fps"),"请检查源帧率");
  let end=-1;
  const rows=list.map((r,n)=>{
    const last=n===list.length-1;
    let length=r.length;
    if(r.last!==undefined && r.last!==last) {
      // The five tail frames belong to the end of the video, never to a moved action.
      const chunks=(segmentFrames(length,r.last,fps)-(r.last?5:0))/17;
      if(chunks>=1) length=Math.ceil((17*chunks+(last?5:0))*fps/24);
    }
    if(!Number.isSafeInteger(end+=length)) throw Error("超过有效帧数，请缩短时间线");
    return {end_frame:end,motion_text:r.motion_text};
  });
  rememberRows();state.rows=rows;
  editor(unfinished);markDraft();
  const segment=$$(".segment")[focus];
  if(segment) {
    segment.querySelector("textarea").focus({preventScroll:true});
    const rect=segment.getBoundingClientRect();
    if(rect.top<document.querySelector("header").offsetHeight||rect.bottom>document.querySelector("footer").getBoundingClientRect().top) {
      segment.scrollIntoView({block:"center"});
    }
  }
}
function updateDuration(index,input) {
  const fps=number("fps"),seconds=Number(input.value);
  const tail=index===state.rows.length-1?5:0;
  const chunks=Math.max(1,Math.round((seconds*24-tail)/17));
  const length=Math.ceil((chunks*17+tail)*fps/24);
  const start=index?state.rows[index-1].end_frame+1:0;
  const delta=start+length-1-state.rows[index].end_frame;
  if(!(seconds>0 && fps>=.01 && fps<=1000 && Number.isSafeInteger(state.rows.at(-1).end_frame+delta))) {
    input.dataset.invalid="1";
  } else {
    delete input.dataset.invalid;
    for(let i=index;i<state.rows.length;i++)state.rows[i].end_frame+=delta;
  }
  timing();
}
function editor(unfinished=[]) {
  const root=$("segments");root.replaceChildren();
  $("timelineEnd").hidden=state.rows.length<2;
  state.rows.forEach((row,i)=>{
    const box=document.createElement("div");box.className="segment";
    const boundary=document.createElement("label");boundary.textContent=state.seconds?"时长（秒）":"末帧（含）";
    const end=document.createElement("input");end.type="number";
    end.setAttribute("aria-label","第 "+(i+1)+" 段"+boundary.textContent);
    if(state.seconds) {
      const length=row.end_frame-(i?state.rows[i-1].end_frame:-1);
      end.min=".01";end.step="any";
      end.value=(segmentFrames(length,i===state.rows.length-1,number("fps"))/24).toFixed(2);
      if(unfinished[i]!=null){end.value=unfinished[i];end.dataset.invalid="1";}
      end.oninput=()=>updateDuration(i,end);
      end.onchange=()=>{
        if(end.dataset.invalid)return;
        const actual=row.end_frame-(i?state.rows[i-1].end_frame:-1);
        end.value=(segmentFrames(actual,i===state.rows.length-1,number("fps"))/24).toFixed(2);
      };
    } else {
      end.min=0;end.value=row.end_frame??"";
      end.oninput=()=>{row.end_frame=end.value===""?null:Number(end.value);timing();};
    }
    boundary.append(end,document.createElement("small"));
    const motion=document.createElement("label");motion.textContent="片段 "+(i+1)+" · 动作与台词";
    const text=document.createElement("textarea");text.rows=3;text.value=row.motion_text;
    text.placeholder="她微笑着说 <d>[Chinese] 你好，欢迎回来。</d>";
    text.oninput=()=>row.motion_text=text.value;motion.append(text);
    const tools=document.createElement("div");tools.className="tools";
    tools.append(button("插入台词",()=>{
      const start=text.selectionStart,stop=text.selectionEnd,open="<d>[Chinese] ";
      const phrase=text.value.slice(start,stop)||"在这里写台词";
      text.setRangeText(open+phrase+"</d>",start,stop);text.focus();
      text.setSelectionRange(start+open.length,start+open.length+phrase.length);
      text.dispatchEvent(new Event("input",{bubbles:true}));
    },"text insert"));
    function swap(n){const d=lengths();[d[i],d[n]]=[d[n],d[i]];arrange(d,n);}
    if(i) tools.append(button("上移",()=>swap(i-1),"text"));
    if(i<state.rows.length-1) tools.append(button("下移",()=>swap(i+1),"text"));
    tools.append(button("复制",()=>{const d=lengths();d.splice(i+1,0,{...d[i]});arrange(d,i+1);},"text"));
    if(state.rows.length>1) tools.append(button("删除",()=>{
      const prior=i?state.rows[i-1].end_frame:-1;
      const invalid=!Number.isSafeInteger(row.end_frame)||row.end_frame<=prior;
      if((invalid && i!==state.rows.length-1) || state.rows.some((r,n)=>n!==i && r.end_frame==null)) {
        rememberRows();state.rows.splice(i,1);editor();markDraft();return;
      }
      // Invalid seconds retain the previous numeric boundary. Remove only
      // the chosen draft value, and transfer the tail to the new last row.
      const unfinished=snapshot().unfinished;
      unfinished?.splice(i,1);
      const d=lengths(i);d.splice(i,1);arrange(d,Math.min(i,d.length-1),unfinished);
    },"text"));
    box.append(boundary,motion,tools);root.append(box);
  });
  timing();
}
function payload(quick=false) {
  if(busyAssets()) throw Error("请等待素材检查完成");
  if(!state.assets.reference_image?.url) invalid($("image"),"请选择一张角色参考图");
  if(field()&&!state.assets[field()]?.url) invalid($("audio"),"请选择"+$("audioLabel").textContent);
  if(!$("prompt").value.trim()) invalid($("prompt"),"请填写角色与场景描述");
  const rows=quick?state.rows.slice(0,1):state.rows;
  rows.forEach((r,i)=>{if(!r.motion_text.trim()) invalid($$(".segment textarea")[i],"请填写第 "+(i+1)+" 段动作或台词");});
  for(const id of ["width","height"]) {
    const v=number(id);
    if(!Number.isInteger(v)||v<32||v>4096||v%32) invalid($(id),"宽高须为 32 到 4096 的 32 倍数");
  }
  if(!Number.isSafeInteger(number("seed"))||number("seed")<0) invalid($("seed"),"种子须为 0 至 9007199254740991 的整数");
  const {error,invalid:target}=timing();
  if(!quick&&error) invalid(target,error);
  const task={task:state.mode,reference_image:[state.assets.reference_image.path],global_text:$("prompt").value.trim(),
    segments:rows.map(r=>({...r})),seed:number("seed"),output_frames:number("trim"),
    width:number("width"),height:number("height"),fps:number("fps"),preview:$("preview").checked};
  if(field()) task[field()]=state.assets[field()].path;
  if(state.sampleId)task.sample_id=state.sampleId;
  task.asset_names=Object.fromEntries(Object.entries(state.assets).filter(([k])=>k==="reference_image"||k===field()).map(([k,v])=>[k,v.name]));
  task.asset_hashes=Object.fromEntries(Object.keys(task.asset_names)
    .filter(k=>state.assets[k].sha256).map(k=>[k,state.assets[k].sha256]));
  return task;
}
const fields={prompt:"global_text",width:"width",height:"height",seed:"seed",trim:"output_frames",fps:"fps"};
function snapshot() {
  const draft={mode:state.mode,assets:state.assets,rows:state.rows,preview:$("preview").checked,seconds:!!state.seconds,
    values:Object.fromEntries(Object.keys(fields).map(id=>[id,$(id).value]))};
  if(state.sampleId)draft.sample_id=state.sampleId;
  if(state.seconds)draft.unfinished=$$(".segment input").map(e=>e.dataset.invalid?e.value:null);
  return draft;
}
const emptyDraft=structuredClone(snapshot());
const autosave={revision:null,dirty:false,writing:null,timer:null,conflict:false};
function markDraft() {
  loadVersion++;
  controls();
  autosave.dirty=true;
  if(autosave.conflict)return;
  $("draftState").textContent="草稿待保存";
  clearTimeout(autosave.timer);
  autosave.timer=setTimeout(flushDraft,300);
}
function draftError(e) {
  autosave.conflict=e.message.includes("另一窗口");
  $("draftState").textContent=autosave.conflict?"另一窗口已更新草稿，自动保存已暂停":autosave.revision===null?"草稿未读取，请检查连接":"草稿未保存，请检查连接或素材";
  $("recoverDraft").textContent=autosave.conflict?"载入最新草稿":autosave.revision===null?"重试读取":"重试保存";
  $("recoverDraft").hidden=false;
}
async function writeDraft() {
  while(autosave.dirty && !autosave.conflict) {
    autosave.dirty=false;
    const body={revision:autosave.revision,draft:snapshot()};
    try {
      const saved=await api("draft",{method:"PUT",body,keepalive:JSON.stringify(body).length<15000});
      autosave.revision=saved.revision;
      $("recoverDraft").hidden=true;
      $("draftState").textContent=autosave.dirty?"草稿待保存":"草稿已保存在本机";
    } catch(e) {
      autosave.dirty=true;
      draftError(e);break;
    }
  }
}
function flushDraft() {
  if(autosave.writing)return autosave.writing;
  if(autosave.revision===null||!autosave.dirty||autosave.conflict)return;
  clearTimeout(autosave.timer);
  autosave.writing=writeDraft().finally(()=>{autosave.writing=null;});
  return autosave.writing;
}
async function initDraft(recover=false) {
  const version=loadVersion;
  const data=await api("draft");
  if(recover && version!==loadVersion) {message("已保留刚才的编辑，请再次重试");return;}
  if((autosave.dirty || pending.size) && data.draft && !autosave.conflict) {
    draftError(Error("另一窗口已有草稿"));return;
  }
  const replace=autosave.conflict && recover;
  if(replace) {
    state.undo=structuredClone(snapshot());$("undo").hidden=false;
    autosave.dirty=autosave.conflict=false;
  }
  autosave.revision=data.revision;
  $("recoverDraft").hidden=true;
  if(replace || (data.draft && !autosave.dirty)) {
    putDraft(data.draft||structuredClone(emptyDraft),true);
    $("draftState").textContent="已恢复本机草稿";
    if(replace)message("已载入最新草稿。可撤销载入，找回本窗口的编辑");
  } else if(autosave.dirty)await flushDraft();
  else $("draftState").textContent="编辑内容自动保存在本机";
}
act($("recoverDraft"),async()=>{
  if(autosave.conflict||autosave.revision===null)await initDraft(true);
  else await flushDraft();
});
window.addEventListener("pagehide",flushDraft);
document.addEventListener("visibilitychange",()=>{if(document.hidden)flushDraft();});
document.querySelector(".editor").addEventListener("focusout",flushDraft);
document.querySelector(".editor").addEventListener("input",e=>{
  if(e.target.type==="file")return;
  loadVersion++;
  if(e.target.closest(".segment"))$("undoRows").hidden=true;
  markDraft();
});
function timelineUnit(seconds) {
  state.seconds=seconds;
  $("seconds").setAttribute("aria-pressed",String(seconds));
  $("seconds").textContent=seconds?"按帧编辑":"按秒编辑";
  $("durationHint").textContent=seconds?"输入每段时长，自动对齐至最接近的可用时长，后续片段随之移动。":"末帧从 0 开始计数。每段按 17 帧对齐，最后一段另加 5 帧。";
}
function putDraft(draft,initial=false) {
  for(const kind of pending.keys())abortUpload(kind);
  if(!initial)loadVersion++;
  state.assets=draft.assets;state.rows=draft.rows;state.sampleId=draft.sample_id;
  for(const [id,value] of Object.entries(draft.values)) $(id).value=value;
  $("preview").checked=draft.preview;
  const size=$("width").value+"x"+$("height").value;
  $("canvas").value=[...$("canvas").options].some(o=>o.value===size)?size:"custom";
  timelineUnit(!!draft.seconds);$("undoRows").hidden=true;
  editor(draft.unfinished);setMode(draft.mode);
  if(!initial){tab("create");markDraft();}
  if(Object.values(state.assets).some(a=>!a.url))message("部分素材已移动或无法解码，请重新选择","create");
}
function restore(task) {
  const assets={};
  for(const k of ["reference_image","ref_audio_path","audio_path"]) {
    const p=Array.isArray(task[k])?task[k][0]:task[k];
    if(p) assets[k]={path:p,name:task.asset_names?.[k]||basename(p),url:task.asset_urls?.[k]||null,
      sha256:task.asset_hashes?.[k],duration:task.asset_durations?task.asset_durations[k]:task.audio_duration};
  }
  const values={};
  for(const [id,key] of Object.entries(fields)) values[id]=task[key]??({seed:42,trim:0,fps:24})[id]??"";
  state.undo=snapshot();$("undo").hidden=false;
  putDraft({assets,values,preview:task.preview!==false,rows:task.segments.map(s=>({...s})),mode:task.task,sample_id:task.sample_id});
}
function resetVideo() {
  const v=$("video");v.pause();v.removeAttribute("src");v.removeAttribute("poster");v.load();v.hidden=true;
  $("retryVideo").hidden=true;
  $("emptyScreen").hidden=true;
  $("downloadVideo").hidden=true;$("downloadVideo").removeAttribute("href");
}
function watch(id) {
  jobVersion++;
  state.resumeVideo=false;state.current=id;state.lastClip=0;state.clips=[];state.finished=null;
  resetVideo();
  $("emptyScreen").hidden=false;$("placeholder").textContent=id?"正在读取任务":"首个有声片段将在这里播放";
  $("stage").textContent=id?"正在获取进度":"尚未加入任务";$("percent").textContent="";$("progress").value=0;
  $("playState").textContent=id?"载入中":"等待生成";$("watchInfo").hidden=true;
  $("progressHint").hidden=true;
  $("live").hidden=true;$("liveText").value=cueDrafts.get(id)||"";
  $("followRunning").hidden=true;
  controls();
}
function play(url,autoplay) {
  const v=$("video");
  $("emptyScreen").hidden=true;v.hidden=false;
  if(!v.getAttribute("poster")) v.poster="/api/jobs/"+state.current+"/poster";
  v.src=url;
  if(autoplay && $("listen").paused) v.play().catch(()=>{if(v.getAttribute("src")===url) $("playState").textContent="点击播放";});
}
function nextClip() {
  if(state.tab==="create"&&state.clips.length)play(state.clips.shift(),true);
  else if(state.clips.length) {state.resumeVideo=false;$("video").removeAttribute("src");}
}
$("video").onended=nextClip;
$("listen").onplay=()=>{state.resumeVideo=false;$("video").pause();};
$("video").onplay=()=>$("listen").pause();
act($("retryVideo"),async()=>{
  if(!state.current)return;
  state.finished=null;
  await refreshJobs();
});
$("video").onerror=()=>{
  if(!$("video").getAttribute("src")) return;
  if(state.clips.length && state.tab==="create") {nextClip();return;}
  const v=$("video");
  v.pause();v.removeAttribute("src");v.hidden=true;
  $("emptyScreen").hidden=false;
  $("retryVideo").hidden=active(selected());
  $("placeholder").textContent=active(selected())?"片段暂时无法播放，等待下一段":"预览失败，可重新加载或保存到本机播放";
};
function jobLength(job,detail=false) {
  const partial=["cancelled","failed","interrupted"].includes(job.status);
  const count=partial?job.saved_frames:job.saved_frames||job.frames;
  if(!count)return job.frames && partial?"计划 "+job.frames+" 帧":"";
  return (partial?"已保存 ":"")+(detail||partial?count+" 帧 · ":"")+(count/24).toFixed(2)+" 秒";
}
function elapsedLabel(seconds) {
  const mins=Math.floor(seconds/60);
  return String(mins).padStart(2,"0")+":"+String(seconds%60).padStart(2,"0");
}
async function refreshJobs() {
  const version=++jobVersion;
  const rows=await api("jobs");
  if(version!==jobVersion) return;
  state.jobs=rows;
  const liveIds=new Set(rows.filter(active).map(j=>j.id));
  for(const id of cueDrafts.keys())if(!liveIds.has(id))cueDrafts.delete(id);
  for(const id of stoppingJobs)if(!liveIds.has(id))stoppingJobs.delete(id);
  for(const j of rows)if(active(j)&&j.message?.startsWith("正在停止"))stoppingJobs.add(j.id);
  if(state.current && !selected())watch(null);
  const running=rows.find(j=>j.status==="running")||rows.filter(active).at(-1);
  const waiting=rows.filter(j=>j.status==="queued").length;
  const count=rows.filter(active).length;
  $("jobCount").textContent=count;$("jobCount").hidden=!count;
  $("activeJobs").hidden=!count&&$("filter").value!=="active";
  $("queueStat").textContent=rows.length+" 条任务 · "+(count-waiting)+" 生成中 · "+waiting+" 排队中";
  $("followRunning").hidden=!running||running.id===state.current;
  if(running) $("followRunning").textContent="查看"+(running.status==="running"?"正在生成":"排队中")+"的任务 "+running.id.slice(0,8);
  if(!state.current) {
    if(running) {watch(running.id);return refreshJobs();}
  }
  if(state.tab==="jobs") renderJobs();
  controls();
  if(state.tab!=="create") return;
  const job=selected(),id=state.current;
  if(!job) return;
  $("stage").textContent=active(job)&&stoppingJobs.has(id)?"正在停止并保存已完成部分":job.message;
  const elapsed=job.started?Math.max(0,Math.floor(Date.now()/1000-job.started)):0;
  $("playState").textContent=(job.recovering?"恢复中":labels[job.status]||job.status)+(job.status==="running"&&job.started?" · "+elapsedLabel(elapsed):"");
  $("watchInfo").hidden=false;
  $("watchInfo").textContent=[modes[job.mode]?.[0],job.width+" × "+job.height,jobLength(job,true),"任务 "+id.slice(0,8)].filter(Boolean).join(" · ");
  $("progress").max=job.total||1;
  if(job.status==="running"&&!job.total)$("progress").removeAttribute("value");
  else $("progress").value=job.done||0;
  const position=rows.filter(j=>j.status==="queued").reverse().findIndex(j=>j.id===id);
  const hint=job.status==="queued"?"排队位置 "+(position+1)+" / "+waiting:
    job.status==="running"&&!job.total&&elapsed>=8&&!stoppingJobs.has(id)?"首次加载模型和编译加速内核可能需要几分钟，可继续编辑或查看队列。":"";
  $("progressHint").hidden=!hint;$("progressHint").textContent=hint;
  const rate=job.playable&&job.elapsed?" · "+(job.playable/job.elapsed).toFixed(2)+" 帧/秒":"";
  $("percent").textContent=job.total?job.done+" / "+job.total+" 块"+rate:"";
  $("live").hidden=job.status!=="running"||stoppingJobs.has(id);
  if(job.recovering) {
    $("placeholder").textContent="正在检查中断任务的录像…";
    state.finished=null;
    return;
  }
  if(active(job)) {
    $("placeholder").textContent=job.status==="queued"?"已排队，等待前面的任务完成":job.preview===0?"已关闭实时预览，完成后可播放成片":"正在准备首个有声片段";
    if(state.clips.length && (!$("video").getAttribute("src")||$("video").ended))nextClip();
    if(job.status!=="running" || job.preview===0 || job.playable<=state.lastClip) return;
    const list=await api("jobs/"+id+"/clips?after="+state.lastClip);
    if(version!==jobVersion || state.tab!=="create") return;
    for(const n of list) if(n>state.lastClip){state.clips.push("/api/jobs/"+id+"/video?frame="+n);state.lastClip=n;}
    if(state.clips.length>256)state.clips.splice(0,state.clips.length-256);
    if(!$("video").getAttribute("src")||$("video").ended) nextClip();
  } else if(state.finished!==id) {
    state.clips=[];
    let present=false;
    const url="/api/jobs/"+id+"/video";
    if(job.output) {
      const r=await fetch(url,{method:"HEAD",cache:"no-store"}).catch(()=>null);
      if(version!==jobVersion) return;
      if(!r||(!r.ok && r.status!==404)) {
        $("placeholder").textContent="暂时无法读取视频，正在自动重试…";
        $("emptyScreen").hidden=!$("video").hidden;
        return;
      }
      present=r.ok;
    }
    resetVideo();
    if(present) {
      play(url,false);
      const a=$("downloadVideo"),partial=job.status!=="done";
      a.href=url;a.download=basename(job.output).replace(/(?:\.partial)?\.mp4$/i,partial?".partial.mp4":".mp4");
      a.textContent=partial?"保存已生成部分":"保存视频";a.hidden=false;
    } else {
      $("emptyScreen").hidden=false;
      $("placeholder").textContent=job.status==="done"?"成片已被移动或删除":"本次没有可播放的片段";
      $("retryVideo").hidden=!job.output;
    }
    state.finished=id;
  }
}
async function cancel(id) {
  if(stoppingJobs.has(id))return;
  stoppingJobs.add(id);controls();
  try {
    await api("jobs/"+id+"/cancel",{method:"POST"});
    message("已请求停止任务 "+id.slice(0,8));
  } catch(e) {stoppingJobs.delete(id);throw e;}
  finally {await refreshJobs();}
}
function renderJobs() {
  const root=$("jobRows"),query=$("search").value.trim().toLowerCase();
  const filter=$("filter").value;
  $("activeJobs").textContent=filter==="active"?"显示全部":"仅看进行中";
  const matches=state.jobs.filter(j=>(!filter||filter===j.status||(filter==="active"&&active(j)))&&
    (!query||[j.id,j.image_name,j.audio_name,j.sample_id,basename(j.output),j.message,labels[j.status],j.mode,modes[j.mode]?.[0],j.seed??42,
      new Date(j.created*1000).toLocaleString()].join(" ").toLowerCase().includes(query)));
  const jobs=matches.slice(0,historyLimit);
  $("moreJobs").hidden=jobs.length===matches.length;
  $("moreJobs").textContent="显示更多（已显示 "+jobs.length+" / "+matches.length+"）";
  const keep=new Set(jobs.map(j=>j.id));
  for(const row of [...root.children]) if(!keep.has(row.dataset.id)) row.remove();
  if(!jobs.length) {
    const e=document.createElement("p");e.className="empty";
    e.textContent=state.jobs.length?"没有符合条件的任务":"还没有任务。回到生成工作台，试试载入官方示例。";
    root.append(e);return;
  }
  jobs.forEach((j,index)=>{
    let row=$("job-"+j.id);
    if(!row) {
      row=document.createElement("div");row.className="job";row.id="job-"+j.id;row.dataset.id=j.id;
      const text=document.createElement("div");text.className="job-text";
      text.append(document.createElement("strong"),document.createElement("small"));
      const actions=document.createElement("div");actions.className="button-row";
      row.append(text,actions);root.insertBefore(row,root.children[index]||null);
    }
    if(j.status==="done"&&!row.querySelector("img")) {
      const img=document.createElement("img");img.alt="";img.loading="lazy";img.onerror=()=>img.hidden=true;
      img.src="/api/jobs/"+j.id+"/poster";row.prepend(img);
    }
    if(root.children[index]!==row)root.insertBefore(row,root.children[index]||null);
    const title=(modes[j.mode]?.[0]||"生成任务")+" · "+(j.recovering?"恢复中":labels[j.status]||j.status)+(j.status==="running"&&j.total?" "+j.done+"/"+j.total:"");
    const details=[new Date(j.created*1000).toLocaleString(),j.width+" × "+j.height,"种子 "+(j.seed??42),
      jobLength(j),j.image_name,j.sample_id,j.audio_name,j.id.slice(0,8),j.status==="done"?"":j.message].filter(Boolean).join(" · ");
    const heading=row.querySelector("strong"),info=row.querySelector("small");
    if(heading.textContent!==title)heading.textContent=title;
    if(info.textContent!==details)info.textContent=details;
    const actions=row.querySelector(".button-row");
    const stopping=active(j)&&stoppingJobs.has(j.id);
    const retrying=retryingJobs.has(j.id);
    const stage=j.recovering?"recovering":stopping?"stopping":retrying?"retrying":j.status;
    if(row.dataset.status===stage) return;
    row.dataset.status=stage;
    actions.replaceChildren(button("查看",async()=>{
      watch(j.id);tab("create");await refreshJobs();$("video").closest("aside").scrollIntoView({block:"nearest"});
    }),button("复用参数",async()=>{
      const v=++loadVersion,detail=await api("jobs/"+j.id);
      if(v!==loadVersion)return;
      restore(detail.input);message("已载入参数，生成时使用当前模型及输出设置");
    }));
    if(active(j)){
      const stop=button(stopping?"停止中":"取消",()=>cancel(j.id),"text");
      stop.disabled=!!stopping;actions.append(stop);
    }
    if(!j.recovering && ["failed","cancelled","interrupted"].includes(j.status)) {
      const retry=button(retrying?"重试中":"重试",async()=>{
        if(retryingJobs.has(j.id))return;
        retryingJobs.add(j.id);
        retry.textContent="重试中";
        try {
          const data=await api("jobs/"+j.id);
          const result=await enqueueRequest("jobs",data.input);
          if(!active(selected()))watch(result.id);
          $("filter").value="";$("search").value="";message("已使用当前模型及输出设置重试");
          await refreshJobs();
        } finally {
          retryingJobs.delete(j.id);
          retry.textContent="重试";
          if(state.tab==="jobs")renderJobs();
        }
      },"text");
      retry.disabled=retrying;
      actions.append(retry);
    }
  });
}
let checkVersion=0;
async function checkModel() {
  const version=++checkVersion;
  try {
    const result=await api("model-status");
    if(version===checkVersion)$("modelWarning").hidden=result.has_config;
  } catch { /* A failed connection should not be reported as missing weights. */ }
}
$("setupModel").onclick=()=>{
  tab("settings");
  if($("settingsLoading").hidden)$("modelDir").focus();
};
const settingFields={model_dir:"modelDir",output_dir:"outputDir",download_dir:"downloadDir",
  precision:"precision",resident_gib:"resident",fast_weights:"fastWeights",fp8_gemm:"fp8Gemm"};
function readSetting(key) {
  const el=$(settingFields[key]);
  if(el.type==="checkbox")return el.checked;
  return el.type==="number"?number(el.id):el.value;
}
function settingsDirty() {
  return !!state.settings && Object.keys(settingFields).some(k=>readSetting(k)!==state.settings[k]);
}
let downloadCheckVersion=0;
function resetDownloadCheck() {
  downloadCheckVersion++;
  $("downloadSize").textContent="点击检查文件，查看还需下载的体积。";
}
function writeSetting(key,value) {
  const el=$(settingFields[key]);
  if(key==="download_dir" && el.value!==value)resetDownloadCheck();
  if(el.type==="checkbox")el.checked=value;else el.value=value;
}
function fillSettings(s) {
  state.settings=s;
  for(const key of Object.keys(settingFields))writeSetting(key,s[key]);
  $("save").textContent="保存设置";$("reloadSettings").hidden=true;
}
async function persistSettings(activate=null) {
  const previous=state.settings;
  if(!previous||state.writingSettings)return;
  const keys=Object.keys(settingFields);
  const original=Object.fromEntries(keys.map(k=>[k,readSetting(k)]));
  const changes=activate||Object.fromEntries(keys.filter(k=>original[k]!==previous[k]).map(k=>[k,original[k]]));
  state.writingSettings=true;
  for(const id of ["save","applyDownload","reloadSettings"])$(id).disabled=true;
  try {
    const body={...changes,previous};
    if(activate)body.activate_download=state.transfer?.id??null;
    const saved=await api("settings",{method:"PUT",body});
    // Merge unrelated changes from other windows without replacing later input.
    for(const k of keys) {
      if(readSetting(k)===original[k] && (k in changes || original[k]===previous[k]))writeSetting(k,saved[k]);
    }
    state.settings=saved;
    const dirty=settingsDirty();
    $("reloadSettings").hidden=true;
    $("save").textContent=dirty?"保存设置 *":"保存设置";
    const result=activate?"已启用 "+saved.precision:"设置已保存";
    message(result+(dirty?"，其余修改仍需保存":"，新任务将使用这些设置"),"settings");
    checkModel();transferControls();
  } catch(e) {
    if(e.message.includes("另一窗口"))$("reloadSettings").hidden=false;
    if(activate)await pollDownload().catch(()=>{});
    throw e;
  } finally {
    state.writingSettings=false;
    for(const id of ["save","applyDownload","reloadSettings"])$(id).disabled=false;
  }
}
async function save() {
  for(const id of ["modelDir","outputDir","downloadDir"]) if(!$(id).value.trim()) invalid($(id),"目录不能为空");
  const budget=number("resident");
  if(budget!==-1 && !(budget>=0&&budget<=256)) invalid($("resident"),"显存预算请填 -1 或 0 到 256 GiB");
  await persistSettings();
}
act($("reloadSettings"),async()=>{
  if(!confirm("载入最新设置会替换本窗口尚未保存的修改，是否继续？"))return;
  const grid=document.querySelector(".settings-grid");
  grid.inert=true;
  try {
    fillSettings(await api("settings"));checkModel();transferControls();
    message("已载入本机最新设置","settings");
  } finally {grid.inert=false;}
});
document.querySelector(".settings-grid").addEventListener("input",e=>{
  if(e.target.id==="downloadMode")return;
  $("save").textContent=settingsDirty()?"保存设置 *":"保存设置";message("","settings");
});
function transferControls() {
  const d=state.transfer||{};
  const busy=["running","pausing"].includes(d.state)||!!state.starting;
  $("check").disabled=busy||!!state.checkingFiles;
  for(const id of ["fetch","repair","downloadMode","downloadDir"]) $(id).disabled=busy;
  document.querySelector('[data-browse="downloadDir"]').disabled=busy;
  $("pause").disabled=d.state!=="running"||state.pausing;
  $("pause").textContent=d.state==="pausing"?"正在暂停…":d.state==="running"&&d.verify?"暂停校验":"暂停下载";
  const same=d.precision===$("downloadMode").value && d.destination===$("downloadDir").value.trim();
  $("fetch").textContent=same&&d.state==="paused"&&!d.verify?"继续下载":"下载缺少文件";
  $("repair").textContent=same&&d.state==="paused"&&d.verify?"继续校验":"校验并修复";
  $("applyDownload").hidden=busy || d.state!=="done" || !d.path || !same;
}
async function pollDownload() {
  const v=++transferVersion,d=await api("download");
  if(v!==transferVersion)return;
  if(state.transfer && state.transfer.id!==d.id)resetDownloadCheck();
  state.transfer=d;
  $("downloadProgress").max=d.total||1;$("downloadProgress").value=d.done;
  const context=d.destination && ($("downloadMode").value!==d.precision || d.destination!==$("downloadDir").value.trim())?"上次任务 · "+d.destination+" · ":"";
  $("downloadStatus").textContent=d.state==="idle"?"":context+d.precision+" · "+d.file+(d.total?" · "+formatBytes(d.done)+" / "+formatBytes(d.total):"");
  transferControls();
}
$$("nav button").forEach(b=>b.onclick=()=>{loadVersion++;tab(b.dataset.tab);});
$$("[data-mode]").forEach(b=>b.onclick=()=>{loadVersion++;setMode(b.dataset.mode);markDraft();message("");});
bindUpload("image","imageDrop",()=>"reference_image","clearImage");bindUpload("audio","audioDrop",field,"clearAudio");
act($("seconds"),()=>{
  const result=timing();
  if(result.error && result.invalid!==$("trim"))invalid(result.invalid,result.error);
  timelineUnit(!state.seconds);editor();markDraft();
});
act($("undoRows"),()=>{
  if(!state.previousRows)return;
  state.rows=state.previousRows;state.previousRows=null;$("undoRows").hidden=true;
  editor(state.previousUnfinished);state.previousUnfinished=null;
  markDraft();message("已恢复上一次操作前的时间线");
});
act($("newDraft"),()=>{
  state.undo=structuredClone(snapshot());$("undo").hidden=false;
  if(!active(selected()))watch(null);
  putDraft(structuredClone(emptyDraft));message("已新建草稿，可撤销载入恢复之前的内容");
});
act($("followRunning"),async()=>{
  const running=state.jobs.find(j=>j.status==="running")||state.jobs.filter(active).at(-1);
  if(running){watch(running.id);await refreshJobs();}
});
function appendSegment() {
  const fps=number("fps");
  if(!(fps>=.01&&fps<=1000)) invalid($("fps"),"请先填写有效的源帧率");
  const d=lengths();
  d.push({length:Math.ceil(90*fps/24),motion_text:""});arrange(d,d.length-1);
}
act($("add"),appendSegment);
act($("addEnd"),appendSegment);
$("toFirst").onclick=()=>{
  const first=$$(".segment textarea")[0];
  first.focus({preventScroll:true});
  $("segments").closest(".card").scrollIntoView({block:"start"});
};
$("canvas").onchange=()=>{if($("canvas").value!=="custom")[$("width").value,$("height").value]=$("canvas").value.split("x");timing();};
for(const id of ["width","height","fps","trim"]) $(id).oninput=()=>{if(["width","height"].includes(id))$("canvas").value="custom";
  if(id==="fps" && state.seconds) {
    const unfinished=snapshot().unfinished;
    if(unfinished.every(v=>v===null))timelineUnit(false);
    editor(unfinished);
  } else timing();
};
async function submit(quick) {
  const task=payload(quick);
  if(quick) {
    // Find the closest aspect among the small 32-aligned canvases.
    const w=task.width/32,h=task.height/32;
    let best=Infinity;
    for(let x=Math.min(6,w);x<=Math.min(w,10);x++) {
      for(let y=Math.min(6,h);y<=Math.min(h,10);y++) {
        if(x*y>64)continue;
        const score=Math.abs(Math.log((x*h)/(y*w)))+(64-x*y)*.0001;
        if(score<best){task.width=x*32;task.height=y*32;best=score;}
      }
    }
    task.fps=24;task.segments=[{...task.segments[0],end_frame:21}];task.output_frames=0;
  }
  state.submitting=true;controls();message(quick?"正在提交 22 帧试片…":"正在提交生成任务…");
  try {
    const result=await enqueueRequest("jobs",task);
    if(!active(selected()))watch(result.id);
    message((quick?"22 帧试片":"任务 "+result.id.slice(0,8))+"已入队"+(result.id!==state.current?"，保留当前预览":""));
    await refreshJobs();
    if(innerWidth<=760 && state.tab==="create") $("video").closest("aside").scrollIntoView({block:"start"});
  } finally {state.submitting=false;controls();}
}
act($("generate"),()=>submit(false));
act($("quick"),()=>submit(true));
act($("stop"),()=>cancel(state.current));
$("liveText").oninput=()=>{
  if($("liveText").value)cueDrafts.set(state.current,$("liveText").value);
  else cueDrafts.delete(state.current);
  controls();
};
$("liveText").onkeydown=e=>{if(e.key==="Enter"&&!e.isComposing)$("cue").click();};
act($("cue"),async()=>{
  const id=state.current,text=$("liveText").value;
  pendingCues.add(id);
  try {
    const r=await api("jobs/"+id+"/cue",{method:"POST",body:{text}});
    if(cueDrafts.get(id)===text)cueDrafts.delete(id);
    if(state.current===id) {
      if($("liveText").value===text)$("liveText").value="";
      message("已排入动作，从第 "+r.frame+" 帧开始");
    }
  } finally {pendingCues.delete(id);}
});
act($("openOutput"),()=>api("open",{method:"POST",body:{folder:"output",job:state.current}}));
function loadInput(button, load) {
  act(button,async()=>{
    const version=++loadVersion;
    state.inputRequest=version;controls();
    try {await load(version);}
    finally {if(state.inputRequest===version)state.inputRequest=null;}
  });
}
loadInput($("manifest"),async v=>{
  const r=await api("choose",{method:"POST",body:{kind:"manifest"}});
  if(!r.path || v!==loadVersion)return;
  const result=await api("manifest",{method:"POST",body:{path:r.path}});
  if(v!==loadVersion)return;
  if(result.tasks.length===1){restore(result.tasks[0]);message("已载入清单");return;}
  const items=result.tasks.slice(0,3).map((task,i)=>{
    const name=String(task.sample_id||basename(task.reference_image[0])).slice(0,48);
    return (i+1)+". "+name+" · "+modes[task.task][0]+" · "+task.width+" × "+task.height+" · "+(task.effective_frames/24).toFixed(2)+" 秒";
  });
  if(result.tasks.length>items.length)items.push("另有 "+(result.tasks.length-items.length)+" 条任务");
  if(confirm("将清单中的 "+result.tasks.length+" 条任务加入队列？\n\n"+items.join("\n"))) {
    const batch=await enqueueRequest("manifest",{path:r.path,enqueue:true,snapshot:result.snapshot});
    $("filter").value="";$("search").value="";historyLimit=historyPageSize;tab("jobs");
    message("已添加 "+batch.ids.length+" 条任务","jobs");
  }
});
loadInput($("example"),async v=>{
  message("正在准备示例素材…");let task;
  try {task=await api("example",{method:"POST",body:{task:state.mode}});}
  catch(e){if(v===loadVersion)throw e;return;}
  if(v!==loadVersion){if($("notice").textContent==="正在准备示例素材…")message("已保留刚才的编辑内容","create");return;}
  restore(task);message("示例已载入，可直接生成或修改动作");
});
act($("undo"),()=>{putDraft(state.undo);state.undo=null;$("undo").hidden=true;message("已恢复载入前的内容");});
async function saveNative(saveFile,value) {
  if(state.saving) return;
  state.saving=true;controls();
  try {
    const name=await saveFile(value);
    message(name?"已保存 "+name:"已取消保存");
  } catch(e) {message("保存失败，请检查路径和磁盘空间。"+e.message);}
  finally {state.saving=false;controls();}
}
$("downloadVideo").onclick=e=>{
  const save=window.pywebview?.api?.save_video;
  if(save) {e.preventDefault();saveNative(save,state.current);}
};
act($("export"),async()=>{
  const input=payload();
  state.saving=true;controls();
  let task;
  try {task=await api("manifest/export",{method:"POST",body:input});}
  finally {state.saving=false;controls();}
  const save=window.pywebview?.api?.save_manifest;
  if(save)return saveNative(save,task);
  const url=URL.createObjectURL(new Blob([JSON.stringify([task],null,2)],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download="realita-manifest.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
});
act($("save"),save);
act($("unload"),async()=>{await api("unload",{method:"POST"});message("模型已释放");});
function writingData() {
  return state.saving || state.writingSettings || state.submitting || state.queueWrites>0 ||
    retryingJobs.size>0 || state.starting || state.pausing;
}
window.addEventListener("beforeunload",e=>{
  if(!state.closed && !state.closing && (writingData() || settingsDirty() ||
      autosave.dirty || autosave.writing || pending.size)) {
    e.preventDefault();
    e.returnValue=true;
  }
});
async function exitStudio(fromButton=false) {
  if(state.closing||state.closed)return;
  state.closing=true;
  try {
    await flushDraft();
    if(writingData()) {
      message(state.starting||state.pausing?"正在更新下载状态，请稍后再退出":"正在保存或提交任务，请在操作完成后再退出");
      return;
    }
    const warnings=[];
    if(fromButton)warnings.push("正在生成和下载的任务将停止，排队任务会保留。");
    if(autosave.dirty || pending.size)warnings.push("有草稿尚未保存或素材正在上传。");
    if(settingsDirty())warnings.push("模型与设置中尚未保存的修改将丢失。");
    if(warnings.length && !confirm(warnings.join("\n")+"\n确定退出工作台吗？"))return;
    await api("quit",{method:"POST"});
    state.closed=true;message("工作台已关闭");
  } finally {state.closing=false;}
}
act($("quit"),()=>exitStudio(true));
$$("[data-browse]").forEach(b=>act(b,async()=>{
  const r=await api("choose",{method:"POST",body:{kind:"folder"}});
  if(r.path){$(b.dataset.browse).value=r.path;$(b.dataset.browse).dispatchEvent(new Event("input",{bubbles:true}));}
}));
function transferOptions(){return {directory:$("downloadDir").value.trim(),precision:$("downloadMode").value};}
for(const id of ["downloadDir","downloadMode"]) $(id).oninput=()=>{
  resetDownloadCheck();transferControls();
};
act($("check"),async()=>{
  const version=++downloadCheckVersion,body=transferOptions();
  state.checkingFiles=true;
  try {
    const d=await api("download/check",{method:"POST",body});
    if(version!==downloadCheckVersion)return;
    const parts=[d.files+" 个文件",d.missing.length?"未就绪 "+formatBytes(d.missing_bytes):"文件大小检查通过","共 "+formatBytes(d.bytes)];
    if(d.required_bytes)parts.push("预计需下载 "+formatBytes(d.required_bytes));
    if(d.pending_bytes)parts.push("待校验 "+formatBytes(d.pending_bytes));
    if(d.staged_bytes)parts.push("临时分片 "+formatBytes(d.staged_bytes)+"（未抵扣）");
    if(d.disk_free!=null)parts.push("磁盘可用 "+formatBytes(d.disk_free));
    $("downloadSize").textContent=parts.join(" · ");
    message(d.disk_free!=null && d.required_bytes>d.disk_free?"磁盘空间不足，请更换存放目录或释放空间":"已检查文件，未修改设置","settings");
    if(d.missing.length && state.transfer?.state==="done")await pollDownload();
  } catch(e) {
    if(version===downloadCheckVersion)throw e;
  } finally {state.checkingFiles=false;}
});
for(const id of ["fetch","repair"])act($(id),async()=>{
  state.starting=true;resetDownloadCheck();transferControls();
  try {
    const body=transferOptions();
    const started=await api("download",{method:"POST",body:{...body,verify:id==="repair"}});
    if(started.destination && $("downloadDir").value.trim()===body.directory) {
      writeSetting("download_dir",started.destination);
      $("save").textContent=settingsDirty()?"保存设置 *":"保存设置";
    }
    await pollDownload();
    $("downloadSize").textContent="完成后可重新检查文件。";
  } finally {state.starting=false;}
});
act($("applyDownload"),async()=>{
  const d=state.transfer,choice=transferOptions();
  if(!d?.path || d.state!=="done" || choice.directory!==d.destination || choice.precision!==d.precision)return;
  await persistSettings({model_dir:d.path,download_dir:d.destination,precision:d.precision});
});
act($("pause"),async()=>{
  state.pausing=true;
  try {await api("download/pause",{method:"POST"});await pollDownload();}
  finally {state.pausing=false;}
});
act($("refresh"),refreshJobs);
$("filter").onchange=$("search").oninput=()=>{historyLimit=historyPageSize;renderJobs();};
$("activeJobs").onclick=()=>{
  $("filter").value=$("filter").value==="active"?"":"active";$("search").value="";
  $("filter").onchange();
};
$("moreJobs").onclick=()=>{historyLimit+=historyPageSize;renderJobs();};
editor();setMode("Ref2VA");
initDraft().catch(draftError);
async function readSettings() {
  $("loadLabel").textContent="正在读取设置…";$("retrySettings").hidden=true;
  try {
    fillSettings(await api("settings"));$("settingsLoading").hidden=true;
    document.querySelector(".settings-grid").inert=false;
    checkModel();
  } catch {
    $("loadLabel").textContent="设置加载失败，请检查工作台连接。";$("retrySettings").hidden=false;
  }
}
act($("retrySettings"),readSettings);
readSettings();
api("device").then(d=>{
  $("device").textContent=d.name.replace(/^NVIDIA GeForce /,"").replace(" Laptop GPU"," Laptop")+(d.total?" · "+Math.round(d.total/2**30)+" GiB":"");
  $("device").title=d.total?"启动时可用 "+(d.free/2**30).toFixed(1)+" GiB，自动模式会根据显存调整权重加载方式":d.name;
}).catch(e=>message(e.message));
async function poll() {
  if(state.closed)return;
  try {
    if(state.tab==="settings")await pollDownload();else await refreshJobs();
    $("connection").hidden=true;
  } catch(e){if(!state.closed)$("connection").hidden=false;}
  finally { setTimeout(poll,1500); }
}
poll();

let updatePoll, updateRequest = 0;
async function studioVersion(method="GET") {
  clearTimeout(updatePoll);
  const request = ++updateRequest;
  const auto = $("autoUpdate"), check = $("checkUpdate");
  check.disabled = true;
  if (method==="PUT") auto.disabled = true;
  try {
    const options = {method};
    if (method==="PUT") options.body = {auto:auto.checked};
    const info = await api("update",options);
    if (request!==updateRequest) return;
    $("currentVersion").textContent = "v"+info.version;
    $("updateStatus").textContent = info.message;
    $("byT8star").classList.toggle("update-ready",info.state==="ready");
    auto.disabled = !info.portable;
    auto.checked = info.auto;
    check.disabled = !info.portable || ["ready","checking"].includes(info.state);
    check.textContent = ({checking:"检查中…",ready:"下次启动生效",error:"重试更新"})[info.state] || "检查更新";
    if(info.state==="checking") updatePoll = setTimeout(()=>studioVersion(),1100);
  } catch(e) {
    if (request!==updateRequest) return;
    if (method==="PUT") auto.checked = !auto.checked;
    $("updateStatus").textContent = e.message;
    check.disabled = false;
    auto.disabled = false;
  }
}
$("byT8star").onclick = () => {
  tab("settings");
  $("studioInfo").scrollIntoView({block:"center"});
};
$("autoUpdate").onchange = () => studioVersion("PUT");
$("checkUpdate").onclick = () => studioVersion("POST");
studioVersion();

