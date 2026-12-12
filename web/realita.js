import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const generators = new Set(["RealitaTextAV", "RealitaDrivenVideo", "RealitaVoiceAV"]);
const sessions = new Map();

function findWidget(id) {
  let graph = app.graph, node;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById(part) ?? graph?.getNodeById(Number(part));
    graph = node?.subgraph;
  }
  return node?.realitaLive;
}

function finishSession(state) {
  sessions.delete(state.id);
  state.id = null;
  state.send.disabled = state.input.disabled = state.locked = true;
  state.clips = [];
  state.video.pause();
  state.video.removeAttribute("src");
  state.video.load();
}

app.registerExtension({
  name: "SenseNova.Realita",
  nodeCreated(node) {
    if (!generators.has(node.comfyClass)) return;
    const panel = document.createElement("section");
    panel.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) auto;align-content:center;gap:6px;padding:4px;color:var(--input-text);";
    const status = document.createElement("small");
    status.textContent = "等待运行";
    status.style.cssText = "grid-column:1/-1;overflow-wrap:anywhere;max-height:34px;overflow:auto;line-height:16px;";
    status.setAttribute("role","status");
    const video = document.createElement("video");
    video.controls = true;
    video.playsInline = true;
    video.style.cssText = "grid-column:1/-1;width:100%;height:144px;background:#211f22;border-radius:7px";
    video.preload = "metadata";
    const input = document.createElement("input");
    input.placeholder = "运行中修改下一块的动作";
    input.setAttribute("aria-label", "下一块动作");
    input.style.cssText = "min-width:0;padding:5px;border:1px solid #ab8195;border-radius:5px;";
    input.disabled = true;
    const send = document.createElement("button");
    send.textContent = "应用";
    send.style.cssText = "padding:4px 12px;cursor:pointer;border-radius:5px;background:#a92f5e;color:white;border:0;";
    send.disabled = true;
    panel.append(video, status, input, send);
    const widget = node.addDOMWidget("realita_live", "REALITA_LIVE", panel, { serialize: false });
    widget.computeSize = width => [width, 240];
    const state = { video, status, send, input, id: null, clips: [], locked:false };
    const playNext = () => {
      if (!state.clips.length) return;
      video.src = state.clips.shift();
      const src = video.src;
      video.play().catch(() => { if (state.id && src === video.src) status.textContent = "点击播放有声预览"; });
    };
    video.addEventListener("ended", playNext);
    video.addEventListener("error", () => {
      if (!video.getAttribute("src")) return;
      if (state.id && state.clips.length) playNext();
      else {
        video.removeAttribute("src");
        status.textContent = state.id ? "片段无法播放，等待下一段" : "成片无法播放，请检查输出目录";
      }
    });
    input.onkeydown = e => {
      e.stopPropagation();
      if (e.key === "Enter" && !e.isComposing) send.click();
    };
    send.onclick = async () => {
      if (!state.id || send.disabled) return;
      if (!input.value.trim()) { status.textContent = "请先填写动作"; input.focus(); return; }
      const session = state.id, text = input.value;
      send.disabled = true;
      try {
        const r = await api.fetchApi("/realita/cues/" + state.id, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: input.value.trim() })
        });
        if (!r.ok) throw Error(await r.text());
        const reply = await r.json();
        if (state.id !== session) return;
        status.textContent = "动作已排入第 " + reply.frame + " 帧";
        if (text === input.value) input.value = "";
      } catch (error) { if (state.id === session) status.textContent = error.message; }
      finally { if (state.id === session) send.disabled = state.locked; }
    };
    node.realitaLive = { state, playNext };
  },
  setup() {
    api.addEventListener("reconnecting", () => {
      for (const {state} of sessions.values()) {
        finishSession(state);
        state.status.textContent = "连接中断，实时编辑已停用。请在队列中查看生成结果";
      }
    });
    api.addEventListener("realita.event", ({ detail: d }) => {
      const ui = d.event === "start" ? findWidget(d.node) : sessions.get(d.session);
      if (!ui) return;
      const { state, playNext } = ui;
      if (d.event === "start") {
        if (state.id) sessions.delete(state.id);
        sessions.set(d.session, ui);
        state.id = d.session;
        state.clips = [];
        state.locked = false;
        state.video.pause();
        state.video.removeAttribute("src");
        state.video.load();
        state.video.hidden = d.preview === false;
        state.status.textContent = d.preview === false ? "正在生成，实时预览已关闭" : "正在准备模型";
        state.input.value = "";
        state.input.disabled = false;
        state.send.disabled = false;
      }
      if (d.session !== state.id) return;
      if (d.event === "status") state.status.textContent = d.message;
      if (d.event === "progress") {
        state.status.textContent = "已生成 " + d.done + " / " + d.total + " 块" + (d.can_edit ? "" : " · 动作已锁定");
        if (!d.can_edit) state.locked = state.send.disabled = state.input.disabled = true;
      }
      if (d.event === "preview" && !state.video.hidden && findWidget(d.node) === ui) {
        state.clips.push(api.apiURL("/view?" + new URLSearchParams({
          type: "output", subfolder: d.subfolder, filename: d.filename
        })));
        // Discard expired preview URLs if playback is paused or blocked.
        if (state.clips.length > 256) state.clips.splice(0, state.clips.length - 256);
        if (!state.video.getAttribute("src") || state.video.ended) playNext();
      }
      if (d.event === "end") {
        finishSession(state);
        if (d.filename) {
          state.video.hidden = false;
          state.video.src = api.apiURL("/view?" + new URLSearchParams({
            type: "output", subfolder: d.subfolder, filename: d.filename
          }));
        }
        state.status.textContent = (d.message || "本次运行已结束") + (d.edits ? " · 已应用 " + d.edits + " 次修改" : "");
      }
    });
  }
});
