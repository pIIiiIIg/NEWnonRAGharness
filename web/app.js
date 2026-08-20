const $ = (id) => document.getElementById(id);
const state = { ws: null, stream: null, context: null, source: null, processor: null, playAt: 0, confirmationTask: null };

function connect() {
  if (state.ws && state.ws.readyState <= WebSocket.OPEN) return Promise.resolve();
  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.hostname}:8860`;
  state.ws = new WebSocket(url);
  state.ws.binaryType = "arraybuffer";
  return new Promise((resolve, reject) => {
    state.ws.onopen = () => {
      $("connection").textContent = "已连接";
      $("connection").classList.add("live");
      state.ws.send(JSON.stringify({ type: "session.start", strategy: $("strategy").value }));
      $("strategy").disabled = true;
      resolve();
    };
    state.ws.onerror = reject;
    state.ws.onclose = () => {
      $("connection").textContent = "连接断开";
      $("connection").classList.remove("live");
      $("strategy").disabled = false;
    };
    state.ws.onmessage = ({ data }) => handleEvent(JSON.parse(data));
  });
}

function pathParts(payload) {
  if (Array.isArray(payload.path)) return payload.path;
  return ["l0", "l1", "l2", "tool"]
    .map((key) => payload[key])
    .filter(Boolean)
    .map((value) => typeof value === "object" ? value.name || value.id : value);
}

function taskNode(payload) {
  const item = payload.task || payload;
  const id = item.id || item.task_id || crypto.randomUUID();
  let node = document.querySelector(`[data-task-id="${CSS.escape(String(id))}"]`);
  if (!node) {
    node = document.createElement("li");
    node.dataset.taskId = id;
  }
  node.textContent = item.title || item.query || item.text || item.tool_id || item.tool || id;
  const status = String(item.status || payload.status || "todo").toLowerCase();
  node.classList.toggle("failed", status === "failed");
  (status === "doing" ? $("doing") : status === "todo" ? $("todo") : $("done")).append(node);
}

function handleEvent(event) {
  const p = event.payload || {};
  if (event.type === "transcript.partial") $("partial").textContent = p.text;
  if (event.type === "transcript.final") {
    $("final").textContent = p.text;
    $("assistant").textContent = "";
    $("first-token").textContent = $("first-audio").textContent = "—";
  }
  if (event.type === "classification.path") {
    const parts = Array.isArray(p.tasks)
      ? p.tasks.map((task) => [task.category, task.toolset, task.tool_id || task.tool].filter(Boolean).join(" › "))
      : pathParts(p);
    $("classification").replaceChildren(...(parts.length ? parts : [p.status || "unavailable"])
      .map((part) => Object.assign(document.createElement("span"), { textContent: String(part) })));
  }
  if (event.type === "agenda.state" && Array.isArray(p.tasks)) {
    p.tasks.forEach(taskNode);
  } else if ((event.type === "agenda.state" || event.type === "agenda.task") && (p.task || p.task_id || p.id)) {
    taskNode(p);
  } else if (event.type === "agenda.state" && p.status === "unavailable") {
    $("todo").replaceChildren(Object.assign(document.createElement("li"), { textContent: "Agenda adapter 未配置" }));
  }
  if (event.type === "parallel.batch") {
    $("parallel-batch").textContent = `Parallel batch: ${(p.task_ids || []).join(", ")}`;
  }
  if (event.type === "agenda.confirmation_required") {
    state.confirmationTask = p.task_id;
    $("confirmation-detail").textContent = JSON.stringify({
      path: p.classification_path,
      schema: p.schema,
      arguments: p.schema?.arguments,
      risk: p.risk,
    }, null, 2);
    $("confirmation").hidden = false;
  }
  if (event.type === "tool.receipt") {
    const li = document.createElement("li");
    li.classList.toggle("failed", p.success === false);
    const args = p.schema?.arguments ? ` args=${JSON.stringify(p.schema.arguments)}` : "";
    li.textContent = `${p.tool_id || p.tool || p.name || "tool"}${args} · ${p.success === false ? "failed" : "done"} ${p.error || p.message || ""}`;
    $("receipts").prepend(li);
  }
  if (event.type === "llm.delta") $("assistant").textContent += p.text || "";
  if (event.type === "latency") {
    const target = p.milestone === "first_token" ? "first-token" : "first-audio";
    $(target).textContent = `${Math.round(p.milliseconds)} ms`;
  }
  if (event.type === "tts.audio.delta") playPcm(p.audio, p.sample_rate || 24000);
  if (event.type === "error") {
    const li = document.createElement("li");
    li.className = "error";
    li.textContent = `${p.stage || "server"}: ${p.message}`;
    $("receipts").prepend(li);
  }
}

function resolveConfirmation(approved) {
  if (!state.confirmationTask || state.ws?.readyState !== WebSocket.OPEN) return;
  state.ws.send(JSON.stringify({
    type: "agenda.confirmation",
    task_id: state.confirmationTask,
    approved,
  }));
  state.confirmationTask = null;
  $("confirmation").hidden = true;
}

function resample(input, fromRate, toRate = 16000) {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const output = new Float32Array(Math.round(input.length / ratio));
  for (let i = 0; i < output.length; i++) output[i] = input[Math.floor(i * ratio)];
  return output;
}

function pcm16(input) {
  const buffer = new ArrayBuffer(input.length * 2);
  const view = new DataView(buffer);
  input.forEach((sample, i) => view.setInt16(i * 2, Math.max(-1, Math.min(1, sample)) * 32767, true));
  return buffer;
}

async function startMic() {
  await connect();
  state.context ||= new AudioContext();
  await state.context.resume();
  state.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
  state.source = state.context.createMediaStreamSource(state.stream);
  state.processor = state.context.createScriptProcessor(4096, 1, 1);
  state.processor.onaudioprocess = ({ inputBuffer }) => {
    if (state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(pcm16(resample(inputBuffer.getChannelData(0), state.context.sampleRate)));
    }
  };
  state.source.connect(state.processor);
  state.processor.connect(state.context.destination);
  $("start").disabled = true;
  $("stop").disabled = false;
}

function stopMic() {
  state.processor?.disconnect();
  state.source?.disconnect();
  state.stream?.getTracks().forEach((track) => track.stop());
  state.ws?.send(JSON.stringify({ type: "turn.commit" }));
  $("start").disabled = false;
  $("stop").disabled = true;
}

function playPcm(encoded, sampleRate) {
  state.context ||= new AudioContext();
  const bytes = Uint8Array.from(atob(encoded), (char) => char.charCodeAt(0));
  const samples = new Float32Array(bytes.length / 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
  const audio = state.context.createBuffer(1, samples.length, sampleRate);
  audio.copyToChannel(samples, 0);
  const source = state.context.createBufferSource();
  source.buffer = audio;
  source.connect(state.context.destination);
  state.playAt = Math.max(state.playAt, state.context.currentTime);
  source.start(state.playAt);
  state.playAt += audio.duration;
}

$("start").addEventListener("click", () => startMic().catch((error) => alert(error.message)));
$("stop").addEventListener("click", stopMic);
$("confirm-approve").addEventListener("click", () => resolveConfirmation(true));
$("confirm-reject").addEventListener("click", () => resolveConfirmation(false));
$("submit-text").addEventListener("click", async () => {
  await connect();
  const text = $("manual-text").value.trim();
  if (text) state.ws.send(JSON.stringify({ type: "turn.commit", text }));
});
connect().catch(() => { $("connection").textContent = "服务未启动"; });
