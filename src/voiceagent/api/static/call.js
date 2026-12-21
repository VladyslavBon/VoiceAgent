// Pinned exact version: a floating "@2" would run whatever the CDN serves next.
import { Room, RoomEvent, Track } from "https://cdn.jsdelivr.net/npm/livekit-client@2.26.3/+esm";

const btn = document.getElementById("call");
const statusEl = document.getElementById("status");
const log = document.getElementById("log");
const details = document.getElementById("details");
let room = null;
const bubbles = new Map(); // segment id -> element (transcripts update in place)

function setStatus(s) { statusEl.textContent = s; }

function upsertBubble(id, text, isAgent) {
  let el = bubbles.get(id);
  if (!el) {
    el = document.createElement("div");
    el.className = "msg " + (isAgent ? "agent" : "user");
    log.appendChild(el);
    bubbles.set(id, el);
  }
  el.textContent = text;
  el.scrollIntoView({ block: "end" });
}

async function start() {
  btn.disabled = true;
  setStatus("creating the call…");
  const res = await fetch("/web-calls", { method: "POST" });
  if (!res.ok) { setStatus("API error " + res.status); btn.disabled = false; return; }
  const { call_id, livekit_url, token } = await res.json();
  details.innerHTML = `call_id: <a href="/calls/${call_id}" target="_blank">${call_id}</a>`;

  room = new Room({ adaptiveStream: true, dynacast: true });
  room.on(RoomEvent.TrackSubscribed, (track) => {
    if (track.kind === Track.Kind.Audio) document.body.appendChild(track.attach());
  });
  // Live transcripts of both sides (published by the agent via lk.transcription).
  room.registerTextStreamHandler("lk.transcription", async (reader, participant) => {
    const id = reader.info.attributes?.["lk.segment_id"] ?? reader.info.id;
    const isAgent = participant.identity !== room.localParticipant.identity;
    let text = "";
    for await (const chunk of reader) { text += chunk; upsertBubble(id, text, isAgent); }
  });
  room.on(RoomEvent.ParticipantAttributesChanged, (attrs, p) => {
    if (attrs["lk.agent.state"]) setStatus("agent: " + attrs["lk.agent.state"]);
  });
  room.on(RoomEvent.Disconnected, () => {
    setStatus("ended"); btn.textContent = "Call"; btn.disabled = false; room = null;
  });

  await room.connect(livekit_url, token);
  await room.localParticipant.setMicrophoneEnabled(true);
  setStatus("connected, waiting for the agent…");
  btn.textContent = "Hang up"; btn.disabled = false;
}

btn.addEventListener("click", async () => {
  if (room) { await room.disconnect(); return; }
  try { await start(); } catch (e) { setStatus("error: " + e.message); btn.disabled = false; }
});
