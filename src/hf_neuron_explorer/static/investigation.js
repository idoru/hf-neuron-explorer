import { contributionCard } from "./contribution.js";

export function investigation({
  get,
  el,
  api,
  selected,
  choose,
  map,
  mapHead,
  setTab,
}) {
  let cid = null,
    timer,
    stamp = 0,
    seen = new Set(),
    activeTurn = null;
  const picker = get("agentChats"),
    status = get("agentStatus"),
    pane = get("agentMessages");
  function fail(e) {
    status.textContent = e.message;
  }
  async function list() {
    const data = await api("/api/agent/chats");
    picker.replaceChildren();
    for (const chat of data.chats) picker.add(new Option(chat.title, chat.id));
    if (!data.available) status.textContent = "Claude CLI unavailable";
    if (cid && [...picker.options].some((o) => o.value === cid))
      picker.value = cid;
    else cid = picker.value || null;
  }
  function action(a) {
    const change = (id, value) => {
      const field = get(id);
      field.value = value;
      field.dispatchEvent(new Event("change"));
    };
    if (["layers", "embeddings"].includes(a.view)) change("mapMode", a.view);
    if (a.camera === "layer") change("focus", String(a.layer));
    if (a.camera === "overview") change("focus", "-1");
    if (a.neuron !== undefined) choose(a.layer, a.neuron);
    if (a.head !== undefined) mapHead(a.layer, a.head);
    if (a.highlights) map.highlight(a.highlights);
    if (a.camera === "neuron") map.centerSelected();
    if (typeof a.filter === "string") {
      get("rankFilter").value = a.filter;
      get("rankFilter").dispatchEvent(new Event("input"));
    }
    if (typeof a.lens_query === "string" && !get("lensFind").hidden) {
      get("lensFind").closest("details").open = true;
      get("term").value = a.lens_query;
      get("lensFind").requestSubmit();
    }
    if (
      [
        "rollouts",
        "chat",
        "lenses",
        "corpus",
        "experiment",
        "connections",
        "agent",
      ].includes(a.tab)
    )
      setTab(a.tab);
  }
  async function poll() {
    clearTimeout(timer);
    const chat = cid,
      version = ++stamp;
    if (!chat) {
      pane.replaceChildren();
      return;
    }
    const rows = await api("/api/agent/chats/" + chat);
    if (chat !== cid || version !== stamp) return;
    pane.replaceChildren();
    let running = false;
    for (const r of rows) {
      const card = el("article");
      card.append(el("h3", r.prompt));
      for (const [i, e] of r.events.entries()) {
        if (e.tool) {
          const d = el("details");
          d.append(
            el("summary", e.tool),
            el("pre", JSON.stringify(e.input, null, 2)),
          );
          card.append(d);
        }
        if (e.navigate) {
          const key = r.id + "/" + i;
          if (!seen.has(key) && r.id === activeTurn) {
            action(e.navigate);
            seen.add(key);
          }
          const b = el("button", "Show on map");
          b.onclick = () => action(e.navigate);
          card.append(b);
        }
        if (e.contribution && r.status !== "running")
          card.append(contributionCard(el, e.contribution, r.id + "/" + i));
      }
      card.append(el("pre", r.reply || ""), el("p", r.detail || r.status));
      if (r.status !== "running") {
        const undo = el("button", "Rewind to before this turn");
        undo.onclick = async () => {
          try {
            await api("/api/agent/chats/" + cid + "/rewind/" + r.id, {});
            await poll();
          } catch (err) {
            fail(err);
          }
        };
        card.append(undo);
      }
      running ||= r.status === "running";
      pane.append(card);
    }
    get("agentSend").disabled = running;
    get("stopAgent").disabled = !running;
    if (running) timer = setTimeout(() => poll().catch(fail), 700);
  }
  async function fresh() {
    const r = await api("/api/agent/chats", {});
    cid = r.id;
    await list();
    await poll();
  }
  get("newAgent").onclick = () => fresh().catch(fail);
  get("exportAgent").onclick = async () => {
    if (!cid) return;
    try {
      const turns = await api("/api/agent/chats/" + cid),
        description = await api("/api/agent/overview");
      const file = new Blob(
        [JSON.stringify({ checkpoint: description, turns }, null, 2)],
        { type: "application/json" },
      );
      const url = URL.createObjectURL(file),
        link = el("a");
      link.href = url;
      link.download = "hfne-investigation-" + cid + ".json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      fail(err);
    }
  };
  picker.onchange = () => {
    cid = picker.value;
    poll().catch(fail);
  };
  get("stopAgent").onclick = () =>
    api("/api/agent/chats/" + cid + "/stop", {})
      .then(poll)
      .catch(fail);
  get("agentForm").onsubmit = async (e) => {
    e.preventDefault();
    get("agentSend").disabled = true;
    status.textContent = "";
    try {
      if (!cid) await fresh();
      const attachments = [];
      for (const file of get("agentFiles").files) {
        if (file.size > 4_500_000)
          throw Error("Attachments may be up to 4.5 MB");
        const data = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result.split(",")[1]);
          reader.onerror = reject;
          reader.readAsDataURL(file);
        });
        attachments.push({
          name: file.name,
          mime: file.type || "text/plain",
          data,
        });
      }
      const { layer, n } = selected();
      activeTurn = (
        await api("/api/agent/chats/" + cid, {
          layer,
          neuron: n,
          prompt: get("agentPrompt").value,
          attachments,
        })
      ).turn;
      get("agentPrompt").value = "";
      get("agentFiles").value = "";
      await list();
      await poll();
    } catch (err) {
      fail(err);
      get("agentSend").disabled = false;
    }
  };
  return {
    async open() {
      try {
        await list();
        await poll();
      } catch (err) {
        fail(err);
      }
    },
  };
}
