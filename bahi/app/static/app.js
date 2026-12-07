// Bahi front end. Plain JS, no libraries, no network calls except to this local app.
// All user data goes into the page with textContent / .value, never innerHTML.
"use strict";

const NUM_FIELDS = ["taxable_total", "cgst", "sgst", "igst", "round_off", "grand_total"];
const TEXT_FIELDS = ["seller_name", "seller_gstin", "buyer_name", "buyer_gstin", "invoice_number"];
const ITEM_FIELDS = ["description", "hsn", "qty", "rate", "gst_rate", "taxable_value"];
const ITEM_NUM = new Set(["qty", "rate", "gst_rate", "taxable_value"]);
const FIELD_NAMES = {
  seller_name: "Seller name", seller_gstin: "Seller GSTIN", buyer_name: "Buyer name", buyer_gstin: "Buyer GSTIN",
  invoice_number: "Invoice number", invoice_date: "Date", place_of_supply: "Place of supply", items: "Line items",
  taxable_total: "Taxable total", cgst: "CGST", sgst: "SGST", igst: "IGST", round_off: "Round-off",
  grand_total: "Grand total", "*": "Whole invoice",
};

let docs = [];
let selected = null;
let states = {};
let dirty = false;

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids) e.append(k);
  return e;
};

async function api(path, opts = {}) {
  const res = await fetch(path, { ...opts, headers: { "X-Bahi": "1", ...(opts.headers || {}) } });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  return res;
}

// ---------- list ----------
function statusOf(d) {
  if (d.status === "queued") return ["Waiting", "queued"];
  if (d.status === "reading") return ["Reading…", "reading"];
  if (d.status === "error") return ["Couldn't read", "error"];
  const n = Object.keys(d.flags).length;
  if (d.reviewed) return ["Reviewed", "ok"];
  return n ? [`Check ${n} field${n > 1 ? "s" : ""}`, "flag"] : ["Looks right", "ok-soft"];
}

function money(v) {
  return typeof v === "number" ? "₹" + v.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : "";
}

function renderList() {
  const list = $("#list");
  list.replaceChildren();
  for (const d of docs) {
    const [label, cls] = statusOf(d);
    const p = d.pred || {};
    const li = el("li", { className: "item" + (d.id === selected ? " active" : ""), tabIndex: 0 },
      el("div", { className: "row1" },
        el("span", { className: "name", textContent: p.seller_name || d.filename }),
        el("span", { className: "chip " + cls, textContent: label })),
      el("div", { className: "row2", textContent: [p.invoice_number, money(p.grand_total)].filter(Boolean).join(" · ") || d.filename }));
    li.onclick = () => select(d.id);
    li.onkeydown = (e) => { if (e.key === "Enter") select(d.id); };
    list.append(li);
  }
  const done = docs.filter((d) => d.status === "done");
  const flagged = done.filter((d) => Object.keys(d.flags).length && !d.reviewed).length;
  const busy = docs.filter((d) => d.status === "queued" || d.status === "reading").length;
  $("#summary").textContent = docs.length
    ? `${docs.length} invoice${docs.length > 1 ? "s" : ""} · ${busy ? busy + " being read · " : ""}${flagged} to check`
    : "";
}

// ---------- detail ----------
function stateOptions(select, current) {
  select.replaceChildren(el("option", { value: "", textContent: "—" }));
  for (const [code, name] of Object.entries(states)) {
    select.append(el("option", { value: code, textContent: `${code} – ${name}` }));
  }
  if (current && !(current in states)) select.append(el("option", { value: current, textContent: `${current} (not a GST state code)` }));
  select.value = current || "";
}

function itemRow(it = {}) {
  const tr = el("tr");
  for (const f of ITEM_FIELDS) {
    const v = it[f];
    const input = el("input", { value: v === null || v === undefined ? "" : String(v), "ariaLabel": f });
    input.dataset.f = f;
    if (ITEM_NUM.has(f)) { input.inputMode = "decimal"; input.className = "num"; }
    if (f === "hsn") input.className = "mono";
    tr.append(el("td", {}, input));
  }
  const rm = el("button", { type: "button", className: "btn small ghost", textContent: "×", title: "Remove item" });
  rm.onclick = () => { tr.remove(); dirty = true; };
  tr.append(el("td", {}, rm));
  return tr;
}

function applyFlags(form, flags) {
  form.querySelectorAll(".flagged").forEach((n) => n.classList.remove("flagged"));
  form.querySelectorAll(".reason").forEach((n) => n.remove());
  for (const [path, reasons] of Object.entries(flags)) {
    const m = path.match(/^items\[(\d+)\](?:\.(\w+))?$/);
    if (m) {
      const tr = form.querySelectorAll("tbody tr")[Number(m[1])];
      if (tr) (m[2] ? tr.querySelector(`[data-f="${m[2]}"]`) : tr)?.classList.add("flagged");
      continue;
    }
    const box = form.querySelector(`[data-field="${path}"]`);
    if (!box) continue;
    box.classList.add("flagged");
  }
  // Each reason is written once, under the first field box it involves (in page order); the other boxes it
  // involves are only highlighted. A tax-regime failure names 4 fields but is one problem.
  const boxes = [...form.querySelectorAll("[data-field]")];
  const shown = new Set();
  for (const box of boxes) {
    const key = box.dataset.field;
    const reasons = Object.entries(flags)
      .filter(([path]) => (path.startsWith("items") ? "items" : path) === key)
      .flatMap(([, rs]) => rs)
      .filter((r) => !shown.has(r));
    if (!reasons.length) continue;
    box.classList.add("flagged");
    [...new Set(reasons)].forEach((r) => shown.add(r));
    box.append(el("span", { className: "reason", textContent: [...new Set(reasons)].join(" · ") }));
  }
}

function statusLine(d) {
  const n = Object.keys(d.flags).length;
  const parts = [];
  if (d.status === "error") return el("p", { className: "msg error", textContent: d.error });
  if (d.flags["*"]) parts.push("The model's answer couldn't be read. Fill in the fields from the image.");
  else if (n) parts.push(`${n} field${n > 1 ? "s" : ""} to check, highlighted below.`);
  else parts.push("All GST checks pass.");
  if (d.reasked.length) {
    const names = d.reasked.map((k) => FIELD_NAMES[k] || k).join(", ");
    parts.push(d.reask_accepted
      ? `The model re-read ${names}; its second reading passed more checks, so it was kept.`
      : `The model re-read ${names}, but the second reading wasn't better, so the first was kept.`);
  }
  if (d.edited) parts.push("Edited by you.");
  if (d.reviewed) parts.push("Marked reviewed.");
  for (const w of d.warnings || []) parts.push(w);
  return el("p", { className: "msg " + (n ? "warn" : "good"), textContent: parts.join(" ") });
}

function readForm(form) {
  const v = {};
  for (const f of TEXT_FIELDS) v[f] = form.elements[f].value.trim() || null;
  v.invoice_date = form.elements.invoice_date.value || null;
  v.place_of_supply = form.elements.place_of_supply.value || null;
  for (const f of NUM_FIELDS) v[f] = toNum(form.elements[f].value);
  v.items = [...form.querySelectorAll("tbody tr")].map((tr) => {
    const it = {};
    for (const input of tr.querySelectorAll("input")) {
      const f = input.dataset.f;
      it[f] = ITEM_NUM.has(f) ? toNum(input.value) : (input.value.trim() || null);
    }
    return it;
  }).filter((it) => Object.values(it).some((x) => x !== null));
  return v;
}

function toNum(s) {
  const t = String(s).replace(/[₹,\s]/g, "");
  if (t === "") return null;
  const n = Number(t);
  return Number.isFinite(n) ? n : t; // keep bad input visible; the checks will flag it
}

function fillForm(form, p) {
  for (const f of TEXT_FIELDS) form.elements[f].value = p[f] ?? "";
  form.elements.invoice_date.value = /^\d{4}-\d{2}-\d{2}$/.test(p.invoice_date || "") ? p.invoice_date : "";
  stateOptions(form.elements.place_of_supply, p.place_of_supply);
  for (const f of NUM_FIELDS) form.elements[f].value = p[f] ?? "";
  const tbody = $("tbody", form);
  tbody.replaceChildren(...(p.items || []).map(itemRow));
}

function renderDetail() {
  const box = $("#detail");
  const d = docs.find((x) => x.id === selected);
  if (!d) return;
  const node = $("#tpl-detail").content.cloneNode(true);
  $(".fname", node).textContent = d.filename;
  const img = $("img", node);
  img.src = `/api/docs/${d.id}/image`;
  $(".zoom", node).onclick = () => $(".image-wrap", box).classList.toggle("zoomed");
  const form = $("form", node);
  $(".status-line", node).append(statusLine(d));
  if (d.status !== "done") {
    form.querySelectorAll("fieldset, .actions, .raw").forEach((n) => (n.hidden = true));
    if (d.status !== "error") $(".status-line", node).replaceChildren(el("p", { className: "msg", textContent: "Reading this invoice…" }));
  } else {
    fillForm(form, d.pred || {});
    applyFlags(form, d.flags);
    $(".raw pre", node).textContent = JSON.stringify(d.first_pred, null, 1);
  }
  form.oninput = () => { dirty = true; };
  form.onsubmit = async (e) => { e.preventDefault(); await save(form, d, null); };
  $(".mark", node).onclick = () => save(form, d, true);
  $(".add-item", node).onclick = () => { $("tbody", form).append(itemRow()); dirty = true; };
  $(".delete", node).onclick = async () => {
    await api(`/api/docs/${d.id}`, { method: "DELETE" });
    selected = null; dirty = false;
    $("#detail").replaceChildren();
    await refresh();
  };
  box.replaceChildren(node);
  dirty = false;
}

async function save(form, d, reviewed) {
  const body = { values: readForm(form), reviewed };
  const res = await api(`/api/docs/${d.id}`, { method: "PUT", body: JSON.stringify(body), headers: { "Content-Type": "application/json" } });
  const updated = await res.json();
  docs = docs.map((x) => (x.id === updated.id ? updated : x));
  dirty = false;
  renderList();
  renderDetail();
}

function select(id) {
  if (dirty && !confirm("You have unsaved changes on this invoice. Discard them?")) return;
  selected = id;
  renderList();
  renderDetail();
}

// ---------- polling, upload, export ----------
async function refresh() {
  const prev = docs.find((x) => x.id === selected);
  clearTimeout(refresh.t);
  try {
    docs = await (await api("/api/docs")).json();
    $("#offline").hidden = true;
  } catch (e) {
    // The app was stopped or is restarting: say so and keep trying instead of going silent.
    $("#offline").hidden = false;
    refresh.t = setTimeout(refresh, 3000);
    return;
  }
  renderList();
  const cur = docs.find((x) => x.id === selected);
  if (!selected && docs.length) select(docs[0].id);
  else if (cur && prev && prev.status !== cur.status && !dirty) renderDetail();
  const busy = docs.some((d) => d.status === "queued" || d.status === "reading");
  refresh.t = setTimeout(refresh, busy ? 1000 : 5000);
}

async function upload(files) {
  if (!files.length) return;
  const fd = new FormData();
  for (const f of files) fd.append("files", f, f.name);
  const added = await (await api("/api/docs", { method: "POST", body: fd })).json();
  if (!selected && added.length) selected = added[0].id;
  await refresh();
  renderDetail();
}

function setupDrop() {
  const drop = $("#drop"), input = $("#file");
  drop.onclick = () => input.click();
  drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") input.click(); };
  input.onchange = () => { upload([...input.files]); input.value = ""; };
  for (const ev of ["dragenter", "dragover"]) document.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); });
  for (const ev of ["dragleave", "drop"]) document.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); });
  document.addEventListener("drop", (e) => upload([...e.dataTransfer.files]));
}

function setupTop() {
  const go = (fmt) => {
    const flagged = docs.filter((d) => d.status === "done" && Object.keys(d.flags).length && !d.reviewed).length;
    if (flagged && !confirm(`${flagged} invoice${flagged > 1 ? "s still have" : " still has"} fields to check. They will be marked "Needs review" in the file. Export anyway?`)) return;
    window.location = `/api/export.${fmt}?kind=${$("#kind").value}`;
  };
  $("#export-xlsx").onclick = () => go("xlsx");
  $("#export-csv").onclick = () => go("csv");
  $("#clear").onclick = async () => {
    if (!confirm("Forget all invoices and delete their page images from this computer?")) return;
    await api("/api/clear", { method: "POST" });
    selected = null; dirty = false;
    location.reload();
  };
}

(async function init() {
  setupDrop();
  setupTop();
  try {
    const info = await (await api("/api/info")).json();
    states = info.states;
    $("#model").textContent = "Offline · " + info.model;
  } catch (e) {
    $("#offline").hidden = false;
    setTimeout(() => location.reload(), 3000);
    return;
  }
  await refresh();
})();
