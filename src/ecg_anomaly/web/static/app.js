"use strict";
// Everything from the server or the file is put on the page with textContent only (never as HTML).
const $ = (id) => document.getElementById(id);
const form = $("form");
const STATUS = { confirmed: "Confirmed", dismissed: "Not relevant" };
let maxMb = 4;
let data = null;       // what the server said about the chosen recording and settings
let sel = 1;           // chosen finding
let marks = {};        // review marks
let shown = null;      // the window now on the screen
let run = 0;           // answers to older requests are ignored

fetch("/health").then((r) => r.json()).then((h) => {
  maxMb = h.max_mb;
  $("max").textContent = $("max2").textContent = h.max_mb;
  $("modes").hidden = !h.autoencoder;
});
fetch("/demos").then((r) => r.json()).then((d) => {
  d.demos.forEach((x) => $("demo").add(new Option(x.title, x.id)));
  document.querySelectorAll(".disclaimer").forEach((el) => (el.textContent = d.disclaimer));
});

function item(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
const picture = (png) => "data:image/png;base64," + png;
const chosenWindow = () => Number(document.querySelector("input[name=window]:checked").value);

function say(text) {
  $("status").textContent = text;
  $("status").hidden = !text;
}

function hasRecording() {
  return Boolean($("demo").value || ($("agree").checked && $("file").files.length));
}

function body() {
  const out = new FormData();
  if ($("demo").value) out.set("demo", $("demo").value);
  else {
    out.set("file", $("file").files[0]);
    ["fs", "comma", "column"].forEach((n) => {
      if (form.elements[n].value) out.set(n, form.elements[n].value);
    });
  }
  out.set("method", form.elements.method.value);
  out.set("detector", $("modes").hidden ? "forest" : form.elements.detector.value);
  return out;
}

async function send(path, content, waiting) {
  say(waiting);
  try {
    const res = await fetch(path, { method: "POST", body: content });
    if (!res.ok) {
      let detail = `error ${res.status}`;
      try { detail = (await res.json()).detail || detail; } catch (e) { /* not JSON */ }
      if (res.status === 429) detail = "too many requests, try again in a few minutes";
      say(typeof detail === "string" ? detail : "The request was not accepted.");
      return null;
    }
    say("");
    return res;
  } catch (e) {
    say("The server could not be reached.");
    return null;
  }
}

async function analyse() {
  const mine = ++run;
  data = null;
  $("result").hidden = true;
  $("home").hidden = hasRecording();
  if (!hasRecording()) { say(""); return; }
  if (!$("demo").value && $("file").files[0].size > maxMb * 1048576) {
    say(`The file is larger than ${maxMb} MB.`);
    return;
  }
  const content = body();
  content.set("window", chosenWindow());
  const res = await send("/view", content, "Analysing the recording ...");
  if (mine !== run || !res) return;
  data = await res.json();
  sel = data.findings.length ? 1 : 0;
  marks = {};
  data.window = chosenWindow();
  draw();
}

function draw() {
  const r = data.read;
  $("demoNote").textContent = r.note || "";
  $("demoNote").hidden = !r.note;
  $("banner").className = data.verdict.level;
  $("title").textContent = data.verdict.title;
  $("reasons").replaceChildren(...data.verdict.reasons.map((t) => item("li", t, t.startsWith("Note:") ? "n" : "")));
  $("readLine").textContent = r.line || "";
  $("readLine").className = r.warn ? "box warn" : "box info";
  $("readLine").hidden = !r.line;
  $("research").textContent = data.research || "";
  $("research").hidden = !data.research;
  $("summary").textContent = `${r.name} · ${data.summary_line}`;
  $("settings").textContent = r.settings;
  $("hints").textContent = data.hints;
  $("columnBox").hidden = r.columns.length < 2;
  if (r.columns.length > 1 && $("column").options.length !== r.columns.length)
    $("column").replaceChildren(...r.columns.map((c) => new Option(c, c)));

  $("compare").hidden = $("compareTable").hidden = !data.compare;
  if (data.compare) {
    const keys = Object.keys(data.compare.rows[0]);
    fillTable($("compareTable").querySelector("table"), keys, data.compare.rows);
    $("compareBeats").textContent = data.compare.beats;
  }
  $("wholeTitle").hidden = $("wholeText").hidden = data.overviews.length > 1;
  $("wholeText").textContent = "Bars: alarm episodes per time bin (grey: in a noisy stretch). Blue strip: irregular rhythm." +
    (data.skipped ? " Pink: no reliable signal, not analysed." : "");
  $("overviews").replaceChildren(...data.overviews.flatMap((o) => {
    const img = document.createElement("img");
    img.src = picture(o.png);
    img.alt = "Whole recording: " + o.title;
    return data.overviews.length > 1 ? [item("p", "Whole recording: " + o.title), img] : [img];
  }));

  $("episodesTitle").textContent = `All alarm episodes (${data.episodes_total})`;
  const keys = data.episodes.length ? Object.keys(data.episodes[0]) : ["time"];
  fillTable($("episodes"), keys, data.episodes);
  $("result").hidden = false;
  choose(sel);
}

function fillTable(table, keys, rows) {
  const head = document.createElement("tr");
  head.append(...keys.map((k) => item("th", k)));
  table.replaceChildren(head, ...rows.map((row) => {
    const tr = document.createElement("tr");
    tr.append(...keys.map((k) => item("td", String(row[k]))));
    return tr;
  }));
}

function drawList() {
  const done = Object.keys(marks).length;
  $("reviewed").textContent = data.findings.length ? `${done} of ${data.findings.length} reviewed` : "no findings";
  $("findings").replaceChildren(...data.findings.flatMap((f) => {
    const mark = { confirmed: "✔ ", dismissed: "✖ " }[marks[f.n]] || "";
    const b = item("button", `${mark}${f.n}. ${f.when} · ${f.label}`, f.n === sel ? "primary" : "");
    b.type = "button";
    b.addEventListener("click", () => choose(f.n));
    return [b, item("p", f.text, "muted")];
  }));
  if (data.findings.length)
    $("findings").append(item("p", "Sorted by strength; the strongest finding of each kind comes first. " +
      "All alarm episodes are in the table below.", "muted"));
}

function showWindow(view, width) {
  shown = view;
  $("chart").src = picture(view.main);
  const slider = $("start");
  slider.max = Math.max(data.duration_s - width, 1);
  slider.value = view.start;
  $("startValue").textContent = Math.round(view.start);
  $("compareCharts").replaceChildren(...view.compare.flatMap((c) => {
    const img = document.createElement("img");
    img.src = picture(c.png);
    img.alt = c.title;
    return [item("p", c.title), img];
  }));
  $("expected").hidden = !view.expected;
  if (view.expected) $("expectedChart").src = picture(view.expected);
}

async function fetchWindow(start) {
  const mine = ++run;
  const width = chosenWindow();
  const content = body();
  content.set("window", width);
  content.set("finding", sel);
  if (start !== null) content.set("start", start);
  const res = await send("/view", content, "Drawing ...");
  if (mine !== run || !res) return;
  const view = (await res.json()).view;
  if (start === null && width === data.window) data.views[sel] = view;
  showWindow(view, width);
}

function choose(n) {
  sel = n;
  run++;
  say("");
  drawList();
  const f = data.findings[n - 1];
  $("findingTitle").textContent = f ? `Finding ${f.n}: ${f.label} at ${f.at}` : "ECG";
  $("findingText").textContent = f ? f.text : "";
  $("findingButtons").hidden = !f;
  $("findingStatus").textContent = f ? `Status: ${STATUS[marks[n]] || "Not reviewed"}` : "";
  const ready = chosenWindow() === data.window && data.views[n];
  if (ready) showWindow(ready, data.window);
  else fetchWindow(null);
}

function mark(value) {
  marks[sel] = value;
  drawList();
  $("findingStatus").textContent = `Status: ${STATUS[value]}`;
}

function save(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

form.addEventListener("submit", (event) => event.preventDefault());
form.addEventListener("change", (event) => {
  const el = event.target;
  if (el.id === "agree") {
    $("file").disabled = !el.checked;
    if (!el.checked) $("file").value = "";
    if ($("demo").value) {
      $("filename").textContent = "No file chosen";
      return;
    }
  }
  if (el.id === "demo" && el.value) $("file").value = "";
  if (el.id === "file") {
    $("demo").value = "";
    $("column").replaceChildren();
  }
  $("filename").textContent = $("file").files[0]?.name || "No file chosen";
  analyse();
});
document.querySelectorAll("input[name=window]").forEach((el) => el.addEventListener("change", () => choose(sel)));
$("start").addEventListener("input", () => ($("startValue").textContent = $("start").value));
$("start").addEventListener("change", () => fetchWindow(Number($("start").value)));
$("confirm").addEventListener("click", () => mark("confirmed"));
$("dismiss").addEventListener("click", () => mark("dismissed"));
$("prev").addEventListener("click", () => choose(((sel - 2 + data.findings.length) % data.findings.length) + 1));
$("next").addEventListener("click", () => choose((sel % data.findings.length) + 1));
$("csv").addEventListener("click", () => {
  if (!data.episodes.length) return;
  const keys = Object.keys(data.episodes[0]).filter((k) => k !== "time");
  const lines = [keys.join(","), ...data.episodes.map((r) => keys.map((k) => r[k]).join(","))];
  save(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }), "episodes.csv");
});
$("pdf").addEventListener("click", async () => {
  const content = body();
  if (content.get("detector") === "both") content.set("detector", "forest");
  content.set("marks", JSON.stringify(marks));
  $("pdf").disabled = true;
  const res = await send("/report", content, "Writing the report ...");
  if (res) save(await res.blob(), "ecg_report.pdf");
  $("pdf").disabled = false;
});
// after "back", the browser may restore old form values: start from a clean page
form.reset();
