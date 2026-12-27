const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const zones = $$(".zone");

// Tables, images, text and audio each have their own steps; some share names, so look them up by family.
const RECIPES = JSON.parse($("#recipes").textContent);
const FAMILIES = Object.fromEntries(["tables", "images", "text", "audio"].map((name, i) => [name, {
  steps: Object.values(RECIPES[i]).flat(),
  // The order the app runs them in, as the chips are listed. A key is "name#n": a step can be used twice.
  order: Object.fromEntries($$(`.group[data-family="${name}"] .chip[data-name]`).map((chip, at) => [chip.dataset.name, at])),
}]));

const state = {
  focus: null,     // open section (1, 2, 3) or null for the kitchen
  kind: null,      // tables, images, text, audio or video
  data: null,      // the loaded dataset
  cooked: null,    // the cleaned result; cleared when the data or recipe changes
  chosen: new Map(), // step key -> its settings
  learned: new Map(), // step key -> what a loaded recipe already learned
  use: new Set(),     // which of the loaded tables to clean
  references: [],     // extra files to look things up in
  order: [],         // the same keys, in the order they will run
  mode: "separate",  // how several files are handled: separate, stack or join
  joinFiles: new Set(), // which of them a join uses
  source: null,      // what was loaded, so text can be read again in other units
  shown: 0,          // which cleaned table Serve is showing
  busy: false,
  cooking: false,
};

/* ---------- animation ---------- */

const calm = matchMedia("(prefers-reduced-motion: reduce)");
const moving = () => Boolean(window.anime) && !calm.matches;

function animate(targets, props) {
  if (!moving()) return null;
  return anime.animate(targets, { duration: 450, ease: "outCubic", ...props });
}

function reveal(elements, gap = 40, distance = 10) {
  if (elements.length) animate(elements, { opacity: [0, 1], translateY: [distance, 0], delay: anime?.stagger(gap) });
}

function countTo(node, from, to) {
  node.textContent = to;
  if (!moving()) return;
  const counter = { value: from };
  anime.animate(counter, {
    value: to, duration: 1100, delay: 700, ease: "outExpo",
    onBegin: () => { node.textContent = from; },
    onUpdate: () => { node.textContent = Math.round(counter.value); },
    onComplete: () => { node.textContent = to; },
  });
}

let loading = null;
function setLoading(on) {
  $("#loader").hidden = !on;
  loading?.cancel();
  loading = on ? animate("#loader i", { translateX: ["-100%", "290%"], duration: 1100, ease: "inOutSine", loop: true }) : null;
}

/* ---------- layout: the kitchen, and a section in focus ---------- */

// Narrow screens stack the sections above and below the cube.
function arrangement() {
  const w = innerWidth, h = innerHeight;
  if (w / h < .85) {
    const s = Math.min(w / 1350, .42);
    return {
      cube: { y: -h * .11, unit: Math.min(27, w / 15) }, say: h * .04,
      rest: [`translate3d(0px,${-h * .33}px,0px) scale(${s})`, `translate3d(0px,${h * .2}px,0px) scale(${s})`, `translate3d(0px,${h * .39}px,0px) scale(${s})`],
    };
  }
  const fit = Math.min(w / 1280, h / 800);
  return {
    cube: { y: -55 * fit, unit: 34 * fit }, say: 132 * fit,
    rest: [
      `scale(${fit}) translate3d(-415px,-95px,-60px) rotateY(34deg) scale(.43)`,
      `scale(${fit}) translate3d(0px,284px,0px) rotateX(36deg) scale(.4)`,
      `scale(${fit}) translate3d(415px,-95px,-60px) rotateY(-34deg) scale(.43)`,
    ],
  };
}

const AWAY = [
  "translate3d(-110vw,-10vh,0px) rotateY(60deg) scale(.4)",
  "translate3d(0px,110vh,0px) rotateX(60deg) scale(.4)",
  "translate3d(110vw,-10vh,0px) rotateY(-60deg) scale(.4)",
];

function layout() {
  const { cube, say, rest } = arrangement();
  Cube.place(cube);
  document.documentElement.style.setProperty("--say", `${say}px`);
  document.documentElement.style.setProperty("--hit", `${cube.y}px`);

  zones.forEach((zone, index) => {
    const on = state.focus === index + 1;
    const wide = innerWidth >= 1200;
    const width = on ? Math.min(1100, innerWidth - (wide ? 200 : 20)) : 1000;
    const height = on ? innerHeight - 100 : 640;
    Object.assign(zone.style, {
      width: `${width}px`, height: `${height}px`, left: `${-width / 2}px`, top: `${-height / 2}px`,
      transform: state.focus === null ? rest[index] : on ? "translate3d(0px,32px,0px)" : AWAY[index],
    });
    zone.classList.toggle("on", on);
    zone.classList.toggle("away", state.focus !== null && !on);
    zone.querySelector(".body").inert = !on;
  });
  document.body.classList.toggle("focused", state.focus !== null);
  Cube.set({ focused: state.focus !== null });
}

function go(step) {
  if (state.cooking) stopCooking();
  state.focus = step;
  document.activeElement?.blur();
  layout();
}
addEventListener("resize", layout);
addEventListener("keydown", (event) => { if (event.key === "Escape" && state.focus) go(null); });
$("#home").addEventListener("click", () => go(null));
zones.forEach((zone) => {
  const step = Number(zone.dataset.step);
  zone.addEventListener("click", (event) => {
    if (state.focus !== step && !event.target.closest(".body")) go(step);
  });
  zone.addEventListener("keydown", (event) => { if (event.key === "Enter" && event.target === zone) go(step); });
  // Focusing something inside must never scroll the whole page sideways.
  zone.addEventListener("focusin", () => scrollTo(0, 0));
});

/* ---------- what the sections and the cube say ---------- */

function refresh() {
  const { data, cooked, chosen, cooking } = state;
  const notes = [
    data ? `✓ ${describeData(data)} added` : "nothing yet",
    chosen.size ? `✓ ${chosen.size} step${chosen.size > 1 ? "s" : ""} chosen` : "no steps yet",
    cooked ? "✓ ready to taste" : "not cooked yet",
  ];
  [data, chosen.size, cooked].forEach((done, index) => {
    const note = $(`#state-${index + 1}`);
    note.textContent = notes[index];
    note.classList.toggle("ok", Boolean(done));
  });

  const ready = Boolean(data && chosen.size && !cooked);
  document.body.classList.toggle("ready", ready && !cooking);
  Cube.set({ ready });
  if (!cooking) {
    $("#title").textContent = cooked ? "Served" : ready ? "Let’s cook" : "Data Kitchen";
    $("#subtitle").textContent = cooked ? `${describeResult(cooked)}. Open Serve.`
      : ready ? "Tap the cube" : data ? "Now pick a recipe"
      : chosen.size ? "Now add your ingredients" : "Add ingredients, then pick a recipe";
  }
  $("#to-recipe").disabled = !data;
  $("#nothing").hidden = Boolean(cooked);
  $("#served").hidden = !cooked;
}

const totalRows = (tables, key) => tables.reduce((sum, table) => sum + (key ? table[key].rows : table.rows), 0);
const isImages = () => state.kind === "images";
const isText = () => state.kind === "text";
const isAudio = () => state.kind === "audio";
const isMedia = () => isImages() || isAudio(); // sets of files with classes, kept on disk and exported as a zip
const family = () => isImages() ? "images" : isText() ? "text" : isAudio() ? "audio" : "tables";
const unitName = () => isImages() ? "images" : isText() ? "documents" : isAudio() ? "clips" : "rows";
const describeData = (data) => data.kind === "images" ? `${data.summary.images} images`
  : data.kind === "audio" ? `${data.summary.clips} clips`
  : data.kind === "text" ? `${data.summary.documents} documents`
    : `${data.tables.length > 1 ? `${data.tables.length} files, ` : ""}${totalRows(data.tables)} rows`;
const describeResult = (cooked) => cooked.tables ? `${totalRows(cooked.tables, "after")} clean rows`
  : cooked.after.clips !== undefined ? `${cooked.after.clips} clean clips`
  : cooked.after.documents === undefined ? `${cooked.after.images} clean images` : `${cooked.after.documents} clean documents`;

/* ---------- messages and requests ---------- */

let statusTimer;
function setStatus(message, isError = false) {
  const status = $("#status");
  clearTimeout(statusTimer);
  status.textContent = message;
  status.className = isError ? "error" : "";
  status.hidden = !message;
  if (!message) return;
  animate(status, { opacity: [0, 1], translateY: [16, 0], duration: 300 });
  if (!isError) statusTimer = setTimeout(() => { status.hidden = true; }, 6000);
}
$("#status").addEventListener("click", () => setStatus(""));

// On a shared server, running your own Python is for the owner only.
const OWNER = document.body.dataset.owner === "1";

async function send(url, fields) {
  const form = new FormData();
  Object.entries(fields).forEach(([name, value]) => {
    if (value === undefined) return;
    if (Array.isArray(value)) value.forEach((item) => item instanceof File ? form.append(name, item, item.webkitRelativePath || item.name) : form.append(name, item));
    else form.set(name, value);
  });
  const response = await fetch(url, { method: "POST", body: form, headers: { "X-Data-Kitchen": "1" } });
  if (response.status === 401) { location.href = "/login"; throw new Error("Please sign in again"); }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(body.error || `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return response;
}

const TASK_BUTTONS = ".kind, #unit, #text-column, #label-column, #download-removed, #add-reference, #apply-labels, #add-labels, #find-spellings, #save-recipe, #pick-folder, #list-files, #load-kaggle, #verify-key, #download, #test-mongo, #save";

// One task at a time, with a loading bar and any failure shown.
async function run(message, task) {
  if (state.busy) return;
  state.busy = true;
  setLoading(true);
  $$(TASK_BUTTONS).forEach((button) => { button.disabled = true; });
  setStatus(message);
  try {
    setStatus((await task()) || "");
  } catch (error) {
    if (error.status === 410) { forget(); go(1); }
    setStatus(error.message, true);
  } finally {
    state.busy = false;
    setLoading(false);
    $$(TASK_BUTTONS).forEach((button) => { button.disabled = false; });
    refresh();
  }
}

/* ---------- ingredients ---------- */

const EMPTY_DROP = "Drop files here or click to browse";

function forget() {
  state.data = state.cooked = state.source = null;
  $("#text-box").hidden = true;
  $("#unit-row").hidden = !isText();
  $("#zone").classList.remove("has");
  $("#file-name").textContent = EMPTY_DROP;
  $("#suggest").hidden = true;
  $("#combine").hidden = true;
  $("#found").hidden = true;
  $("#labels-box").hidden = true;
  $("#together-box").hidden = true;
  $("#reference-row").hidden = true;
  $("#reference-names").textContent = "For looking up values or checking IDs. It is not cleaned.";
  $("#columns").replaceChildren();
  $("#spelling-groups").replaceChildren();
  $("#merge-spellings").hidden = true;
  state.references = [];
  renderRecipe();
  refresh();
}

function clearKaggleFiles() {
  $("#kaggle-files").replaceChildren();
  $("#file-picker").hidden = true;
}

const kaggleFields = () => ({ kaggle: $("#kaggle").value, username: $("#username").value, key: $("#key").value });
const pickedFiles = () => $$('#kaggle-files .chip[aria-pressed="true"]').map((chip) => chip.dataset.file);

const KINDS = {
  tables: "One or many CSV or Excel files, or a zip. Every Excel sheet is loaded.",
  images: "A zip or folder of images. Classes come from sub-folders or a label file; YOLO, VOC, COCO boxes and masks are read too.",
  text: "Text, CSV, TSV, JSON or JSON Lines files, a zip or a folder. Folder names can give the class.",
  audio: "A zip or folder of WAV, MP3, FLAC, OGG or AIFF files. Classes come from sub-folders or a label file.",
  video: "Video files or a zip. You get a table of their details.",
};
const ACCEPT = JSON.parse($("#accept").textContent);

function setKind(kind) {
  if (state.busy || kind === state.kind) return;
  state.kind = kind;
  $("#format").value = kind === "text" ? "jsonl" : "csv";
  state.chosen.clear();
  state.learned.clear();
  state.order = [];
  $$(".kind").forEach((button) => button.setAttribute("aria-pressed", button.dataset.kind === kind));
  $("#kinds").classList.add("compact");
  $("#kind-question").textContent = "A file from your computer, or straight from Kaggle.";
  $("#sources").hidden = false;
  $("#file").accept = ACCEPT[kind];
  $("#drop-hint").textContent = KINDS[kind];
  $("#folder-row").hidden = !isMedia() && !isText();
  $("#list-files").hidden = isMedia();
  $("#kaggle").value = "";
  clearKaggleFiles();
  forget();
  showFamily();
  renderRecipe();
  reveal([...$("#sources").children], 70);
}
$$(".kind").forEach((button) => button.addEventListener("click", () => setKind(button.dataset.kind)));

// Each kind of data is offered only its own steps. Audio and video use some table steps.
const KIND_STEPS = JSON.parse($("#kind-steps").textContent);
const offered = (name) => !KIND_STEPS[state.kind] || name in KIND_STEPS[state.kind];
const FILE_NOTE = "These work on the table of file details (length, size, format). Steps that process the media itself are not built yet.";
const KIND_NOTES = {
  text: "These work on the text of each document. Privacy masking looks for patterns, so it does not find names or addresses.",
  audio: "These decode and edit the sound itself. M4A and AAC files need FFmpeg installed. Noise reduction removes steady hiss, not other voices.",
  video: FILE_NOTE,
};

// Show the groups and chips this kind offers, narrowed to those matching a search.
function filterSteps(wanted = "") {
  $$(".group[data-family]").forEach((group) => {
    const chips = [...group.querySelectorAll(".chip[data-name]")];
    chips.forEach((chip) => {
      chip.hidden = !offered(chip.dataset.name) || !`${chip.textContent} ${chip.title}`.toLowerCase().includes(wanted);
    });
    // Your own step is plain pandas, so text can use it too.
    let hidden = !state.kind || (group.id === "custom" && !OWNER) || (group.dataset.family !== family() && !(group.id === "custom" && isText()));
    if (chips.length) hidden ||= chips.every((chip) => chip.hidden);
    if (group.id === "spellings") hidden ||= state.kind !== "tables";
    group.hidden = hidden;
    group.open = Boolean(wanted) && chips.length > 0; // collapsed again once the search is cleared
  });
}

function showFamily() {
  $("#search").value = "";
  filterSteps();
  const own = KIND_STEPS[state.kind];
  $("#step-count").textContent = !state.kind ? "Choose a data type in Ingredients to see its"
    : own ? Object.keys(own).length : $("#step-count").dataset[family()];
  $("#kind-note").hidden = !KIND_NOTES[state.kind];
  $("#kind-note").textContent = KIND_NOTES[state.kind] || "";
}

// `source` is either a list of files or the Kaggle fields.
function loadDataset(source) {
  if (state.busy) return;
  forget();
  run(isImages() ? "Loading and examining your images…" : isAudio() ? "Reading your audio files…" : "Loading your dataset…", async () => {
    state.data = await (await send("/api/inspect", { kind: state.kind, unit: isText() ? $("#unit").value : undefined, ...source })).json();
    state.source = source;
    const { name, tables, summary: found, suggested, problems, keeps_raw: keepsRaw } = state.data;
    $("#file-name").textContent = `✓ ${name}`;
    $("#zone").classList.add("has");
    showSuggested();
    let summary;
    if (tables) {
      showCombine();
      showTableExtras();
      summary = `${totalRows(tables)} rows in ${tables.length} table${tables.length > 1 ? "s" : ""}.`;
    } else if (isText()) {
      showText();
      summary = `${found.documents} documents loaded.`;
    } else if (isAudio()) {
      showAudioFound();
      showLabelChoices(state.data.labels_from);
      summary = `${found.clips} clips loaded.`;
    } else {
      showFound();
      showLabelChoices(state.data.labels_from);
      summary = `${found.images} images loaded.`;
    }
    if (!keepsRaw) summary += isMedia() ? " Kaggle originals are deleted after cooking." : " The downloaded Kaggle files have already been deleted.";
    if (problems.length) summary += ` Note: ${problems.join("; ")}`;
    return summary;
  });
}

function showSuggested() {
  const { name, suggested } = state.data;
  const names = suggested.map(([step, params]) => {
    const { label } = definition(step);
    return params.columns ? `${label} (${params.columns})` : label;
  });
  $("#suggested").textContent = `Recommended for ${name}: ${names.join(", ")}`;
  $("#suggest").hidden = !names.length;
}

const plural = (count, word, many = `${word}s`) => `${count} ${count === 1 ? word : many}`;

function showFound() {
  const { summary: found } = state.data;
  const classes = Object.entries(found.classes);
  $("#found").hidden = false;
  $("#found-title").textContent = [
    plural(found.images, "image"), plural(classCount(found), "class", "classes"), plural(found.sizes, "different size"),
    found.boxes && plural(found.boxes, "box", "boxes"), found.masks && plural(found.masks, "mask"),
  ].filter(Boolean).join(", ");
  fillTable($("#classes"), ["Class", "Images"], classes);
  $("#classes").parentElement.hidden = !classCount(found);
}

function showAudioFound() {
  const { summary: found } = state.data;
  $("#found").hidden = false;
  $("#found-title").textContent = [
    plural(found.clips, "clip"), plural(classCount(found), "class", "classes"), `${found.minutes} minutes`,
    `typically ${found.median_seconds} s, longest ${found.longest_seconds} s`,
    plural(found.rates, "sample rate"), plural(found.channels, "channel layout"),
  ].filter(Boolean).join(", ");
  fillTable($("#classes"), ["Class", "Clips"], Object.entries(found.classes));
  $("#classes").parentElement.hidden = !classCount(found);
}

function showText() {
  const { summary: found, columns, structured, unit, sample } = state.data;
  $("#found").hidden = false;
  $("#found-title").textContent = [
    plural(found.documents, "document"), plural(found.words, "word"), `${found.vocabulary} different words`,
    classCount(found) && plural(classCount(found), "class", "classes"),
  ].filter(Boolean).join(", ");
  fillTable($("#classes"), ["Class", "Documents"], Object.entries(found.classes));
  $("#classes").parentElement.hidden = !classCount(found);
  // Tables say which column is which; plain files are split into documents instead.
  $("#unit-row").hidden = structured;
  if (!structured) $("#unit").value = unit;
  $("#text-box").hidden = false;
  $("#text-columns").hidden = !structured;
  $("#text-column").replaceChildren(...columns.map((column) => element("option", column)));
  $("#label-column").replaceChildren(...["", ...columns].map((column) => Object.assign(element("option", column || "no label"), { value: column })));
  $("#text-column").value = state.data.text_column;
  $("#label-column").value = state.data.label_column;
  fillTable($("#sample"), sample.columns, sample.rows);
}

$$("#text-column, #label-column").forEach((select) => select.addEventListener("change", () => run("Reading those columns…", async () => {
  const chosen = { text_column: $("#text-column").value, label_column: $("#label-column").value };
  try {
    Object.assign(state.data, await (await send("/api/text/columns", { id: state.data.id, ...chosen })).json());
    state.cooked = null;
    showSuggested();
  } finally {
    showText(); // on failure this puts the old choices back
  }
  return "Columns updated.";
})));

$("#unit").addEventListener("change", () => { if (state.source) loadDataset(state.source); });

// Classes can come from a table, unless the images already carry boxes.
function showLabelChoices(selected) {
  const tables = state.data.label_tables;
  $("#labels-box").hidden = Boolean(state.data.summary.boxes);
  $("#label-choices").hidden = $("#apply-labels").hidden = !tables.length;
  $("#label-table").replaceChildren(...tables.map((table) => element("option", table.name)));
  if (tables.some((table) => table.name === selected)) $("#label-table").value = selected;
  showLabelColumns();
}

function showLabelColumns() {
  const table = state.data.label_tables.find((item) => item.name === $("#label-table").value);
  if (!table) return;
  $("#label-file-column").replaceChildren(...table.columns.map((column) => element("option", column)));
  $("#label-file-column").value = table.file_column;
  $("#label-columns").replaceChildren(...table.columns.map((column) => {
    const chip = element("button", column, "chip");
    chip.type = "button";
    chip.setAttribute("aria-pressed", table.label_columns.includes(column));
    chip.addEventListener("click", () => chip.setAttribute("aria-pressed", chip.getAttribute("aria-pressed") !== "true"));
    return chip;
  }));
}
$("#label-table").addEventListener("change", showLabelColumns);

async function relabel(fields) {
  const body = await (await send(`/api/${state.kind}/labels`, { id: state.data.id, separator: $("#label-separator").value, ...fields })).json();
  Object.assign(state.data, body);
  state.cooked = null;
  if (isAudio()) showAudioFound(); else showFound();
  showSuggested();
  showLabelChoices(body.labels_from);
  return `${plural(body.labelled, isAudio() ? "clip" : "image")} labelled from ${body.labels_from}.`;
}

$("#apply-labels").addEventListener("click", () => run("Reading the labels…", () => relabel({
  table: $("#label-table").value, file_column: $("#label-file-column").value,
  label_columns: JSON.stringify($$('#label-columns .chip[aria-pressed="true"]').map((chip) => chip.textContent)),
})));
$("#add-labels").addEventListener("click", () => $("#labels-file").click());
$("#labels-file").addEventListener("change", () => {
  const files = [...$("#labels-file").files];
  $("#labels-file").value = "";
  if (files.length) run("Reading the labels…", () => relabel({ file: files }));
});

function showTableExtras() {
  const { tables } = state.data;
  const names = [...new Set(tables.flatMap((t) => t.column_names))];
  $("#columns").replaceChildren(...names.map((name) => Object.assign(document.createElement("option"), { value: name })));
  const spreadsheet = state.kind === "tables";
  $("#reference-row").hidden = !spreadsheet;
  const together = tables.flatMap((t) => t.missing_together.map((pair) =>
    [...(tables.length > 1 ? [t.name] : []), pair.columns.join(" and "), pair.rows, `${pair.overlap}%`]));
  $("#together-box").hidden = !spreadsheet || !together.length;
  fillTable($("#together"), [...(tables.length > 1 ? ["File"] : []), "Columns", "Rows missing both", "Overlap"], together);
  renderRecipe();
}

$("#add-reference").addEventListener("click", () => $("#reference").click());
$("#reference").addEventListener("change", () => {
  const files = [...$("#reference").files];
  $("#reference").value = "";
  if (!files.length) return;
  run("Reading the reference file…", async () => {
    const body = await (await send("/api/reference", { id: state.data.id, file: files })).json();
    state.references = body.references;
    state.cooked = null;
    $("#reference-names").textContent = `Added: ${body.references.map((r) => r.name).join(", ")}`;
    renderRecipe();
    return "Reference file added. Use it with Look up or Check IDs in the recipe.";
  });
});

function showCombine() {
  const { tables, shared_columns: shared, same_columns: same } = state.data;
  $("#combine").hidden = tables.length < 2;
  state.use = new Set(tables.map((t) => t.name));
  $("#use-files").replaceChildren(...tables.map((table) => {
    const chip = element("button", table.name, "chip");
    chip.type = "button";
    chip.setAttribute("aria-pressed", "true");
    chip.addEventListener("click", () => {
      if (state.use.has(table.name) && state.use.size > 1) state.use.delete(table.name);
      else state.use.add(table.name);
      chip.setAttribute("aria-pressed", state.use.has(table.name));
      state.cooked = null;
      refresh();
    });
    return chip;
  }));
  $("#combine-title").textContent = `${tables.length} files loaded`;
  $("#combine-hint").textContent = same
    ? "They all have the same columns, so stacking them may make sense."
    : "Keep them separate to clean each with the same recipe, or join them on a column they share.";
  // Begin with all files if they share a column, else the first pair that does.
  const pair = tables.flatMap((a, i) => tables.slice(i + 1).map((b) => [a, b]))
    .find(([a, b]) => a.column_names.some((column) => b.column_names.includes(column)));
  state.joinFiles = new Set((shared.length ? tables : pair || []).map((t) => t.name));
  $("#join-files").replaceChildren(...tables.map((table) => {
    const chip = element("button", table.name, "chip");
    chip.type = "button";
    chip.addEventListener("click", () => {
      if (state.joinFiles.has(table.name)) state.joinFiles.delete(table.name);
      else state.joinFiles.add(table.name);
      state.cooked = null;
      showJoinKeys();
      refresh();
    });
    return chip;
  }));
  showJoinKeys();
  $('#modes [data-mode="join"]').hidden = !pair || state.kind !== "tables";
  fillTable($("#files"), ["File", "Rows", "Columns", "Missing", "Duplicates"],
    tables.map((t) => [t.name, t.rows, t.columns, t.missing, t.duplicates]));
  setMode("separate");
}

// Offer only the columns that every chosen file has.
function showJoinKeys() {
  const chosen = state.data.tables.filter((t) => state.joinFiles.has(t.name));
  const keys = chosen.length < 2 ? [] : chosen[0].column_names.filter((c) => chosen.every((t) => t.column_names.includes(c)));
  $$("#join-files .chip").forEach((chip) => chip.setAttribute("aria-pressed", state.joinFiles.has(chip.textContent)));
  const previous = $("#join-key").value;
  $("#join-key").replaceChildren(...(keys.length ? keys.map((column) => element("option", column)) : [element("option", "no shared column")]));
  if (keys.includes(previous)) $("#join-key").value = previous;
}

function setMode(mode) {
  state.mode = mode;
  state.cooked = null;
  $$("#modes .chip").forEach((chip) => chip.setAttribute("aria-pressed", chip.dataset.mode === mode));
  $("#join-options").hidden = mode !== "join";
  refresh();
}
$$("#modes .chip").forEach((chip) => chip.addEventListener("click", () => setMode(chip.dataset.mode)));
$$("#join-key, #join-how").forEach((select) => select.addEventListener("change", () => { state.cooked = null; refresh(); }));

function upload(files) {
  if (!files.length) return;
  $("#kaggle").value = "";
  clearKaggleFiles();
  loadDataset({ file: [...files] });
}

$("#file").addEventListener("change", () => {
  upload($("#file").files);
  $("#file").value = ""; // so choosing the same files again reloads them
});

const drop = $("#zone");
["dragenter", "dragover"].forEach((type) => drop.addEventListener(type, () => drop.classList.add("over")));
["dragleave", "drop"].forEach((type) => drop.addEventListener(type, () => drop.classList.remove("over")));
drop.addEventListener("drop", (event) => upload(event.dataTransfer.files));
$("#pick-folder").addEventListener("click", () => $("#folder").click());
$("#folder").addEventListener("change", () => {
  // Hidden and system files in the folder are not part of the dataset.
  upload([...$("#folder").files].filter((file) => !file.name.startsWith(".")));
  $("#folder").value = "";
});
// Stop the browser opening a file that is dropped elsewhere on the page.
["dragover", "drop"].forEach((type) => addEventListener(type, (event) => event.preventDefault()));

$("#kaggle").addEventListener("input", () => { clearKaggleFiles(); forget(); });
$("#kaggle").addEventListener("keydown", (event) => { if (event.key === "Enter") $("#load-kaggle").click(); });
$("#load-kaggle").addEventListener("click", () => {
  if ($("#kaggle-files").children.length && !pickedFiles().length) return setStatus("Pick at least one file.", true);
  loadDataset({ ...kaggleFields(), kaggle_files: JSON.stringify(pickedFiles()) });
});

$("#list-files").addEventListener("click", () => run("Asking Kaggle…", async () => {
  clearKaggleFiles();
  forget();
  const body = await (await send("/api/kaggle/files", kaggleFields())).json();
  // Files of the chosen kind are picked to begin with; if there are none, everything is.
  const extensions = ACCEPT[state.kind].split(",");
  const matching = body.files.filter((file) => extensions.includes(file.name.slice(file.name.lastIndexOf(".")).toLowerCase()));
  $("#kaggle-files").replaceChildren(...body.files.map((file) => {
    const chip = element("button", `${file.name} (${Math.ceil(file.size / 1024)} KB)`, "chip");
    chip.type = "button";
    chip.dataset.file = file.name;
    chip.setAttribute("aria-pressed", !matching.length || matching.includes(file));
    chip.addEventListener("click", () => {
      chip.setAttribute("aria-pressed", chip.getAttribute("aria-pressed") !== "true");
      forget();
    });
    return chip;
  }));
  $("#file-picker").hidden = !body.files.length;
  return body.files.length ? `${body.files.length} file(s) found. Choose them, then press Load dataset.` : "No supported files in this dataset.";
}));

$("#verify-key").addEventListener("click", () => run("Checking key…", async () => {
  await send("/api/kaggle/verify", kaggleFields());
  return "Kaggle accepted your key.";
}));
$("#to-recipe").addEventListener("click", () => go(2));

/* ---------- recipe ---------- */

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function settingControl(key, step, param, values) {
  const label = element("label", param.label, "field");
  let input;
  if (param.type === "choice" || param.type === "table") {
    input = document.createElement("select");
    const choices = param.type === "choice" ? param.choices
      : ["", ...(state.data?.tables || []).map((t) => t.name), ...state.references.map((r) => r.name)];
    input.append(...choices.map((choice) => Object.assign(element("option", choice || "choose a file"), { value: choice })));
  } else if (param.type === "lines") {
    input = document.createElement("textarea");
    input.rows = 3;
  } else {
    input = document.createElement("input");
    input.type = param.type === "column" ? "text" : param.type;
    if (param.type === "column") input.setAttribute("list", "columns");
    input.step = "any";
  }
  input.placeholder = param.placeholder || "";
  input.value = values[param.name];
  input.addEventListener("input", () => {
    values[param.name] = param.type === "number" ? Number(input.value) : input.value;
    state.learned.delete(key); // different settings, so learn again
    state.cooked = null;
    refresh();
  });
  label.append(input);
  return label;
}

const stepName = (key) => key.split("#")[0];
const isCustom = (key) => stepName(key) === "custom";
const definition = (name) => FAMILIES[family()].steps.find((step) => step.name === name);
let stepCount = 0;
const newKey = (name) => `${name}#${(stepCount += 1)}`;

// A new built-in step goes before the first built-in that normally comes after it.
function addStep(name, settings, at = null) {
  const key = newKey(name);
  state.chosen.set(key, settings);
  if (at === null) {
    at = state.order.length;
    if (name !== "custom") {
      const { order } = FAMILIES[family()];
      const next = state.order.findIndex((other) => !isCustom(other) && order[stepName(other)] > order[name]);
      if (next >= 0) at = next;
    }
  }
  state.order.splice(at, 0, key);
  return key;
}

function removeStep(key) {
  state.chosen.delete(key);
  state.learned.delete(key);
  state.order = state.order.filter((other) => other !== key);
}

function moveStep(index, by) {
  const [key] = state.order.splice(index, 1);
  state.order.splice(index + by, 0, key);
  recipeChanged();
}

function iconButton(text, label, onClick, disabled = false) {
  const button = element("button", text, "icon");
  button.type = "button";
  button.disabled = disabled;
  button.setAttribute("aria-label", label);
  button.title = label;
  button.addEventListener("click", onClick);
  return button;
}

function codeControl(settings) {
  const label = element("label", "Code", "field");
  const area = document.createElement("textarea");
  area.rows = 5;
  area.spellcheck = false;
  area.value = settings.code;
  area.addEventListener("input", () => { settings.code = area.value; state.cooked = null; refresh(); });
  label.append(area);
  return label;
}

function renderRecipe() {
  const used = new Set(state.order.map(stepName));
  $$(".chip[data-name]").forEach((chip) => chip.setAttribute("aria-pressed", used.has(chip.dataset.name)));
  $$(".group").forEach((group) => {
    const badge = group.querySelector(".badge");
    if (!badge) return;
    const count = group.querySelectorAll('.chip[aria-pressed="true"]').length;
    badge.textContent = `${count} selected`;
    badge.hidden = !count;
  });

  const items = state.order.map((key, index) => {
    const settings = state.chosen.get(key);
    const step = isCustom(key) ? null : definition(stepName(key));
    const title = step ? step.label : settings.title;
    const item = document.createElement("li");
    const line = element("div", "", "line");
    line.append(element("b", index + 1), element("span", title));
    if (state.learned.has(key)) line.append(element("em", "saved values", "saved"));
    line.append(
      ...(step?.params.length ? [iconButton("＋", `Use ${title} again`, () => { addStep(step.name, defaults(step.name), index + 1); recipeChanged(); })] : []),
      iconButton("↑", `Move ${title} earlier`, () => moveStep(index, -1), index === 0),
      iconButton("↓", `Move ${title} later`, () => moveStep(index, 1), index === state.order.length - 1),
      iconButton("×", `Remove ${title}`, () => { removeStep(key); recipeChanged(); }));
    item.append(line);
    const controls = step ? step.params.map((param) => settingControl(key, step, param, settings)) : [codeControl(settings)];
    if (controls.length) {
      const box = element("div", "", "params");
      box.append(...controls);
      item.append(box);
    }
    return item;
  });
  $("#order").replaceChildren(...(items.length ? items : [element("li", "Nothing picked yet", "muted small")]));
}

function recipeChanged() {
  state.cooked = null;
  renderRecipe();
  refresh();
}

const defaults = (name) => ({
  ...Object.fromEntries(definition(name).params.map((p) => [p.name, p.default])),
  ...KIND_STEPS[state.kind]?.[name],
});

$$(".chip[data-name]").forEach((chip) => chip.addEventListener("click", () => {
  const { name } = chip.dataset;
  const existing = state.order.filter((key) => stepName(key) === name);
  if (existing.length) existing.forEach(removeStep);
  else addStep(name, defaults(name));
  animate(chip, { scale: [.92, 1], duration: 400, ease: "outBack" });
  recipeChanged();
}));

$("#add-custom").addEventListener("click", () => {
  const code = $("#custom-code").value;
  if (!/def\s+clean\s*\(/.test(code)) return setStatus("Your code needs a function called clean(df).", true);
  const mine = state.order.filter(isCustom).length + 1;
  addStep("custom", { title: $("#custom-title").value.trim() || `My step ${mine}`, code });
  recipeChanged();
});

$("#clear").addEventListener("click", () => { state.chosen.clear(); state.learned.clear(); state.order = []; recipeChanged(); });
$("#done").addEventListener("click", () => go(null));

$("#apply-suggested").addEventListener("click", () => {
  // Replaces the built-in steps and keeps your own.
  state.order.filter((key) => !isCustom(key)).forEach(removeStep);
  state.data.suggested.forEach(([name, params]) => addStep(name, { ...defaults(name), ...params }));
  recipeChanged();
  reveal($$("#order > li"));
});

/* ---------- saved recipes ---------- */

$("#load-recipe").addEventListener("click", () => $("#recipe-file").click());
$("#recipe-file").addEventListener("change", async () => {
  const [file] = $("#recipe-file").files;
  if (!file) return;
  try {
    const recipe = JSON.parse(await file.text());
    if (recipe.data_kitchen_recipe !== 1 || !Array.isArray(recipe.steps)) throw new Error("not a recipe");
    const made = ["images", "text", "audio"].includes(recipe.kind) ? recipe.kind : "tables";
    if (!state.kind) return setStatus("Choose a data type in Ingredients first.", true);
    if (made !== family()) return setStatus(`This recipe is for ${made}.`, true);
    const unknown = recipe.steps.filter((s) => s.name !== "custom" && !definition(s.name)).map((s) => s.name);
    if (unknown.length) return setStatus(`The recipe has unknown steps: ${unknown.join(", ")}`, true);
    const others = recipe.steps.filter((s) => s.name !== "custom" && !offered(s.name)).map((s) => definition(s.name).label);
    if (others.length) return setStatus(`These steps do not apply to ${state.kind}: ${others.join(", ")}`, true);
    state.chosen.clear();
    state.learned.clear();
    state.order = [];
    recipe.steps.forEach((step) => {
      const params = { ...step.params };
      if (step.name === "drop_threshold") params.threshold *= 100;
      const settings = step.name === "custom" ? { title: params.title || "My step", code: params.code || "" }
        : { ...defaults(step.name), ...params };
      const key = addStep(step.name, settings, state.order.length);
      if (step.learned) state.learned.set(key, step.learned);
    });
    recipeChanged();
    setStatus(recipe.steps.some((s) => s.name === "custom")
      ? "Recipe loaded. It contains Python code: read it before cooking." : `Recipe loaded: ${recipe.steps.length} steps.`);
  } catch (error) {
    setStatus("That file is not a Data Kitchen recipe.", true);
  } finally {
    $("#recipe-file").value = "";
  }
});

/* ---------- reviewing similar spellings ---------- */

$("#find-spellings").addEventListener("click", () => {
  if (!state.data) return setStatus("Load your data first.", true);
  run("Comparing spellings…", async () => {
    const wanted = $("#spelling-column").value.trim();
    const body = await (await send("/api/spellings", { id: state.data.id, column: wanted, similarity: $("#spelling-similarity").value })).json();
    $("#spelling-groups").replaceChildren(...body.groups.map((group) => {
      const row = element("div", "", "spelling");
      const merge = Object.assign(document.createElement("input"), { type: "checkbox", checked: true });
      merge.setAttribute("aria-label", `Merge into ${group.to}`);
      const to = Object.assign(document.createElement("input"), { type: "text", value: group.to });
      to.setAttribute("aria-label", "Replace with");
      const found = element("span", group.values.map(([value, count]) => `${value} (${count})`).join(", "), "muted small");
      row.append(merge, to, found);
      row.values = group.values.map(([value]) => value);
      row.column = wanted;
      return row;
    }));
    $("#merge-spellings").hidden = !body.groups.length;
    return body.groups.length ? `${body.groups.length} groups found. Untick any that are different things.` : "No similar spellings found.";
  });
});

$("#merge-spellings").addEventListener("click", () => {
  const rows = $$("#spelling-groups .spelling").filter((row) => row.querySelector('input[type="checkbox"]').checked);
  if (!rows.length) return setStatus("Tick at least one group.", true);
  const mapping = rows.flatMap((row) => {
    const to = row.querySelector('input[type="text"]').value.trim();
    return row.values.filter((value) => value !== to && !value.includes("=>") && !value.includes("\n")).map((value) => `${value} => ${to}`);
  }).join("\n");
  if (!mapping) return setStatus("Those values are already the same.", true);
  addStep("map_values", { column: rows[0].column, mapping });
  $("#spelling-groups").replaceChildren();
  $("#merge-spellings").hidden = true;
  recipeChanged();
  setStatus("Added to the recipe.");
});

$$("details.group").forEach((group) => group.addEventListener("toggle", () => {
  if (group.open) reveal([...group.querySelectorAll(".chip")], 25, 6);
}));

$("#search").addEventListener("input", () => filterSteps($("#search").value.trim().toLowerCase()));

/* ---------- cooking ---------- */

let cookRun = 0; // bumping this cancels the animation that is playing
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, calm.matches ? 0 : ms));

function stopCooking() {
  cookRun += 1;
  state.cooking = false;
  document.body.classList.remove("cooking");
  Cube.set({ cooking: false });
  refresh();
}

async function cook() {
  const current = ++cookRun;
  const data = state.data;
  state.cooking = true;
  document.body.classList.add("cooking");
  document.body.classList.remove("ready");
  Cube.set({ cooking: true });
  Cube.light(.6);
  $("#title").textContent = "Cooking";
  $("#subtitle").textContent = "Working through your recipe";
  setLoading(true);

  const steps = state.order.map((key) => {
    const params = { ...state.chosen.get(key) };
    if (stepName(key) === "drop_threshold") params.threshold /= 100; // shown as a percentage
    const step = [stepName(key), params];
    if (state.learned.has(key)) step.push(state.learned.get(key));
    return step;
  });
  let result;
  try {
    const url = { images: "/api/images/process", text: "/api/text/process", audio: "/api/audio/process", tables: "/api/process" }[family()];
    result = await (await send(url, {
      id: data.id, steps: JSON.stringify(steps), mode: state.mode, key: $("#join-key").value, how: $("#join-how").value,
      join_files: JSON.stringify([...state.joinFiles]), use: isMedia() ? undefined : JSON.stringify([...state.use]),
    })).json();
  } catch (error) {
    stopCooking();
    if (error.status === 410) { forget(); go(1); }
    setStatus(error.message, true);
    return;
  } finally {
    setLoading(false);
  }
  if (state.data !== data) return; // a different dataset was loaded meanwhile
  state.cooked = result;
  state.shown = 0;
  showResult();
  if (current !== cookRun) return refresh(); // the user moved on; the result is waiting in Serve

  // Each step once, adding up what it did across all the tables.
  const totals = new Map();
  const reports = result.tables ? result.tables.map((table) => table.report) : [result.report];
  reports.forEach((report) => report.forEach((step) => {
    const total = totals.get(step.label) || { label: step.label, rows: 0, columns: 0, cells: 0, added: 0 };
    total.added += (step.added || 0) + Math.max(0, -step.rows_removed);
    total.rows += Math.max(0, step.rows_removed);
    total.columns += Math.max(0, step.columns_removed);
    total.cells += step.cells_changed;
    totals.set(step.label, total);
  }));
  const summary = [...totals.values()];
  const pace = Math.max(350, Math.min(1000, 7000 / summary.length));
  for (const [index, step] of summary.entries()) {
    if (current !== cookRun) return;
    $("#title").textContent = step.label;
    const effect = [
      step.rows && `${step.rows} ${unitName()} removed`,
      step.added && `${step.added} ${unitName()} added`,
      step.columns && `${step.columns} columns removed`,
      step.cells && `${step.cells} cells changed`,
    ].filter(Boolean).join(", ");
    $("#subtitle").textContent = `step ${index + 1} of ${summary.length}${effect ? ` · ${effect}` : ""}`;
    Cube.light(.6 * (1 - (index + 1) / summary.length));
    await wait(pace);
  }
  if (current !== cookRun) return;
  $("#title").textContent = "Served";
  $("#subtitle").textContent = describeResult(result);
  await wait(1000);
  if (current !== cookRun) return;
  go(3);
}

$("#hit").addEventListener("click", () => {
  if (state.cooking) return;
  if (state.data && state.chosen.size && !state.cooked && !state.busy) return cook();
  Cube.flicker(); // nothing to cook yet: just play
  if (state.cooked) setTimeout(() => go(3), 900);
});

/* ---------- serve ---------- */

function fillTable(table, columns, rows) {
  const head = document.createElement("tr");
  head.append(...columns.map((column) => element("th", column)));
  table.replaceChildren(head, ...rows.map((row) => {
    const tr = document.createElement("tr");
    tr.append(...row.map((value) => {
      if (value === null) return element("td", "null", "null");
      // Dates arrive with a midnight time attached; show just the date.
      return element("td", typeof value === "string" ? value.replace(/^(\d{4}-\d\d-\d\d)T00:00:00(\.000)?Z?$/, "$1") : value);
    }));
    return tr;
  }));
}

function statCards(values) {
  $("#stats").replaceChildren(...values.map(([label, before, after]) => {
    const card = element("div", "", "stat");
    const value = element("strong", "");
    card.append(element("span", label, "muted small"), value, element("span", label === "Removed" ? unitName() : `was ${before}`, "muted small"));
    countTo(value, before, after);
    return card;
  }));
}

const reportLines = (report) => $("#report").replaceChildren(...report.map((step) => {
  if (step.note === "Applies to the download") return element("li", `${step.label}: applied to the download`);
  const inText = [
    step.rows_removed > 0 && `removed ${step.rows_removed} documents`,
    step.rows_removed < 0 && `added ${-step.rows_removed} rows`,
    step.columns_removed < 0 && `added ${plural(-step.columns_removed, "column")}`,
    step.cells_changed && `changed ${plural(step.cells_changed, "cell")}`,
  ].filter(Boolean).join(", ") || (step.note ? "" : "nothing to change");
  const effect = isText() ? inText : step.added !== undefined
    ? `removed ${step.rows_removed} ${unitName()}${step.added ? `, added ${step.added}` : ""}`
    : step.rows_removed < 0 ? `added ${-step.rows_removed} rows, changed ${step.cells_changed} cells`
      : `removed ${step.rows_removed} rows, ${step.columns_removed} columns, changed ${step.cells_changed} cells`;
  const item = element("li", `${step.label}: ${effect}`);
  if (step.note) item.append(element("strong", ` ${step.note}`, "note"));
  return item;
}));

const classCount = (found) => Object.keys(found.classes).filter((name) => name !== "(no label)").length;

function showImages() {
  const { data, cooked } = state;
  const { before, after } = cooked;
  $("#served-summary").textContent = data.keeps_raw
    ? `${data.name}: your originals are untouched; the cleaned copy is in the zip.`
    : `${data.name}: the Kaggle originals have been deleted. To change the recipe, load the dataset again.`;
  $("#download").textContent = "Download dataset ZIP";
  statCards([
    ["Images", before.images, after.images],
    ["Classes", classCount(before), classCount(after)],
    ["Sizes", before.sizes, after.sizes],
    ["Removed", 0, cooked.removed_count],
  ]);
  const names = [...new Set([...Object.keys(before.classes), ...Object.keys(after.classes)])]; // renamed ones too
  $("#class-counts").closest(".soft").hidden = !classCount(before) && !classCount(after);
  fillTable($("#class-counts"), ["Class", "Before", "After"],
    names.map((name) => [name, before.classes[name] || 0, after.classes[name] || 0]));
  for (const group of ["originals", "cleaned", "removed"]) {
    $(`#shots-${group}`).replaceChildren(...cooked[group].map((shot) => {
      const figure = document.createElement("figure");
      const image = document.createElement("img");
      image.src = shot.src;
      image.alt = shot.name;
      figure.title = shot.name;
      figure.append(image, element("figcaption", shot.caption, "muted small"));
      return figure;
    }));
  }
  $("#removed-box").hidden = !cooked.removed.length;
  $("#removed-note").textContent = `${cooked.removed.length} of ${cooked.removed_count} shown; all are listed in removed.csv`;
  const contents = [
    `the images by split${cooked.detection || cooked.masks ? "" : " and class"}`,
    cooked.detection && "YOLO and COCO box files",
    cooked.masks && "the masks",
    "manifest.csv",
    cooked.arrays.length === 1 && `${cooked.arrays[0]} (arrays ready to train on)`,
    cooked.arrays.length > 1 && `the arrays in ${cooked.arrays.length} parts`,
  ].filter(Boolean);
  $("#arrays-note").textContent = `The zip holds ${contents.join(", ")}.`
    + (cooked.arrays.length ? "" : " Add the Resize step to also get array files.");
  reportLines(cooked.report);
}

const SVG = "http://www.w3.org/2000/svg";

// A row of bars as tall as the loudest sound in each slice of the clip.
function waveform(peaks) {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "0 0 100 40");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("class", "wave");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG, "path");
  path.setAttribute("d", peaks.map((peak, x) => {
    const half = Math.max(0.4, peak / 100 * 19);
    return `M${x + .5} ${20 - half}V${20 + half}`;
  }).join(""));
  svg.append(path);
  return svg;
}

function showAudio() {
  const { data, cooked } = state;
  const { before, after } = cooked;
  $("#served-summary").textContent = data.keeps_raw
    ? `${data.name}: your originals are untouched; the cleaned copy is in the zip.`
    : `${data.name}: the Kaggle originals have been deleted. To change the recipe, load the dataset again.`;
  $("#download").textContent = "Download dataset ZIP";
  statCards([
    ["Clips", before.clips, after.clips],
    ["Classes", classCount(before), classCount(after)],
    ["Minutes", before.minutes, after.minutes],
    ["Removed", 0, cooked.removed_count],
  ]);
  const names = [...new Set([...Object.keys(before.classes), ...Object.keys(after.classes)])];
  $("#audio-classes-box").hidden = !classCount(before) && !classCount(after);
  fillTable($("#audio-classes"), ["Class", "Before", "After"],
    names.map((name) => [name, before.classes[name] || 0, after.classes[name] || 0]));
  for (const group of ["originals", "cleaned", "removed"]) {
    $(`#clips-${group}`).replaceChildren(...cooked[group].map((clip) => {
      const figure = document.createElement("figure");
      figure.title = clip.name;
      figure.append(waveform(clip.peaks));
      if (clip.src) {
        const player = document.createElement("audio");
        player.controls = true;
        player.preload = "none";
        player.src = clip.src;
        figure.append(player);
      }
      figure.append(element("figcaption", `${clip.name}${clip.seconds ? ` · ${clip.seconds} s` : ""}${clip.caption ? ` · ${clip.caption}` : ""}`, "muted small"));
      return figure;
    }));
  }
  $("#audio-removed-box").hidden = !cooked.removed.length;
  $("#audio-removed-note").textContent = `${cooked.removed.length} of ${cooked.removed_count} shown; all are listed in removed.csv`;
  const contents = [
    `the clips by split and class, as ${cooked.format}`,
    "manifest.csv and removed.csv",
    cooked.arrays.length === 1 && `${cooked.arrays[0]} (arrays ready to train on)`,
    cooked.arrays.length > 1 && `the arrays in ${cooked.arrays.length} parts`,
  ].filter(Boolean);
  $("#audio-note").textContent = `The zip holds ${contents.join(", ")}.`
    + (cooked.arrays.length ? "" : " Add Mel spectrograms, MFCCs or Waveform arrays to also get array files.");
  reportLines(cooked.report);
}

function showTextResult() {
  const { data, cooked } = state;
  const { before, after } = cooked;
  $("#served-summary").textContent = data.keeps_raw
    ? `${data.name}: the original beside the cleaned version.`
    : `${data.name}: only the cleaned version will be saved. The original shown here is a temporary preview.`;
  const splits = Object.entries(cooked.splits);
  if (splits.length) $("#served-summary").textContent += ` Split: ${splits.map(([name, count]) => `${count} ${name}`).join(", ")}.`;
  $("#download").textContent = "Download";
  statCards([["Documents", before.documents, after.documents], ["Words", before.words, after.words],
    ["Different words", before.vocabulary, after.vocabulary], ["Removed", 0, cooked.removed_count]]);
  for (const [kind, total] of [["raw", before.documents], ["cleaned", after.documents]]) {
    fillTable($(`#${kind}-table`), cooked[kind].columns, cooked[kind].rows);
    $(`#${kind}-table`).parentElement.scrollTo(0, 0);
    $(`#${kind}-note`).textContent = `${cooked[kind].rows.length} of ${total} documents`;
  }
  const names = [...new Set([...Object.keys(before.classes), ...Object.keys(after.classes)])];
  $("#text-classes-box").hidden = !classCount(before) && !classCount(after);
  fillTable($("#text-classes"), ["Class", "Before", "After"],
    names.map((name) => [name, before.classes[name] || 0, after.classes[name] || 0]));
  $("#text-removed-box").hidden = !cooked.removed_count;
  $("#text-removed-note").textContent = `${cooked.removed.rows.length} of ${cooked.removed_count} shown`;
  fillTable($("#text-removed"), cooked.removed.columns, cooked.removed.rows);
  reportLines(cooked.report);
}

function showResult() {
  const { data, cooked } = state;
  const media = isMedia();
  $("#images-view").hidden = !isImages();
  $("#audio-view").hidden = !isAudio();
  $("#mongo-images").hidden = !media;
  $("#text-view").hidden = !isText();
  $("#tables-view").hidden = media;
  $("#tables-view").classList.toggle("texts", isText());
  $("#profile-box").hidden = media || isText();
  $("#format-field").hidden = media;
  $("#by-split-field").hidden = media || !(isText() ? Object.keys(cooked.splits).length : cooked.tables.some((t) => Object.keys(t.splits).length));
  if (media || isText()) {
    $("#picker").hidden = true;
    return isImages() ? showImages() : isAudio() ? showAudio() : showTextResult();
  }
  const table = cooked.tables[state.shown];
  const many = cooked.tables.length > 1;
  $("#served-summary").textContent = data.keeps_raw
    ? `${table.name}: the original beside the cleaned version.`
    : `${table.name}: only the cleaned version will be saved. The original shown here is a temporary preview.`;
  $("#download").textContent = many ? `Download all ${cooked.tables.length}` : "Download";

  $("#picker").hidden = !many;
  $("#picker").replaceChildren(...cooked.tables.map((item, index) => {
    const chip = element("button", item.name, "chip");
    chip.type = "button";
    chip.setAttribute("aria-pressed", index === state.shown);
    chip.addEventListener("click", () => { state.shown = index; showResult(); });
    return chip;
  }));

  const labels = { rows: "Rows", columns: "Columns", missing: "Missing values", duplicates: "Duplicate rows" };
  statCards(Object.entries(labels).map(([key, label]) => [label, table.before[key], table.after[key]]));

  for (const [kind, total] of [["raw", table.before.rows], ["cleaned", table.after.rows]]) {
    fillTable($(`#${kind}-table`), table[kind].columns, table[kind].rows);
    $(`#${kind}-table`).parentElement.scrollTo(0, 0);
    $(`#${kind}-note`).textContent = `${table[kind].rows.length} of ${total} rows`;
  }
  reportLines(table.report);
  const splits = Object.entries(table.splits);
  if (splits.length) $("#served-summary").textContent += ` Split: ${splits.map(([name, count]) => `${count} ${name}`).join(", ")}.`;
  fillTable($("#profile"), ["Column", "Looks like", "Missing", "Unique", "Example"],
    table.profile.map((c) => [c.name, c.type, c.missing, c.unique, c.example]));
}

const mongoFields = () => ({ local_uri: $("#local-uri")?.value ?? "", cloud_uri: $("#cloud-uri").value });
$("#sign-out")?.addEventListener("click", async () => {
  await send("/api/auth/logout", {}).catch(() => {});
  location.href = "/login";
});

function describeTargets(results, success) {
  const message = results.map((r) => `${r.target}: ${r.ok ? success(r) : r.error}`).join(" | ");
  if (results.some((r) => !r.ok)) throw new Error(message);
  return message;
}

$("#test-mongo").addEventListener("click", () => run("Connecting…", async () => {
  const body = await (await send("/api/mongo/test", mongoFields())).json();
  return describeTargets(body.results, () => "connected");
}));

$("#save").addEventListener("click", () => run("Saving…", async () => {
  const body = await (await send("/api/save", { id: state.data.id, collection: $("#collection").value, ...mongoFields() })).json();
  return describeTargets(body.results, (r) => `saved ${r.cleaned} cleaned and ${r.raw} raw documents${r.collections > 1 ? ` in ${r.collections} collections` : ""}`);
}));

$("#download").addEventListener("click", () => run("Preparing your download…", async () => {
  await saveFile("/api/download", {
    id: state.data.id, format: $("#format").value, by_split: !$("#by-split-field").hidden && $("#by-split").checked ? "yes" : "no",
  }, "cleaned.csv");
}));

$("#download-removed").addEventListener("click", () => run("Preparing your download…", async () => {
  await saveFile("/api/download", { id: state.data.id, format: $("#format").value, what: "removed" }, "removed.csv");
}));

$("#save-recipe").addEventListener("click", () => run("Preparing the recipe…", async () => {
  await saveFile("/api/recipe", { id: state.data.id }, "recipe.json");
}));

async function saveFile(url, fields, fallback) {
  const response = await send(url, fields);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(await response.blob());
  const named = response.headers.get("Content-Disposition")?.match(/filename="?([^";]+)/);
  link.download = named ? named[1] : fallback;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

/* ---------- start ---------- */

$("#theme-toggle").addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("theme", theme); } catch (e) {}
});

showFamily();
renderRecipe();
refresh();
layout();
