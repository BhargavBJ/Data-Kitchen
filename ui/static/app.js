const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const zones = $$(".zone");

// Every step, in the order the app runs them.
const STEPS = JSON.parse($("#recipes").textContent).flatMap((groups) => Object.values(groups).flat());
const ORDER = Object.fromEntries($$(".chip").map((chip, i) => [chip.dataset.name, i]));
STEPS.sort((a, b) => ORDER[a.name] - ORDER[b.name]);

const state = {
  focus: null,     // open section (1, 2, 3) or null for the kitchen
  kind: null,      // tables, images, text, audio or video
  data: null,      // the loaded dataset
  cooked: null,    // the cleaned result; cleared when the data or recipe changes
  chosen: new Map(), // step key -> its settings
  order: [],         // the same keys, in the order they will run
  mode: "separate",  // how several files are handled: separate, stack or join
  joinFiles: new Set(), // which of them a join uses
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
const describeData = (data) => data.kind === "images" ? `${data.summary.images} images`
  : `${data.tables.length > 1 ? `${data.tables.length} files, ` : ""}${totalRows(data.tables)} rows`;
const describeResult = (cooked) => cooked.tables ? `${totalRows(cooked.tables, "after")} clean rows` : `${cooked.after.images} clean images`;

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

async function send(url, fields) {
  const form = new FormData();
  Object.entries(fields).forEach(([name, value]) => {
    if (value === undefined) return;
    if (Array.isArray(value)) value.forEach((item) => item instanceof File ? form.append(name, item, item.webkitRelativePath || item.name) : form.append(name, item));
    else form.set(name, value);
  });
  const response = await fetch(url, { method: "POST", body: form, headers: { "X-Data-Kitchen": "1" } });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(body.error || `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return response;
}

const TASK_BUTTONS = ".kind, #pick-folder, #list-files, #load-kaggle, #verify-key, #download, #test-mongo, #save";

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
  state.data = state.cooked = null;
  $("#zone").classList.remove("has");
  $("#file-name").textContent = EMPTY_DROP;
  $("#suggest").hidden = true;
  $("#combine").hidden = true;
  $("#found").hidden = true;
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
  images: "A zip with one folder per class, or loose images.",
  text: "One or many text files, or a zip.",
  audio: "Audio files or a zip. You get a table of their details.",
  video: "Video files or a zip. You get a table of their details.",
};
const ACCEPT = JSON.parse($("#accept").textContent);

function setKind(kind) {
  if (state.busy || kind === state.kind) return;
  const familyChanged = state.kind !== null && isImages() !== (kind === "images");
  state.kind = kind;
  if (familyChanged) { state.chosen.clear(); state.order = []; }
  $$(".kind").forEach((button) => button.setAttribute("aria-pressed", button.dataset.kind === kind));
  $("#kinds").classList.add("compact");
  $("#kind-question").textContent = "A file from your computer, or straight from Kaggle.";
  $("#sources").hidden = false;
  $("#file").accept = ACCEPT[kind];
  $("#drop-hint").textContent = KINDS[kind];
  $("#folder-row").hidden = !isImages();
  $("#list-files").hidden = isImages();
  $("#kaggle").value = "";
  clearKaggleFiles();
  forget();
  showFamily();
  renderRecipe();
  reveal([...$("#sources").children], 70);
}
$$(".kind").forEach((button) => button.addEventListener("click", () => setKind(button.dataset.kind)));

// The recipe offers image steps for images and table steps for everything else.
function showFamily() {
  const family = isImages() ? "images" : "tables";
  $("#search").value = "";
  $$(".group[data-family]").forEach((group) => {
    group.hidden = group.dataset.family !== family;
    group.open = false;
    group.querySelectorAll(".chip[data-name]").forEach((chip) => { chip.hidden = false; });
  });
  $("#step-count").textContent = $("#step-count").dataset[family];
}

// `source` is either a list of files or the Kaggle fields.
function loadDataset(source) {
  if (state.busy) return;
  forget();
  run(isImages() ? "Loading and examining your images…" : "Loading your dataset…", async () => {
    state.data = await (await send("/api/inspect", { kind: state.kind, ...source })).json();
    const { name, tables, summary: found, suggested, problems, keeps_raw: keepsRaw } = state.data;
    $("#file-name").textContent = `✓ ${name}`;
    $("#zone").classList.add("has");
    const names = suggested.map(([step, params]) => {
      const label = STEPS.find((item) => item.name === step).label;
      return params.columns ? `${label} (${params.columns})` : label;
    });
    $("#suggested").textContent = `Recommended for ${name}: ${names.join(", ")}`;
    $("#suggest").hidden = !names.length;
    let summary;
    if (tables) {
      showCombine();
      summary = `${totalRows(tables)} rows in ${tables.length} table${tables.length > 1 ? "s" : ""}.`;
    } else {
      const classes = Object.entries(found.classes);
      $("#found").hidden = false;
      $("#found-title").textContent = `${found.images} images, ${classes.length} class${classes.length > 1 ? "es" : ""}, ${found.sizes} different size${found.sizes > 1 ? "s" : ""}`;
      fillTable($("#classes"), ["Class", "Images"], classes);
      summary = `${found.images} images loaded.`;
    }
    if (!keepsRaw) summary += tables ? " The downloaded Kaggle files have already been deleted." : " Kaggle originals are deleted after cooking.";
    if (problems.length) summary += ` Note: ${problems.join("; ")}`;
    return summary;
  });
}

function showCombine() {
  const { tables, shared_columns: shared, same_columns: same } = state.data;
  $("#combine").hidden = tables.length < 2;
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
  $('#modes [data-mode="join"]').hidden = !pair;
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
  // Tables are picked to begin with; if there are none, everything is.
  const tables = body.files.filter((file) => /\.(csv|tsv|xlsx|xlsm|xls)$/i.test(file.name));
  $("#kaggle-files").replaceChildren(...body.files.map((file) => {
    const chip = element("button", `${file.name} (${Math.ceil(file.size / 1024)} KB)`, "chip");
    chip.type = "button";
    chip.dataset.file = file.name;
    chip.setAttribute("aria-pressed", !tables.length || tables.includes(file));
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

function settingControl(step, param, values) {
  const label = element("label", param.label, "field");
  const input = document.createElement(param.type === "choice" ? "select" : "input");
  if (param.type === "choice") input.append(...param.choices.map((choice) => element("option", choice)));
  else {
    input.type = param.type;
    input.step = "any";
    input.placeholder = param.placeholder || "";
  }
  input.value = values[param.name];
  input.addEventListener("input", () => {
    values[param.name] = param.type === "number" ? Number(input.value) : input.value;
    state.cooked = null;
    refresh();
  });
  label.append(input);
  return label;
}

const isCustom = (key) => key.startsWith("custom:");
const definition = (name) => STEPS.find((step) => step.name === name);
let customCount = 0;

// A new built-in step goes before the first built-in that normally comes after it.
function addStep(key, settings) {
  state.chosen.set(key, settings);
  let at = state.order.length;
  if (!isCustom(key)) {
    const next = state.order.findIndex((other) => !isCustom(other) && ORDER[other] > ORDER[key]);
    if (next >= 0) at = next;
  }
  state.order.splice(at, 0, key);
}

function removeStep(key) {
  state.chosen.delete(key);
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
  $$(".chip[data-name]").forEach((chip) => chip.setAttribute("aria-pressed", state.chosen.has(chip.dataset.name)));
  $$(".group").forEach((group) => {
    const badge = group.querySelector(".badge");
    if (!badge) return;
    const count = group.querySelectorAll('.chip[aria-pressed="true"]').length;
    badge.textContent = `${count} selected`;
    badge.hidden = !count;
  });

  const items = state.order.map((key, index) => {
    const settings = state.chosen.get(key);
    const step = isCustom(key) ? null : definition(key);
    const title = step ? step.label : settings.title;
    const item = document.createElement("li");
    const line = element("div", "", "line");
    line.append(element("b", index + 1), element("span", title),
      iconButton("↑", `Move ${title} earlier`, () => moveStep(index, -1), index === 0),
      iconButton("↓", `Move ${title} later`, () => moveStep(index, 1), index === state.order.length - 1),
      iconButton("×", `Remove ${title}`, () => { removeStep(key); recipeChanged(); }));
    item.append(line);
    const controls = step ? step.params.map((param) => settingControl(step, param, settings)) : [codeControl(settings)];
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

const defaults = (name) => Object.fromEntries(definition(name).params.map((p) => [p.name, p.default]));

$$(".chip[data-name]").forEach((chip) => chip.addEventListener("click", () => {
  const { name } = chip.dataset;
  if (state.chosen.has(name)) removeStep(name);
  else addStep(name, defaults(name));
  animate(chip, { scale: [.92, 1], duration: 400, ease: "outBack" });
  recipeChanged();
}));

$("#add-custom").addEventListener("click", () => {
  const code = $("#custom-code").value;
  if (!/def\s+clean\s*\(/.test(code)) return setStatus("Your code needs a function called clean(df).", true);
  customCount += 1;
  addStep(`custom:${customCount}`, { title: $("#custom-title").value.trim() || `My step ${customCount}`, code });
  recipeChanged();
});

$("#clear").addEventListener("click", () => { state.chosen.clear(); state.order = []; recipeChanged(); });
$("#done").addEventListener("click", () => go(null));

$("#apply-suggested").addEventListener("click", () => {
  // Replaces the built-in steps and keeps your own.
  state.order.filter((key) => !isCustom(key)).forEach(removeStep);
  state.data.suggested.forEach(([name, params]) => addStep(name, { ...defaults(name), ...params }));
  recipeChanged();
  reveal($$("#order > li"));
});

$$("details.group").forEach((group) => group.addEventListener("toggle", () => {
  if (group.open) reveal([...group.querySelectorAll(".chip")], 25, 6);
}));

$("#search").addEventListener("input", () => {
  const wanted = $("#search").value.trim().toLowerCase();
  $$(`.group[data-family="${isImages() ? "images" : "tables"}"]`).forEach((group) => {
    const chips = [...group.querySelectorAll(".chip[data-name]")];
    if (!chips.length) return;
    chips.forEach((chip) => { chip.hidden = !`${chip.textContent} ${chip.title}`.toLowerCase().includes(wanted); });
    group.hidden = chips.every((chip) => chip.hidden);
    group.open = Boolean(wanted); // collapsed again once the search is cleared
  });
});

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
    if (key === "drop_threshold") params.threshold /= 100; // shown as a percentage
    return [isCustom(key) ? "custom" : key, params];
  });
  let result;
  try {
    result = await (await send(isImages() ? "/api/images/process" : "/api/process", {
      id: data.id, steps: JSON.stringify(steps), mode: state.mode, key: $("#join-key").value, how: $("#join-how").value,
      join_files: JSON.stringify([...state.joinFiles]),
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
    total.added += step.added || 0;
    total.rows += step.rows_removed;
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
      step.rows && `${step.rows} ${result.tables ? "rows" : "images"} removed`,
      step.added && `${step.added} images added`,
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
    card.append(element("span", label, "muted small"), value, element("span", label === "Removed" ? "images" : `was ${before}`, "muted small"));
    countTo(value, before, after);
    return card;
  }));
}

const reportLines = (report) => $("#report").replaceChildren(...report.map((step) => element("li",
  step.added !== undefined
    ? `${step.label}: removed ${step.rows_removed} images${step.added ? `, added ${step.added}` : ""}`
    : `${step.label}: removed ${step.rows_removed} rows, ${step.columns_removed} columns, changed ${step.cells_changed} cells`)));

function showImages() {
  const { data, cooked } = state;
  const { before, after } = cooked;
  $("#served-summary").textContent = data.keeps_raw
    ? `${data.name}: your originals are untouched; the cleaned copy is in the zip.`
    : `${data.name}: the Kaggle originals have been deleted. To change the recipe, load the dataset again.`;
  $("#download").textContent = "Download dataset ZIP";
  statCards([
    ["Images", before.images, after.images],
    ["Classes", Object.keys(before.classes).length, Object.keys(after.classes).length],
    ["Sizes", before.sizes, after.sizes],
    ["Removed", 0, cooked.removed_count],
  ]);
  fillTable($("#class-counts"), ["Class", "Before", "After"],
    Object.entries(before.classes).map(([name, count]) => [name, count, after.classes[name] || 0]));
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
  $("#arrays-note").textContent = cooked.arrays
    ? "The zip holds the images by split and class, manifest.csv, and dataset.npz (arrays ready to train on)."
    : "The zip holds the images by split and class, and manifest.csv. Add the Resize step to also get a NumPy array file.";
  reportLines(cooked.report);
}

function showResult() {
  const { data, cooked } = state;
  const images = !cooked.tables;
  $("#images-view").hidden = !images;
  $("#mongo-images").hidden = !images;
  $("#tables-view").hidden = $("#profile-box").hidden = images;
  if (images) {
    $("#picker").hidden = true;
    return showImages();
  }
  const table = cooked.tables[state.shown];
  const many = cooked.tables.length > 1;
  $("#served-summary").textContent = data.keeps_raw
    ? `${table.name}: the original beside the cleaned version.`
    : `${table.name}: only the cleaned version will be saved. The original shown here is a temporary preview.`;
  $("#download").textContent = many ? `Download all ${cooked.tables.length} as ZIP` : "Download CSV";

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
  fillTable($("#profile"), ["Column", "Looks like", "Missing", "Unique", "Example"],
    table.profile.map((c) => [c.name, c.type, c.missing, c.unique, c.example]));
}

const mongoFields = () => ({ local_uri: $("#local-uri").value, cloud_uri: $("#cloud-uri").value });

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
  const response = await send("/api/download", { id: state.data.id });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(await response.blob());
  const named = response.headers.get("Content-Disposition")?.match(/filename="?([^";]+)/);
  link.download = named ? named[1] : "cleaned.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}));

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
