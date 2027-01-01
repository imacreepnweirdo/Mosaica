"use strict";
const $ = id => document.getElementById(id);
const maxPhotos = Number(document.body.dataset.maxPhotos);
const maxFileMb = Number(document.body.dataset.maxFileMb);
const atOnce = 2;  // uploads at the same time

let job = null;        // what the server said about the job
let uploading = false;
let tooLarge = [];     // files that were not even sent

// ---- Talking to the server ----

function showError(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
}

async function ask(path, method = "GET", data) {
  const options = { method };
  if (data !== undefined) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(data);
  }
  let response;
  try {
    response = await fetch("/jobs" + path, options);
  } catch {
    throw new Error("Could not reach the server. Is it still running?");
  }
  const answer = await response.json();
  if (!response.ok) {
    if (response.status === 404 && job && path === "/" + job.id) forgetJob();
    throw new Error(answer.error);
  }
  return answer;
}

// Runs an action of the user, and shows what went wrong, if anything did.
async function attempt(action) {
  showError("");
  try {
    await action();
  } catch (error) {
    showError(error.message);
    if (job) refresh().catch(() => {});
  }
}

async function refresh() {
  show(await ask("/" + job.id));
}

async function needJob() {
  if (!job) show(await ask("", "POST"));
  localStorage.setItem("job", job.id);  // to find it again when the page is loaded again
}

function forgetJob() {
  job = null;
  tooLarge = [];
  localStorage.removeItem("job");
  for (const image of document.querySelectorAll("img")) image.removeAttribute("src");
  show(null);
}

// ---- Uploads. Each photo is sent on its own, so one bad photo does not stop the others. ----

async function sendFile(kind, file) {
  let response;
  try {
    response = await fetch(`/jobs/${job.id}/${kind}`, {
      method: "POST", body: file,
      headers: { "X-File-Name": encodeURIComponent(file.name), "Content-Type": "application/octet-stream" },
    });
  } catch {
    throw new Error("The upload stopped. Is the server still running?");
  }
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer.skipped;
}

const tooBig = file => file.size > maxFileMb * 1024 * 1024;

async function uploadMain(file) {
  if (!file) return;
  if (tooBig(file)) throw new Error(`${file.name} is over ${maxFileMb} MB.`);
  await needJob();
  uploading = true;
  $("main-text").textContent = "Uploading…";
  show(job);
  try {
    const skipped = await sendFile("main", file);
    if (skipped) throw new Error(`${skipped.name} cannot be the main photo: ${skipped.reason}.`);
  } finally {
    uploading = false;
    await refresh();
  }
}

async function uploadPhotos(files) {
  if (!files.length) return;
  await needJob();
  const waiting = files.filter(file => !tooBig(file));
  tooLarge.push(...files.filter(tooBig).map(file => ({ name: file.name, reason: `the file is over ${maxFileMb} MB` })));
  const total = waiting.length, allBytes = waiting.reduce((sum, file) => sum + file.size, 0) || 1;
  let done = 0, bytes = 0, failure = null;

  function showProgress() {
    $("upload-progress").value = bytes / allBytes;
    $("upload-text").textContent = `Uploading and checking: ${done} of ${total} photos`;
  }
  async function worker() {
    while (waiting.length && !failure) {
      const file = waiting.shift();
      try {
        await sendFile("photos", file);
      } catch (error) {
        failure = error;
      }
      done += 1;
      bytes += file.size;
      showProgress();
      if (done % 5 === 0 && !failure) await refresh().catch(() => {});
    }
  }
  uploading = true;
  showProgress();
  show(job);
  await Promise.all(Array.from({ length: atOnce }, worker));
  uploading = false;
  if (job) await refresh();
  if (failure) throw failure;
}

function dropZone(zone, input, use) {
  input.addEventListener("change", () => {
    const files = [...input.files];
    input.value = "";  // so that the same file can be chosen again
    attempt(() => use(files));
  });
  for (const type of ["dragenter", "dragover"]) {
    zone.addEventListener(type, event => { event.preventDefault(); zone.classList.add("over"); });
  }
  for (const type of ["dragleave", "drop"]) zone.addEventListener(type, () => zone.classList.remove("over"));
  zone.addEventListener("drop", event => {
    event.preventDefault();
    if (!busy()) attempt(() => use([...event.dataTransfer.files]));
  });
}
// A photo dropped next to the box must not replace the page.
for (const type of ["dragover", "drop"]) window.addEventListener(type, event => event.preventDefault());

dropZone($("main-drop"), $("main-file"), files => uploadMain(files[0]));
dropZone($("photos-drop"), $("photo-files"), uploadPhotos);

// ---- Showing everything ----

const making = () => Boolean(job && job.making && ["waiting", "running"].includes(job.making.state));
const busy = () => uploading || making();

function listItems(list, texts) {
  list.replaceChildren(...texts.map(text => {
    const line = document.createElement("li");
    line.textContent = text;
    return line;
  }));
  list.hidden = !texts.length;
}

function setPicture(image, address) {
  if (image.getAttribute("src") !== address) image.src = address;
}

function show(news) {
  job = news;
  const photos = job ? job.photos : [], main = job && job.main;
  document.querySelectorAll("#settings input, #settings select, .drop input").forEach(input => input.disabled = busy());
  $("delete").hidden = !job;

  $("main-picture").hidden = !main;
  if (main) setPicture($("main-picture"), `/jobs/${job.id}/thumbnails/0?v=${main.version}`);
  if (!uploading) $("main-text").textContent = main ? `${main.name} (${main.width} × ${main.height}). Choose another one`
    : "Choose the photo the mosaic will show";

  const stars = photos.filter(photo => photo.starred).length;
  $("count").textContent = photos.length ? `${photos.length} of at most ${maxPhotos}, ${stars} starred` : "";
  $("how").hidden = !photos.length;
  $("sort").hidden = !(job && job.sorted_by_hand);
  $("sort").disabled = busy();
  $("uploading").hidden = !uploading || !$("upload-text").textContent;
  if (!uploading) $("upload-text").textContent = "";

  const skipped = [...(job ? job.skipped : []), ...tooLarge];
  $("skipped").hidden = !skipped.length;
  $("skipped").querySelector("summary").textContent =
    skipped.length === 1 ? "1 file was not added" : `${skipped.length} files were not added`;
  listItems($("skipped").querySelector("ul"), skipped.map(file => `${file.name}: ${file.reason}`));

  if (!dragged) showPhotos(photos);
  showMaking();
  showResult();
}

const cards = new Map();  // photo number -> its card, so that thumbnails are loaded only once

function showPhotos(photos) {
  const list = $("photos");
  if (!photos.length) cards.clear();
  const wanted = photos.map((photo, index) => {
    if (!cards.has(photo.number)) cards.set(photo.number, makeCard(photo));
    const card = cards.get(photo.number);
    card.classList.toggle("starred", photo.starred);
    card.querySelector(".place").textContent = index + 1;
    const star = card.querySelector(".star");
    star.textContent = photo.starred ? "★" : "☆";
    star.setAttribute("aria-pressed", photo.starred);
    card.querySelectorAll("button").forEach(button => button.disabled = busy());
    if (index === 0) card.querySelector(".up").disabled = true;
    if (index === photos.length - 1) card.querySelector(".down").disabled = true;
    return card;
  });
  // Only touch the list if it is different, so that the focus stays where it is.
  if (wanted.length !== list.children.length || wanted.some((card, i) => card !== list.children[i])) {
    list.replaceChildren(...wanted);
  }
}

function makeCard(photo) {
  const card = document.createElement("li");
  card.dataset.number = photo.number;
  const image = document.createElement("img");
  image.src = `/jobs/${job.id}/thumbnails/${photo.number}`;
  image.alt = "";
  image.loading = "lazy";
  const place = document.createElement("span"), name = document.createElement("span"), buttons = document.createElement("div");
  place.className = "place";
  name.className = "name";
  name.textContent = name.title = photo.name;
  buttons.className = "buttons";
  for (const [kind, text, label, action] of [
    ["star", "☆", `Star ${photo.name}`, () => star(photo.number)],
    ["up", "↑", `Move ${photo.name} up`, () => move(photo.number, -1)],
    ["down", "↓", `Move ${photo.name} down`, () => move(photo.number, 1)],
    ["remove", "✕", `Remove ${photo.name}`, () => attempt(async () => {
      show(await ask(`/${job.id}/photos/${photo.number}`, "DELETE"));
    })]]) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = kind;
    button.textContent = text;
    button.title = label;
    button.setAttribute("aria-label", label);
    button.addEventListener("click", action);
    buttons.append(button);
  }
  card.append(image, place, name, buttons);
  image.addEventListener("pointerdown", event => startDrag(event, card));
  return card;
}

// ---- Order and stars ----

// Shows the new order at once. Saving waits for the one before, so that quick clicks arrive in order.
let saving = Promise.resolve(), saves = 0;

function saveOrder(photos) {
  show({ ...job, photos });
  const id = job.id;
  const order = photos.map(({ number, starred }) => ({ number, starred }));
  saves += 1;
  saving = saving.then(() => attempt(async () => {
    const answer = await ask(`/${id}/photos`, "PUT", { photos: order });
    if (saves === 1 && job && !dragged) show(answer);  // not if there is a newer order
  })).finally(() => saves -= 1);
}

function star(number) {
  saveOrder(job.photos.map(photo => photo.number === number ? { ...photo, starred: !photo.starred } : photo));
}

function move(number, step) {
  const photos = [...job.photos], from = photos.findIndex(photo => photo.number === number), to = from + step;
  if (to < 0 || to >= photos.length) return;
  [photos[from], photos[to]] = [photos[to], photos[from]];
  const focused = document.activeElement;
  saveOrder(photos);
  cards.get(number).scrollIntoView({ block: "nearest" });
  if (focused && !focused.disabled) focused.focus();
}

// Dragging with a mouse or pen. On a touch screen a drag scrolls, and the buttons change the order.
let dragged = null;

function startDrag(event, card) {
  if (event.button !== 0 || event.pointerType === "touch" || busy()) return;
  event.preventDefault();
  const list = $("photos"), startX = event.clientX, startY = event.clientY;
  let pointerY = startY, scrolling = null;

  function onMove(event) {
    pointerY = event.clientY;
    if (!dragged) {
      if (Math.hypot(event.clientX - startX, event.clientY - startY) < 6) return;
      dragged = card;
      card.classList.add("dragged");
      document.body.classList.add("dragging");
      scrolling = setInterval(scrollAtEdge, 30);
    }
    const under = document.elementFromPoint(event.clientX, event.clientY)?.closest("#photos li");
    if (!under || under === card) return;
    const box = under.getBoundingClientRect();
    if (event.clientX < box.left + box.width / 2) under.before(card);
    else under.after(card);
  }
  function scrollAtEdge() {
    const box = list.getBoundingClientRect();
    if (pointerY < box.top + 40) list.scrollTop -= 12;
    if (pointerY > box.bottom - 40) list.scrollTop += 12;
  }
  function end(event) {
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", end);
    window.removeEventListener("pointercancel", end);
    clearInterval(scrolling);
    if (!dragged) return;
    dragged = null;
    card.classList.remove("dragged");
    document.body.classList.remove("dragging");
    const order = [...list.children].map(item => Number(item.dataset.number));
    const byNumber = new Map(job.photos.map(photo => [photo.number, photo]));
    const same = order.length === job.photos.length && order.every((number, i) => number === job.photos[i].number);
    if (event.type === "pointerup" && !same && order.length === job.photos.length) saveOrder(order.map(n => byNumber.get(n)));
    else show(job);
  }
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", end);
  window.addEventListener("pointercancel", end);
}

$("sort").addEventListener("click", () => attempt(async () => show(await ask(`/${job.id}/sort`, "POST"))));
$("clear-skipped").addEventListener("click", () => attempt(async () => {
  tooLarge = [];
  show(await ask(`/${job.id}/skipped`, "DELETE"));
}));

// ---- Settings ----

const form = $("settings");

function readSettings() {
  const settings = {};
  for (const input of form.querySelectorAll("[name]")) {
    settings[input.name] = input.type === "range" ? Number(input.value) : input.value;
  }
  if (settings.paper === "custom") {
    settings.paper = `${$("custom-width").value}x${$("custom-height").value}${$("custom-unit").value}`;
  }
  return settings;
}

function fillSettings(settings) {
  for (const [name, value] of Object.entries(settings)) {
    const input = form.querySelector(`[name="${name}"]`);
    const custom = name === "paper" && ![...input.options].some(option => option.value === value);
    if (custom) {
      const parts = value.match(/^([\d.]+)x([\d.]+)(\w+)$/);
      [$("custom-width").value, $("custom-height").value, $("custom-unit").value] = parts.slice(1);
    }
    input.value = custom ? "custom" : value;
  }
  showSettings();
}

function showSettings() {
  for (const slider of form.querySelectorAll("input[type=range]")) {
    slider.closest(".field").querySelector("output").textContent = slider.value + slider.dataset.unit;
  }
  $("custom").hidden = $("paper").value !== "custom";
  $("across").hidden = $("tiles").value !== "number";
  showResult();
}
form.addEventListener("input", showSettings);
form.addEventListener("submit", event => event.preventDefault());
$("tiles").addEventListener("change", () => {
  if ($("tiles").value === "number") form.querySelector("details").open = true;
});

const settingsChanged = () => Object.entries(readSettings()).some(([name, value]) => job.settings[name] !== value);

// ---- Preview and print ----

function showMaking() {
  const now = job && job.making, active = making();
  const ready = Boolean(job && job.main && job.photos.length) && !busy();
  $("make-preview").disabled = !ready;
  $("stop").hidden = $("progress").hidden = !active;
  if (active) {
    $("progress").value = now.percent;
    $("status").textContent = now.state === "waiting" ? "Waiting for another mosaic to finish…"
      : `${now.kind === "preview" ? "Preview" : "Print file"}: ${now.stage || "Starting"}…`;
  } else {
    $("status").textContent = !job || !job.main ? "Choose a main photo first."
      : !job.photos.length ? "Add your photos first." : now && now.state === "stopped" ? "Stopped." : "";
  }
}

function showResult() {
  const preview = job && job.preview, print = job && job.print;
  const current = Boolean(preview && preview.version === job.version && !settingsChanged());
  $("make-print").disabled = !current || busy();
  $("make-print").title = current ? "" : "Make a preview first";
  $("result").hidden = !preview;
  $("stale").hidden = current;
  if (preview) {
    const made = `/jobs/${job.id}/made/`, when = "?v=" + preview.made_at;
    setPicture($("photo"), made + "photo.jpg" + when);
    setPicture($("mosaic"), made + "preview.jpg" + when);
    setPicture($("crop"), made + "preview_crop.jpg" + when);
    $("sizes").textContent = preview.sizes ? `In the print, ${preview.sizes[0].toLowerCase()}${preview.sizes.slice(1)}.` : "";
    listItems($("warnings"), preview.warnings);
    listItems($("notes"), preview.notes);
  }
  $("print-done").hidden = !(print && print.version === job.version && !settingsChanged());
  if (print) {
    $("print-size").textContent =
      `${print.paper_mm.map(Math.round).join(" × ")} mm, ${print.width} × ${print.height} pixels`;
    $("get-pdf").href = `/jobs/${job.id}/made/print.pdf?download`;
    $("get-png").href = `/jobs/${job.id}/made/print.png?download`;
  }
}

async function make(kind) {
  await saving;
  show(await ask(`/${job.id}/make/${kind}`, "POST", readSettings()));
  await watch();
}

async function watch() {
  while (making()) {
    await new Promise(resolve => setTimeout(resolve, 600));
    if (job) await refresh();
  }
  if (job && job.making && job.making.state === "failed") showError(job.making.error + ".");
  zoom = 1;
  draw();
}

$("make-preview").addEventListener("click", () => attempt(() => make("preview")));
$("make-print").addEventListener("click", () => attempt(() => make("print")));
$("stop").addEventListener("click", () => attempt(async () => show(await ask(`/${job.id}/stop`, "POST"))));

// ---- Deleting ----

$("delete").addEventListener("click", () => $("confirm").showModal());
$("confirm-cancel").addEventListener("click", () => $("confirm").close());
$("confirm-delete").addEventListener("click", () => attempt(async () => {
  $("confirm").close();
  const answer = await ask("/" + job.id, "DELETE");
  forgetJob();
  $("status").textContent = answer.gone ? "Everything is deleted."
    : "Deleted. A file was still in use; what is left disappears within two minutes.";
}));

// ---- Zoom. Both pictures share x, y and zoom, so they always line up. ----
// x and y are fractions of the picture's size, because the views may differ by a pixel.

let zoom = 1, x = 0, y = 0;
const views = [...document.querySelectorAll(".view")];

function draw() {
  x = Math.min(0, Math.max(1 - zoom, x));
  y = Math.min(0, Math.max(1 - zoom, y));
  for (const view of views) {
    view.firstElementChild.style.transform =
      `translate(${x * view.clientWidth}px, ${y * view.clientHeight}px) scale(${zoom})`;
  }
}
function zoomAt(factor, px, py) {   // px, py: the point (0 to 1) that should stay still
  const next = Math.min(20, Math.max(1, zoom * factor));
  x = px - (px - x) * next / zoom;
  y = py - (py - y) * next / zoom;
  zoom = next;
  draw();
}
$("zoom-in").onclick = () => zoomAt(1.5, .5, .5);
$("zoom-out").onclick = () => zoomAt(1 / 1.5, .5, .5);
$("zoom-reset").onclick = () => { zoom = 1; draw(); };

for (const view of views) {
  view.addEventListener("wheel", event => {
    event.preventDefault();
    const box = view.getBoundingClientRect();
    zoomAt(event.deltaY < 0 ? 1.2 : 1 / 1.2, (event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
  }, { passive: false });
  view.addEventListener("pointerdown", event => view.setPointerCapture(event.pointerId));
  view.addEventListener("pointermove", event => {
    if (!view.hasPointerCapture(event.pointerId)) return;
    x += event.movementX / view.clientWidth;
    y += event.movementY / view.clientHeight;
    draw();
  });
}

// ---- Start: continue with the job from before, if it still exists ----

showSettings();
show(null);
if (localStorage.getItem("job")) {
  ask("/" + localStorage.getItem("job")).then(async answer => {
    show(answer);
    if (Object.keys(answer.settings).length) fillSettings(answer.settings);
    await watch();
  }).catch(error => {
    localStorage.removeItem("job");
    showError(error.message);
  });
}
