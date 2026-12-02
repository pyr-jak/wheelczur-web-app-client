"use strict";
const $ = (id) => document.getElementById(id);
let chosenFile = null;
let ready = false;
let busy = false;
let currentJob = null;
let pollTimer = null;
let statusFailures = 0;
let maxBytes = 500 * 1024 * 1024;
const labels = {front: "Przednia kończyna", hind: "Tylna kończyna"};

function showError(message) {
  $("upload-error").textContent = message;
  $("upload-error").hidden = false;
}
function updateButton() {
  $("submit-button").disabled = !chosenFile || !ready || busy;
  $("video-input").disabled = busy;
}
async function checkStatus() {
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    if (!response.ok) throw new Error("Nie można sprawdzić gotowości aplikacji.");
    const data = await response.json();
    ready = data.ready;
    maxBytes = data.max_upload_mb * 1024 * 1024;
    $("model-name").textContent = data.model_version || "Brak modelu";
    $("device-name").textContent = data.device.toUpperCase();
    $("upload-limit").textContent = `MP4 · do ${data.max_upload_mb} MB`;
    $("system-status").textContent = ready ? "Gotowy do analizy" : "Wymagana konfiguracja";
    $("status-dot").classList.toggle("ready", ready);
    $("setup-error").hidden = ready;
    $("setup-error").textContent = data.issues.join(" ");
  } catch (error) {
    ready = false;
    $("system-status").textContent = "Brak połączenia z serwerem";
    $("status-dot").classList.remove("ready");
    $("setup-error").hidden = false;
    $("setup-error").textContent = error.message + " Sprawdź, czy serwer działa.";
  }
  updateButton();
}
function selectFile(file) {
  if (busy) return;
  $("upload-error").hidden = true;
  chosenFile = null;
  $("file-title").textContent = "Przeciągnij film tutaj";
  $("file-detail").textContent = "lub kliknij, aby wybrać z dysku";
  if (file) {
    if (!file.name.toLowerCase().endsWith(".mp4")) showError("Wybierz nagranie w formacie MP4.");
    else if (!file.size) showError("Wybrany film jest pusty.");
    else if (file.size > maxBytes) showError(`Film jest za duży. Limit: ${maxBytes / 1024 / 1024} MB.`);
    else {
      chosenFile = file;
      $("file-title").textContent = file.name;
      $("file-detail").textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB · kliknij, aby zmienić`;
    }
  }
  updateButton();
}
function progress(percent, message) {
  $("progress-bar").value = percent;
  $("progress-number").textContent = `${Math.round(percent)}%`;
  $("progress-message").textContent = message;
}
function saveJob(identifier) {
  currentJob = identifier;
  // The URL restores an in-flight job or a completed result after a refresh.
  history.replaceState(null, "", identifier ? `#job=${identifier}` : location.pathname);
}
function uploadVideo(file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs");
    xhr.setRequestHeader("X-Wheelczur-Upload", "1");
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      const percent = event.lengthComputable ? Math.round(event.loaded / event.total * 100) : 0;
      progress(0, `Przesyłanie filmu: ${percent}%`);
    };
    xhr.onerror = () => reject(new Error("Przesyłanie nie powiodło się. Sprawdź połączenie z serwerem."));
    xhr.onload = () => {
      if (xhr.status === 202 && xhr.response?.id) resolve(xhr.response.id);
      else reject(new Error(xhr.response?.error || `Serwer zwrócił błąd (${xhr.status}). Spróbuj ponownie.`));
    };
    const body = new FormData();
    body.append("video", file);
    xhr.send(body);
  });
}
function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}
function predictionCard(which, model, frames) {
  const card = element("article", "panel prediction-card");
  const heading = element("div", "card-heading");
  heading.append(element("h3", "", labels[which]), element("span", "limb-label", which.toUpperCase()));
  card.append(heading);
  const predictionClass = ["zdrowy", "chory", "niejednoznaczny"].includes(model.prediction) ? model.prediction : "niejednoznaczny";
  card.append(element("p", `prediction ${predictionClass}`, `Wskazanie: ${model.prediction.toUpperCase()}`));
  for (const [label, title] of [["zdrowy", "Zdrowy"], ["chory", "Chory"]]) {
    const percent = Math.max(0, Math.min(100, model.scores[label] * 100));
    const row = element("div", "score-label");
    row.append(element("span", "", title), element("strong", "", `${percent.toFixed(1)}%`));
    const bar = element("div", `score-bar ${label}`);
    const fill = element("div");
    fill.style.width = `${percent}%`;
    bar.append(fill);
    card.append(row, bar);
  }
  let detail = `${model.windows} okien ruchu · ${model.valid_frames}/${frames} poprawnych klatek.`;
  if (model.validation?.status === "held_out_groups") {
    detail += ` Walidacja: ${(model.validation.balanced_accuracy * 100).toFixed(1)}% balanced accuracy na ${model.validation.videos} osobnych nagraniach.`;
  } else detail += " Brak walidacji na osobnych grupach dla tej wersji.";
  card.append(element("p", "muted", detail));
  return card;
}
function showResults(job) {
  const result = job.result;
  $("progress-panel").hidden = true;
  $("results").hidden = false;
  $("result-meta").textContent = `${job.filename} · ${job.model_version} · ${result.processing_seconds.toFixed(1)} s analizy`;
  $("agreement").textContent = result.agreement;
  $("score-note").textContent = result.score_note + " Etykiety treningowe dotyczą całego nagrania i nie określają, która kończyna jest chora.";
  $("prediction-cards").replaceChildren(...["front", "hind"].map((which) => predictionCard(which, result.models[which], result.tracking.frames)));
  $("video-fallback").hidden = true;
  $("tracking-video").src = job.files["tracking/tracking.mp4"];
  for (const [id, file] of Object.entries({"download-video": "tracking/tracking.mp4", "download-report": "raport.html", "download-csv": "wyniki.csv", "download-json": "wyniki.json", "download-windows": "wyniki_okien.csv"})) {
    $(id).href = job.files[file] + (id === "download-report" ? "" : "?download=1");
  }
  $("results").scrollIntoView({behavior: "smooth", block: "start"});
}
function fail(message) {
  busy = false;
  clearTimeout(pollTimer);
  $("progress-panel").hidden = true;
  saveJob(null);
  showError(message);
  updateButton();
}
async function pollJob() {
  const identifier = currentJob;
  if (!identifier) return;
  try {
    const response = await fetch(`/api/jobs/${identifier}`, {cache: "no-store"});
    const job = await response.json();
    if (response.status === 404) { fail(job.error); return; }
    if (!response.ok) throw new Error(job.error || "Nie można odczytać postępu.");
    if (identifier !== currentJob) return;
    statusFailures = 0;
    $("retry-status").hidden = true;
    $("progress-file").textContent = `${job.filename} · ${job.model_version}`;
    progress(job.progress, job.message);
    if (job.status === "complete") {
      busy = false;
      updateButton();
      showResults(job);
      return;
    }
    if (job.status === "error") { fail(job.message); return; }
    pollTimer = setTimeout(pollJob, 900);
  } catch (error) {
    statusFailures += 1;
    $("progress-message").textContent = "Połączenie z serwerem przerwane. Analiza może nadal trwać. " + error.message;
    $("retry-status").hidden = false;
    if (statusFailures < 10) pollTimer = setTimeout(pollJob, Math.min(5000, 1000 * statusFailures));
  }
}

$("video-input").addEventListener("change", (event) => selectFile(event.target.files[0]));
const dropZone = $("drop-zone");
for (const name of ["dragenter", "dragover"]) dropZone.addEventListener(name, (event) => { event.preventDefault(); if (!busy) dropZone.classList.add("dragging"); });
for (const name of ["dragleave", "drop"]) dropZone.addEventListener(name, (event) => { event.preventDefault(); dropZone.classList.remove("dragging"); });
dropZone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());
$("tracking-video").addEventListener("error", () => { $("video-fallback").hidden = false; });
$("retry-status").addEventListener("click", () => { clearTimeout(pollTimer); statusFailures = 0; pollJob(); });
$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!chosenFile || busy) return;
  busy = true;
  updateButton();
  clearTimeout(pollTimer);
  $("results").hidden = true;
  $("upload-error").hidden = true;
  $("progress-panel").hidden = false;
  $("retry-status").hidden = true;
  $("progress-file").textContent = chosenFile.name;
  progress(0, "Przesyłanie filmu…");
  try {
    saveJob(await uploadVideo(chosenFile));
    statusFailures = 0;
    await pollJob();
  } catch (error) { fail(error.message); }
});
$("new-analysis").addEventListener("click", () => {
  saveJob(null);
  $("results").hidden = true;
  $("tracking-video").pause();
  $("tracking-video").removeAttribute("src");
  $("tracking-video").load();
  $("video-input").value = "";
  selectFile(null);
  $("upload-title").scrollIntoView({behavior: "smooth"});
});
async function init() {
  await checkStatus();
  const match = /^#job=([a-f0-9]{32})$/.exec(location.hash);
  if (match) {
    currentJob = match[1];
    busy = true;
    $("progress-panel").hidden = false;
    updateButton();
    await pollJob();
  }
  setInterval(checkStatus, 15000);
}
init();
