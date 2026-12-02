"use strict";
const $ = (id) => document.getElementById(id);
const buttons = [...document.querySelectorAll("[data-action]")];
const token = document.querySelector('meta[name="setup-token"]').content;
let submitting = false;
async function refresh() {
  try {
    const response = await fetch("/api/setup", {cache: "no-store"});
    if (!response.ok) throw new Error("Nie można odczytać stanu konfiguracji.");
    const state = await response.json();
    $("bundled-model").textContent = state.model_version || "Brak modelu w models/";
    $("model-help-name").textContent = state.model_version || "brak";
    for (const device of ["cpu", "cuda"]) {
      $(`${device}-status`).textContent = state.environments[device] ? "Środowisko istnieje · możesz je uruchomić lub zaktualizować" : "Środowisko nie jest jeszcze zainstalowane";
    }
    $("tracker-status").textContent = state.trackers_ready ? "Pliki są dołączone · gotowe do sprawdzenia" : "Modele zostaną pobrane przy przygotowaniu CPU lub CUDA";
    $("setup-message").textContent = state.task.message;
    $("setup-spinner").hidden = !state.task.running;
    buttons.forEach((button) => { button.disabled = state.task.running || submitting; });
    const log = $("setup-log");
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 40;
    log.textContent = state.task.logs.join("\n") || "Tutaj pojawi się postęp pobierania i instalacji.";
    if (atBottom) log.scrollTop = log.scrollHeight;
    $("open-app").hidden = !state.task.url;
    if (state.task.url) $("open-app").href = state.task.url;
    $("setup-error").hidden = state.task.status !== "error";
    $("setup-error").textContent = state.task.status === "error" ? state.task.message : "";
  } catch (error) {
    $("setup-error").hidden = false;
    $("setup-error").textContent = "Nie można połączyć się z konfiguracją. Upewnij się, że okno terminala jest otwarte. " + error.message;
  }
}
buttons.forEach((button) => button.addEventListener("click", async () => {
  submitting = true;
  buttons.forEach((item) => { item.disabled = true; });
  $("setup-error").hidden = true;
  $("open-app").hidden = true;
  $("log-details").open = true;
  try {
    const response = await fetch(`/api/setup/${button.dataset.action}`, {method: "POST", headers: {"X-Setup-Token": token}});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
  } catch (error) {
    $("setup-error").hidden = false;
    $("setup-error").textContent = error.message;
  } finally {
    submitting = false;
    await refresh();
  }
}));
async function poll() { await refresh(); setTimeout(poll, 1200); }
poll();
