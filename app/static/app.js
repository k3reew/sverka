"use strict";

const labels = {
  changed: "Изменился смысл", rephrased: "Переформулировано", moved: "Перенесено",
  left_only: "Только слева", right_only: "Только справа", uncertain: "Требует проверки",
  same: "Совпадает",
};
const topics = {
  deadline: "Сроки", amount: "Суммы и величины", owner: "Ответственные",
  obligation: "Обязанности и запреты", exception: "Условия и исключения", other: "Прочее",
};
const stages = {
  upload: "Загрузка файлов", extract_left: "Подготовка левого документа",
  extract_right: "Подготовка правого документа", match: "Поиск соответствий",
  analyze: "Смысловой анализ", report: "Формирование отчёта",
};
const $ = (id) => document.getElementById(id);
const sides = ["left", "right"];
const files = sides.map($);
const form = $("upload");
const dialog = $("preview");
let working = false;
let modelReady = false;
let report;
let endpoint;
let cancelling = false;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function paintFile(side) {
  const file = $(side).files[0];
  $(side + "-name").textContent = file ? file.name : "Выбрать файл";
  $(side + "-info").textContent = file ? Math.max(.01, file.size / 1048576).toLocaleString("ru", {
    maximumFractionDigits: 2,
  }) + " МБ" : "или перетащить сюда";
  $("swap").disabled = working || !files.some((input) => input.files.length);
}

function assign(input, file) {
  const data = new DataTransfer();
  if (file) data.items.add(file);
  input.files = data.files;
  paintFile(input.id);
}

for (const input of files) {
  const label = input.closest("label");
  input.addEventListener("change", () => paintFile(input.id));
  label.addEventListener("dragover", (event) => {
    event.preventDefault();
    if (!working) label.classList.add("drag");
  });
  label.addEventListener("dragleave", () => label.classList.remove("drag"));
  label.addEventListener("drop", (event) => {
    event.preventDefault();
    label.classList.remove("drag");
    if (!working && event.dataTransfer.files.length) assign(input, event.dataTransfer.files[0]);
  });
}
$("swap").addEventListener("click", () => {
  const [left, right] = files.map((input) => input.files[0]);
  assign(files[0], right);
  assign(files[1], left);
});

function setWorking(busy) {
  working = busy;
  $("submit").disabled = busy || !modelReady;
  $("progress").hidden = !busy;
  if (!busy) {
    $("cancel").hidden = true;
    cancelling = false;
  }
  for (const input of files) {
    input.disabled = busy;
    paintFile(input.id);
  }
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

class RequestError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new RequestError(typeof body.detail === "string" ? body.detail :
      response.status === 413 ? "Размер файлов превышает допустимый предел." : "Ошибка связи с сервером.",
      response.status);
  }
  return body;
}

function setStage(status) {
  $("stage").textContent = cancelling ? "Останавливаем обработку" : stages[status.stage] || "Выполняется сравнение";
  const count = status.candidates || 0;
  $("stage-count").textContent = count && status.stage === "analyze" ? status.checked + " из " + count : "";
  if (count && status.stage === "analyze") {
    $("meter").max = count;
    $("meter").value = status.checked;
  } else {
    $("meter").removeAttribute("value");
  }
}

async function watch(id, focus) {
  endpoint = "/api/comparisons/" + encodeURIComponent(id);
  $("cancel").hidden = false;
  $("cancel").disabled = false;
  let retries = 0;
  for (;;) {
    let status;
    try {
      status = await request(endpoint);
      retries = 0;
    } catch (error) {
      if (++retries < 4 && (!error.status || error.status >= 500)) {
        $("stage").textContent = "Восстанавливаем связь с сервером";
        await new Promise((resolve) => setTimeout(resolve, 1500));
        continue;
      }
      if (error.status === 404) sessionStorage.removeItem("comparison");
      throw error;
    }
    setStage(status);
    if (status.status === "cancelled") {
      sessionStorage.removeItem("comparison");
      showError("Сравнение отменено.");
      return;
    }
    if (status.status === "failed") {
      sessionStorage.removeItem("comparison");
      throw new Error(status.error);
    }
    if (status.status === "completed") {
      showReport(status.report, status.expires_at, focus);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 1100));
  }
}

$("cancel").addEventListener("click", async () => {
  $("cancel").disabled = true;
  try {
    await request(endpoint, {method: "DELETE"});
    cancelling = true;
    $("stage").textContent = "Останавливаем обработку";
  } catch (error) {
    if (working) {
      $("cancel").disabled = false;
      if (error.status !== 409) showError(error.message);
    }
  }
});

async function checkReadiness() {
  try {
    await request("/readyz", {signal: AbortSignal.timeout(8000)});
    setReadiness(true, "Модель готова");
  } catch (error) {
    setReadiness(false, error.status === 503 ? error.message : "Нет связи с сервером модели.");
  }
}

function setReadiness(ready, message) {
  modelReady = ready;
  $("readiness").textContent = message;
  $("readiness").dataset.ready = String(ready);
  $("submit").disabled = working || !ready;
}

checkReadiness();
setInterval(checkReadiness, 10000);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (working || !modelReady) return;
  showError("");
  if (files.some((input) => input.files[0].size > 100 * 1048576)) {
    showError("Размер файлов превышает 100 МБ на документ.");
    return;
  }
  const data = new FormData(form);
  setWorking(true);
  setStage({stage: "upload"});
  try {
    const {id} = await request("/api/comparisons", {method: "POST", body: data});
    sessionStorage.setItem("comparison", id);
    $("report").hidden = true;
    await watch(id, true);
  } catch (error) {
    if (error.status === 503) setReadiness(false, error.message);
    showError(error.message);
  } finally {
    setWorking(false);
  }
});

function showReport(result, expires, focus) {
  report = result;
  const time = expires ? new Date(expires).toLocaleTimeString("ru", {hour: "2-digit", minute: "2-digit"}) : "";
  $("report-meta").textContent = sides.map((side) =>
    report[side].name + " (" + report[side].pages + " стр.)").join(" / ") + (time ? " · доступен до " + time : "");
  $("download").href = endpoint + "/report.pdf";
  const warnings = sides.flatMap((side) => report[side].unreadable.length ? [
    (side === "left" ? "Слева" : "Справа") + " не удалось извлечь весь текст со страниц " +
    report[side].unreadable.join(", ") + ".",
  ] : []);
  $("coverage").textContent = warnings.join(" ");
  $("coverage").hidden = !warnings.length;
  const options = Object.keys(labels).filter((kind) => report.counts[kind]);
  $("counts").replaceChildren(...options.map((kind) => {
    const entry = node("li", labels[kind]);
    entry.append(node("strong", String(report.counts[kind])));
    return entry;
  }));
  const all = node("option", "Все изменения");
  all.value = "all";
  $("filter").replaceChildren(all, ...options.map((kind) => {
    const option = node("option", labels[kind]);
    option.value = kind;
    return option;
  }));
  drawFindings();
  $("report").hidden = false;
  if (focus) $("report-title").focus();
}

function renderFinding(item) {
  const card = node("article", "", "finding");
  const header = node("div", "", "finding-header");
  header.append(node("h3", labels[item.kind] + (item.moved && item.kind !== "moved" ? " · перенесено" : "")));
  if (item.topics.length) header.append(node("span", item.topics.map((topic) => topics[topic]).join(" · "), "topics"));
  card.append(header);
  if (item.explanation) card.append(node("p", item.explanation, "explanation"));
  if (item.checks?.length) card.append(node("p", "Проверить · " + item.checks.join(" · "), "topics"));
  const columns = node("div", "", "quotes");
  for (const side of sides) {
    const citations = [item[side], ...(item["related_" + side] || [])].filter(Boolean);
    const quote = node("div", "", "quote");
    const position = side === "left" ? "Слева" : "Справа";
    for (const block of citations) {
      const location = position + " · стр. " + block.page + (block.ocr ? " · OCR" : "") +
        (block.label ? " · " + block.label : "");
      const link = node("button", location, "source");
      link.type = "button";
      link.addEventListener("click", () => showPreview(side, block.page));
      quote.append(link, node("p", block.text));
    }
    if (!citations.length) {
      quote.append(node("span", position + " · нет соответствия", "missing"));
    }
    columns.append(quote);
  }
  card.append(columns);
  return card;
}

function drawFindings() {
  const filter = $("filter").value;
  const entries = report.findings.filter((item) => filter === "all" ? item.kind !== "same" : item.kind === filter);
  const ordered = Object.keys(labels).flatMap((kind) => entries.filter((item) => item.kind === kind));
  $("findings").replaceChildren(...ordered.map(renderFinding));
  if (!entries.length) {
    $("findings").append(node("p", report.findings.length ? "Изменения не обнаружены." :
      "Нет текста для сопоставления.", "empty"));
  }
  $("unchanged").hidden = filter !== "all" || !report.counts.same;
  $("unchanged").open = false;
  $("unchanged-label").textContent = "Показать совпадения (" + report.counts.same + ")";
  $("unchanged-list").replaceChildren();
}

$("unchanged").addEventListener("toggle", () => {
  if ($("unchanged").open && !$("unchanged-list").childElementCount) {
    $("unchanged-list").replaceChildren(...report.findings.filter((item) => item.kind === "same").map(renderFinding));
  }
});
$("filter").addEventListener("change", drawFindings);

function showPreview(side, page) {
  const name = report[side].name;
  $("preview-title").textContent = name;
  $("preview-meta").textContent = "Страница " + page + " из " + report[side].pages;
  $("preview-status").textContent = "Загрузка страницы";
  const image = document.createElement("img");
  image.id = "preview-image";
  image.hidden = true;
  image.alt = name + ", страница " + page;
  image.onload = () => {
    $("preview-status").textContent = "";
    image.hidden = false;
  };
  image.onerror = () => { $("preview-status").textContent = "Страница недоступна."; };
  image.src = endpoint + "/pages/" + side + "/" + page + ".png";
  $("preview-page").replaceChildren(image);
  dialog.showModal();
}

const saved = sessionStorage.getItem("comparison");
if (saved) {
  setWorking(true);
  setStage({});
  watch(saved, false).catch((error) => showError(error.message)).finally(() => setWorking(false));
}
