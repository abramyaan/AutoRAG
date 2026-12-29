"use strict";
const $ = id => document.getElementById(id);
const panel = $("panel"), input = $("question"), log = $("messages");
const endpoint = "/api/documents";
let pending = false;
let indexing = false;

function element(tag, value, style = "") {
  const node = document.createElement(tag);
  node.textContent = value;
  node.className = style;
  return node;
}

async function request(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error("Нет связи с сервером. Проверьте запуск AutoRAG.");
  }
  if (res.status === 204) return;
  const data = await res.json().catch(() => null);
  if (!res.ok || !data) throw new Error(data?.detail || "Сервис недоступен. Повторите позже.");
  return data;
}

function bottom() {
  $("scroll").scrollTop = $("scroll").scrollHeight;
}

function resize() {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
}
input.oninput = resize;
input.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
};
$("reset").onclick = () => {
  log.replaceChildren();
  $("welcome").hidden = false;
  input.value = "";
  resize();
  $("scroll").scrollTop = 0;
  input.focus();
};

function cite(source) {
  const details = element("details", "");
  const page = source.page ? " · стр. " + source.page : "";
  const title = "[" + source.label + "] " + source.name + " · фрагмент " + source.number + page;
  details.append(element("summary", title), element("blockquote", source.text));
  return details;
}

$("composer").onsubmit = async event => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || pending) return;
  pending = $("reset").disabled = $("sendButton").disabled = true;
  $("welcome").hidden = true;
  input.value = "";
  resize();
  const response = element("article", "Ищу ответ в документах…", "bot wait");
  log.append(element("article", question, "client"), response);
  bottom();
  try {
    const data = await request("/api/chat", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question})
    });
    response.className = "bot";
    response.textContent = data.answer;
    for (const source of data.sources) response.append(cite(source));
  } catch (error) {
    response.className = "bot error";
    response.textContent = error.message;
    if (!input.value) input.value = question;
    resize();
  } finally {
    pending = $("reset").disabled = $("sendButton").disabled = false;
    bottom();
    if (!panel.open) input.focus();
  }
};
document.querySelectorAll(".suggestions button").forEach(button => {
  button.onclick = () => {
    input.value = button.textContent;
    $("composer").requestSubmit();
  };
});

function documentRow(doc) {
  const row = element("div", "", "row");
  const name = element("div", doc.name);
  name.append(element("small", "Фрагментов — " + doc.chunks));
  const button = element("button", "", "icon");
  button.setAttribute("aria-label", "Удалить " + doc.name);
  button.innerHTML = '<svg aria-hidden="true"><use href="#trash"/></svg>';
  button.disabled = indexing;
  button.onclick = () => {
    $("warning").textContent = "Файл «" + doc.name + "» и его фрагменты исчезнут из поиска.";
    const dialog = $("confirm");
    dialog.returnValue = "";
    dialog.onclose = async () => {
      if (dialog.returnValue !== "yes") return;
      button.disabled = true;
      try {
        await request(endpoint + "/" + doc.id, {method: "DELETE"});
        $("feedback").textContent = "Документ удалён.";
      } catch (error) {
        $("feedback").textContent = error.message;
      }
      await refresh();
    };
    dialog.showModal();
  };
  row.append(name, button);
  return row;
}

async function refresh() {
  try {
    const docs = await request(endpoint);
    $("count").textContent = docs.length;
    $("list").replaceChildren(...docs.map(documentRow));
    $("notice").textContent = docs.length ? "" : "База пуста. Добавьте первый документ через скрепку.";
    if (!docs.length) $("list").textContent = "Документов пока нет.";
  } catch (error) {
    $("notice").textContent = $("feedback").textContent = error.message;
    $("count").textContent = "—";
  }
}
$("knowledge").onclick = () => {
  if (!indexing) $("feedback").textContent = "";
  panel.showModal();
  refresh();
};
$("attach").onclick = () => {
  $("knowledge").click();
  if (!indexing) $("file").click();
};
$("closePanel").onclick = () => panel.close();
$("upload").onclick = () => $("file").click();
$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file || indexing) return;
  $("file").value = "";
  if (file.size > 5 * 1024 ** 2) {
    $("feedback").textContent = "Файл больше 5 МиБ.";
    return;
  }
  indexing = $("upload").disabled = true;
  $("count").textContent = "…";
  $("feedback").textContent = "Индексирую «" + file.name + "»…";
  const body = new FormData();
  body.append("file", file);
  try {
    const doc = await request(endpoint, {method: "POST", body});
    $("feedback").textContent = "Готово. Фрагментов добавлено — " + doc.chunks;
  } catch (error) {
    $("feedback").textContent = error.message;
  } finally {
    indexing = $("upload").disabled = false;
    await refresh();
  }
};
refresh();
