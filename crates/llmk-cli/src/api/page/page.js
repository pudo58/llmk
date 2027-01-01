"use strict";
// Trang chat của `llmk api`. Chữ của model chỉ đi vào trang qua textContent, không bao giờ qua HTML.

const $ = (id) => document.getElementById(id);
const [log, empty, form, box, send, think, tone, room, hint] =
  ["log", "empty", "form", "box", "send", "think", "tone", "room", "hint"].map($);
const SAVED = "llmk-chat";
const SPOKEN = "llmk-lang";

/** Chữ của trang theo ngôn ngữ. Chữ gửi cho model nằm ở `describe`. */
const TEXT = {
  vi: {
    locale: "vi-VN",
    other: "English",
    roomTitle: "Số token của hội thoại trên giới hạn ngữ cảnh",
    fresh: "Chat mới",
    emptyTitle: "Bạn muốn hỏi gì?",
    emptyText: "Model chạy ngay trên máy này, nội dung không gửi đi đâu cả.",
    ask: "Nhập câu hỏi",
    question: "Câu hỏi",
    think: "Suy nghĩ trước khi trả lời",
    toneTitle: "Càng sáng tạo thì mỗi lần hỏi càng dễ ra câu trả lời khác nhau",
    tone: "Kiểu trả lời",
    steady: "Ổn định",
    balanced: "Cân bằng",
    creative: "Sáng tạo",
    hint: "Enter để gửi, Shift+Enter để xuống dòng",
    send: "Gửi",
    stop: "Dừng",
    copy: "Chép",
    copied: "Đã chép",
    copyFailed: "Không chép được",
    thinking: "Đang suy nghĩ",
    thoughts: "Phần suy nghĩ",
    tokens: "token",
    speed: "token/s",
    tooLong: "Hội thoại đã dài hơn giới hạn. Hãy bấm Chat mới, hoặc chạy lại llmk api với --ctx lớn hơn.",
    readingAhead: "Đang đọc trước...",
    readAhead: "Đã đọc trước, gửi là trả lời ngay",
    textTooLong: "Nội dung này dài hơn giới hạn hội thoại",
    reading: (secs) => `Đang đọc, ${secs} giây`,
    cutOff: ", dừng vì hết giới hạn hội thoại",
    stopped: "Đã dừng",
    lost: "Mất kết nối tới llmk. Xem cửa sổ đang chạy llmk api.",
    confirmFresh: "Xoá hội thoại này và bắt đầu lại?",
    offline: "không kết nối được",
  },
  en: {
    locale: "en-US",
    other: "Tiếng Việt",
    roomTitle: "Tokens in this conversation, out of the context limit",
    fresh: "New chat",
    emptyTitle: "What would you like to ask?",
    emptyText: "The model runs on this machine. Nothing you type is sent anywhere.",
    ask: "Type a question",
    question: "Question",
    think: "Think before answering",
    toneTitle: "The more creative, the more the answer changes from one try to the next",
    tone: "Answer style",
    steady: "Steady",
    balanced: "Balanced",
    creative: "Creative",
    hint: "Enter to send, Shift+Enter for a new line",
    send: "Send",
    stop: "Stop",
    copy: "Copy",
    copied: "Copied",
    copyFailed: "Could not copy",
    thinking: "Thinking",
    thoughts: "Thoughts",
    tokens: "tokens",
    speed: "tokens/s",
    tooLong: "This conversation is longer than the limit. Click New chat, or run llmk api again with a larger --ctx.",
    readingAhead: "Reading ahead...",
    readAhead: "Already read: the answer starts as soon as you send",
    textTooLong: "This text is longer than the conversation limit",
    reading: (secs) => `Reading, ${secs} s`,
    cutOff: ", stopped at the conversation limit",
    stopped: "Stopped",
    lost: "Lost the connection to llmk. Check the window running llmk api.",
    confirmFresh: "Delete this conversation and start over?",
    offline: "cannot connect",
  },
};

/** Ngôn ngữ đã chọn trên trang này, không thì theo trình duyệt: tiếng Việt khi trình duyệt có tiếng Việt. */
function spoken() {
  try {
    const kept = localStorage.getItem(SPOKEN);
    if (kept in TEXT) return kept;
  } catch {
    // Không đọc được bộ nhớ của trình duyệt thì theo ngôn ngữ của nó.
  }
  const wants = navigator.languages ?? [navigator.language ?? ""];
  return wants.some((name) => name.toLowerCase().startsWith("vi")) ? "vi" : "en";
}

let lang = spoken();
let T = TEXT[lang];
let count = new Intl.NumberFormat(T.locale);

/** Đặt chữ cố định của trang theo `lang`. */
function speak() {
  T = TEXT[lang];
  count = new Intl.NumberFormat(T.locale);
  document.documentElement.lang = lang;
  for (const node of document.querySelectorAll("[data-t]")) node.textContent = T[node.dataset.t];
  for (const name of ["title", "placeholder", "aria-label"]) {
    for (const node of document.querySelectorAll(`[data-t-${name}]`)) {
      node.setAttribute(name, T[node.getAttribute(`data-t-${name}`)]);
    }
  }
  $("lang").textContent = T.other;
}

/** Hội thoại đang mở: [{role, content, reasoning, foot, bad}]. */
let turns = [];
/** Đoạn system đầu hội thoại (`describe`). Giữ nguyên suốt hội thoại: đổi là phải đọc lại từ đầu. */
let about = "";
/** Có giá trị khi đang đợi câu trả lời. */
let running = null;
let limit = 0;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

// ---- Markdown ----

// Dấu * giữa hai chữ hay hai số là phép nhân, không phải chữ nghiêng.
const INLINE =
  /(`+)([\s\S]*?[^`])\1(?!`)|\*\*(?=\S)([\s\S]*?\S)\*\*|(?<![\p{L}\p{N}*])\*(?=[^\s*])([^*]*[^\s*])\*(?![\p{L}\p{N}*])|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/u;

function inline(text, into) {
  for (let hit; (hit = INLINE.exec(text)); text = text.slice(hit.index + hit[0].length)) {
    into.append(text.slice(0, hit.index));
    if (hit[2] !== undefined) {
      into.append(el("code", hit[2].replace(/^ (.*) $/s, "$1")));
    } else if (hit[3] !== undefined) {
      into.append(inline(hit[3], el("strong")));
    } else if (hit[4] !== undefined) {
      into.append(inline(hit[4], el("em")));
    } else {
      const link = inline(hit[5], el("a"));
      link.href = hit[6];
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      into.append(link);
    }
  }
  into.append(text);
  return into;
}

const FENCE = /^\s*(```+|~~~+)\s*([^`]*)$/;
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*$/;
const RULE = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const SPLIT = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const isTable = (lines, i) =>
  lines[i].includes("|") && i + 1 < lines.length && lines[i + 1].includes("-") && SPLIT.test(lines[i + 1]);
const isBlock = (lines, i) =>
  [FENCE, HEADING, RULE, ITEM, /^\s*>/].some((rule) => rule.test(lines[i])) || isTable(lines, i);
const indent = (line) => line.length - line.trimStart().length;

function cells(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
}

function codeBlock(text) {
  const pre = el("pre");
  pre.append(el("code", text));
  return pre;
}

function blocks(lines, into) {
  for (let i = 0; i < lines.length; ) {
    const line = lines[i];
    let hit;
    if (!line.trim()) {
      i += 1;
    } else if ((hit = FENCE.exec(line))) {
      const body = [];
      const cut = indent(line);
      for (i += 1; i < lines.length && !lines[i].trim().startsWith(hit[1]); i += 1) {
        body.push(lines[i].slice(Math.min(cut, indent(lines[i]))));
      }
      i += 1;
      into.append(codeBlock(body.join("\n")));
    } else if ((hit = HEADING.exec(line))) {
      into.append(inline(hit[2], el("h" + Math.min(hit[1].length + 2, 5))));
      i += 1;
    } else if (RULE.test(line)) {
      into.append(el("hr"));
      i += 1;
    } else if (/^\s*>/.test(line)) {
      const body = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i += 1) {
        body.push(lines[i].replace(/^\s*>\s?/, ""));
      }
      into.append(blocks(body, el("blockquote")));
    } else if (isTable(lines, i)) {
      const table = el("table");
      const row = (text, tag) => {
        const tr = el("tr");
        for (const cell of cells(text)) tr.append(inline(cell, el(tag)));
        return tr;
      };
      table.append(row(line, "th"));
      for (i += 2; i < lines.length && lines[i].includes("|"); i += 1) table.append(row(lines[i], "td"));
      const wide = el("div", undefined, "wide");
      wide.append(table);
      into.append(wide);
    } else if ((hit = ITEM.exec(line))) {
      i = list(lines, i, hit, into);
    } else {
      const body = [];
      for (; i < lines.length && lines[i].trim() && (!body.length || !isBlock(lines, i)); i += 1) {
        body.push(lines[i].trim());
      }
      const p = el("p");
      body.forEach((text, at) => {
        if (at) p.append(el("br"));
        inline(text, p);
      });
      into.append(p);
    }
  }
  return into;
}

/** Danh sách bắt đầu ở dòng `i`; dòng thụt sâu hơn dấu đầu mục thuộc về mục đó. Trả dòng kế tiếp. */
function list(lines, i, first, into) {
  const base = first[1].length;
  const ordered = /\d/.test(first[2]);
  const node = el(ordered ? "ol" : "ul");
  if (ordered) node.start = parseInt(first[2], 10);
  for (let hit; i < lines.length && (hit = ITEM.exec(lines[i])); ) {
    if (hit[1].length !== base || /\d/.test(hit[2]) !== ordered || RULE.test(lines[i])) break;
    const body = [hit[3]];
    for (i += 1; i < lines.length; i += 1) {
      const blank = !lines[i].trim();
      const next = blank ? lines[i + 1] : lines[i];
      if (next === undefined || !next.trim() || indent(next) <= base) break;
      body.push(lines[i]);
    }
    // Bỏ phần thụt chung của các dòng con.
    const cut = Math.min(...body.slice(1).filter((l) => l.trim()).map(indent), Infinity);
    const inner = blocks(body.map((l, at) => (at ? l.slice(cut) : l)), el("li"));
    if (inner.firstChild?.tagName === "P") inner.firstChild.replaceWith(...inner.firstChild.childNodes);
    node.append(inner);
    while (i + 1 < lines.length && !lines[i].trim() && ITEM.exec(lines[i + 1])?.[1].length === base) i += 1;
  }
  into.append(node);
  return i;
}

const markdown = (text) => blocks(text.replace(/\r\n?/g, "\n").split("\n"), el("div", undefined, "text"));

// ---- Hội thoại ----

function copyButton(read) {
  const button = el("button", T.copy);
  button.type = "button";
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(read());
      button.textContent = T.copied;
    } catch {
      button.textContent = T.copyFailed;
    }
    setTimeout(() => (button.textContent = T.copy), 1500);
  });
  return button;
}

/** Vẽ một lượt. `live`: câu trả lời còn đang viết. */
function draw(turn, live) {
  const node = el("div", undefined, "turn " + turn.role);
  if (turn.role === "user") {
    node.append(el("div", turn.content, "text"));
    return node;
  }
  if (turn.reasoning) {
    const more = el("details");
    more.open = live && !turn.content;
    more.append(el("summary", more.open ? T.thinking : T.thoughts), el("div", turn.reasoning.trim()));
    node.append(more);
  }
  if (turn.content) node.append(markdown(turn.content));
  const foot = el("div", undefined, "foot");
  if (!live && turn.content) foot.append(copyButton(() => turn.content));
  if (turn.foot) foot.append(el("span", turn.foot, turn.bad ? "bad" : ""));
  node.append(foot);
  return node;
}

const atEnd = () => log.scrollHeight - log.scrollTop - log.clientHeight < 80;
const toEnd = () => (log.scrollTop = log.scrollHeight);

function redraw() {
  empty.hidden = turns.length > 0;
  for (const node of log.querySelectorAll(".turn")) node.remove();
  for (const turn of turns) log.append(draw(turn, false));
  toEnd();
}

function showRoom(used) {
  room.textContent = used && limit ? `${count.format(used)} / ${count.format(limit)} ${T.tokens}` : "";
  room.classList.toggle("tight", used > limit * 0.85);
}

function save() {
  try {
    localStorage.setItem(SAVED, JSON.stringify({ turns, about, think: think.checked, tone: tone.value }));
  } catch {
    // Hết chỗ lưu thì vẫn chat được, chỉ là tải lại trang sẽ mất.
  }
}

function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(SAVED));
    turns = saved.turns.filter((t) => typeof t.content === "string");
    about = typeof saved.about === "string" ? saved.about : "";
    think.checked = saved.think === true;
    if ([...tone.options].some((one) => one.value === saved.tone)) tone.value = saved.tone;
  } catch {
    turns = [];
  }
}

/** Từng object JSON của luồng `text/event-stream`. */
async function* events(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  for (let held = ""; ; ) {
    const { value, done } = await reader.read();
    if (done) return;
    held += value;
    for (let at; (at = held.indexOf("\n\n")) >= 0; held = held.slice(at + 2)) {
      const data = held.slice(0, at).replace(/^data: /, "");
      if (data === "[DONE]") return;
      yield JSON.parse(data);
    }
  }
}

function busy(on) {
  send.textContent = on ? T.stop : T.send;
  send.classList.toggle("stop", on);
}

const why = (code) => ({ context_length_exceeded: T.tooLong })[code];

/** Những điều model không tự biết được: đang chạy ở đâu, và hôm nay là ngày nào. */
function describe(model) {
  const today = new Intl.DateTimeFormat(T.locale, { dateStyle: "full" }).format(new Date());
  if (lang === "en") {
    const device = model.device === "CPU" ? "CPU" : `${model.device} card and CPU`;
    return [
      "Information filled in by llmk, not written by the user:",
      "- The inference software running you is llmk, on the user's own machine, with no outside server. It is not vLLM, llama.cpp or Ollama.",
      `- Model file: ${model.id}. Hardware: ${device}. Maximum context: ${count.format(limit)} tokens.`,
      `- Today is ${today}.`,
      "- You have no network access and no tools.",
      "Mention these only when the user asks or when the answer needs them.",
    ].join("\n");
  }
  const device = model.device === "CPU" ? "CPU" : `card ${model.device} và CPU`;
  return [
    "Thông tin do llmk tự điền, không phải lời người dùng:",
    "- Phần mềm inference đang chạy bạn: llmk, chạy ngay trên máy của người dùng, không qua máy chủ bên ngoài. Không phải vLLM, llama.cpp hay Ollama.",
    `- File model: ${model.id}. Phần cứng: ${device}. Ngữ cảnh tối đa: ${count.format(limit)} token.`,
    `- Hôm nay là ${today}.`,
    "- Bạn không truy cập được mạng và không có công cụ nào.",
    "Chỉ nhắc tới những điều này khi người dùng hỏi hoặc khi cần cho câu trả lời.",
  ].join("\n");
}

/** Câu đầu dài từ chừng này chữ là tài liệu, llmk sẽ lưu phần đã đọc xuống đĩa. */
const BOOK = 60000;

/**
 * Tài liệu dài chỉ tìm lại được khi mọi chữ đứng trước nó giống hệt lần trước. Ngày và giới hạn ngữ cảnh đổi
 * được, nên với tài liệu thì hai thứ đó không đứng trước nó: ngày chuyển xuống cuối câu đầu.
 */
function bookish(text) {
  const lines = text.split("\n");
  // `text` giữ ngôn ngữ lúc hội thoại bắt đầu, có thể khác ngôn ngữ của trang bây giờ.
  const english = lines.some((line) => line.startsWith("- Today is"));
  const day = lines.find((line) => line.startsWith(english ? "- Today is" : "- Hôm nay là")) ?? "";
  const room = english ? / Maximum context: [^\n]*$/ : / Ngữ cảnh tối đa: [^\n]*$/;
  const rest = lines.filter((line) => line !== day).map((line) => line.replace(room, ""));
  const added = english ? "llmk adds" : "llmk ghi thêm";
  return { system: rest.join("\n"), note: day && `\n\n(${added}: ${day.slice(2)})` };
}

/**
 * Phần chung của yêu cầu trả lời và yêu cầu đọc trước: phải giống hệt nhau thì mới dùng lại được. `sent`: câu
 * cuối đã gửi, không còn đang gõ.
 */
async function conversation(chat, sent) {
  if (!about) {
    const model = await ready;
    about = model ? describe(model) : "";
    $("model").title = about;
  }
  let intro = about;
  const messages = chat.map(({ role, content }) => ({ role, content }));
  if (about && messages[0]?.content.length >= BOOK) {
    const { system, note } = bookish(about);
    intro = system;
    if (sent || messages.length > 1) messages[0].content += note;
  }
  if (intro) messages.unshift({ role: "system", content: intro });
  return {
    messages,
    enable_thinking: think.checked,
  };
}

async function post(path, body, signal) {
  const reply = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(body),
  });
  if (!reply.ok) {
    const { error } = await reply.json();
    throw Object.assign(new Error(why(error.code) ?? error.message), { code: error.code });
  }
  return reply;
}

// ---- Đọc trước câu đang gõ ----

/** Đủ dài để người dùng thấy được là llmk đang đọc. */
const LONG = 1500;
let reading = null;
let seen = null;
let timer = 0;

/** Câu đang gõ vừa đổi: đọc trước sau `wait` mili giây không đổi thêm. */
function readSoon(wait) {
  clearTimeout(timer);
  timer = setTimeout(readAhead, wait);
}

function stopReading() {
  clearTimeout(timer);
  reading?.abort();
  reading = null;
  seen = null;
  say("");
}

function say(text, bad) {
  hint.textContent = text || T.hint;
  hint.classList.toggle("bad", Boolean(bad));
}

/** Gửi câu đang gõ cho llmk đọc sẵn. Máy chủ tự bỏ từ cuối còn dở, và giữ phần đã đọc khi bị ngắt. */
async function readAhead() {
  const text = box.value.trimStart();
  let end = text.length;
  while (end && !/\s/.test(text[end - 1])) end -= 1;
  // Chỉ từ cuối còn đang gõ thay đổi thì không có gì mới để đọc.
  const settled = `${think.checked} ${text.slice(0, end)}`;
  if (running || settled === seen) return;
  seen = settled;
  reading?.abort();
  const mine = (reading = new AbortController());
  const long = text.length > LONG;
  say(long ? T.readingAhead : "");
  try {
    const body = await conversation([...turns, { role: "user", content: text }]);
    const { usage, read_tokens } = await (await post("/v1/chat/read_ahead", body, mine.signal)).json();
    if (mine !== reading) return;
    showRoom(usage.prompt_tokens);
    const left = usage.prompt_tokens - usage.prompt_tokens_details.cached_tokens - read_tokens;
    say(long && left < 100 ? T.readAhead : "");
  } catch (err) {
    if (mine !== reading) return;
    seen = null;
    // Lỗi khác thì bấm Gửi sẽ thấy.
    say(err.code === "context_length_exceeded" ? T.textTooLong : "", true);
  }
}

async function ask(question) {
  stopReading();
  // "Chat mới" thay `turns` bằng mảng khác; lượt đang dở vẫn ghi vào mảng cũ rồi bỏ.
  const chat = turns;
  chat.push({ role: "user", content: question });
  empty.hidden = true;
  log.append(draw(chat.at(-1), false));
  const turn = { role: "assistant", content: "", reasoning: "" };
  const began = performance.now();
  let node = draw(turn, true);
  let wrote = 0;
  let usage = null;
  let finish = null;
  let drawn = 0;
  log.append(node);
  toEnd();
  running = new AbortController();
  busy(true);

  const paint = (live) => {
    const stay = atEnd();
    const fresh = draw(turn, live);
    // Người dùng tự mở hay đóng phần suy nghĩ thì giữ nguyên.
    const [before, after] = [node.querySelector("details"), fresh.querySelector("details")];
    if (before && after && node.dataset.touched) {
      after.open = before.open;
      fresh.dataset.touched = "1";
    }
    after?.querySelector("summary").addEventListener("click", () => (fresh.dataset.touched = "1"));
    node.replaceWith(fresh);
    node = fresh;
    if (stay) toEnd();
  };
  const clock = setInterval(() => {
    if (!wrote) turn.foot = T.reading(Math.round((performance.now() - began) / 1000));
    paint(true);
  }, 1000);

  try {
    const body = {
      ...(await conversation(chat, true)),
      stream: true,
      stream_options: { include_usage: true },
      temperature: Number(tone.value),
      language_lock: true,
    };
    const reply = await post("/v1/chat/completions", body, running.signal);
    for await (const part of events(reply.body)) {
      if (part.error) throw new Error(part.error.message);
      usage = part.usage ?? usage;
      const choice = part.choices?.[0];
      if (!choice) continue;
      finish = choice.finish_reason ?? finish;
      const { content = "", reasoning_content: reasoning = "" } = choice.delta;
      if (!content && !reasoning) continue;
      wrote ||= performance.now();
      turn.foot = "";
      turn.content += content;
      turn.reasoning += reasoning;
      if (performance.now() - drawn > 60) {
        paint(true);
        drawn = performance.now();
      }
    }
    const secs = (performance.now() - wrote) / 1000;
    const speed = usage && wrote && secs > 0.2 ? `, ${Math.round((usage.completion_tokens - 1) / secs)} ${T.speed}` : "";
    turn.foot = usage ? `${count.format(usage.completion_tokens)} ${T.tokens}${speed}` : "";
    if (finish === "length") turn.foot += T.cutOff;
    if (usage) turn.used = usage.total_tokens;
  } catch (err) {
    turn.bad = err.name !== "AbortError";
    turn.foot = !turn.bad
      ? T.stopped
      : err instanceof TypeError
        ? T.lost
        : err.message;
  }
  clearInterval(clock);
  running = null;
  busy(false);
  if (chat !== turns) return;
  if (turn.content) {
    chat.push(turn);
  } else {
    // Câu chưa được trả lời quay lại ô nhập, không nằm trong hội thoại gửi đi lần sau.
    chat.pop();
    if (!box.value) box.value = question;
    grow();
  }
  paint(false);
  showRoom(turn.used);
  save();
  // Đọc luôn câu trả lời vừa xong (phần suy nghĩ không nằm trong hội thoại nên phải đọc lại) và phần
  // người dùng đã gõ trong lúc đợi.
  readSoon(0);
}

function grow() {
  box.style.height = "auto";
  box.style.height = box.scrollHeight + 2 + "px";
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (running) {
    running.abort();
    return;
  }
  const question = box.value.trim();
  if (!question) return;
  // Báo lỗi của lần trước không còn cần nữa.
  if (log.querySelectorAll(".turn").length > turns.length) redraw();
  box.value = "";
  grow();
  ask(question);
});
let typed = 0;
box.addEventListener("input", () => {
  grow();
  // Dán cả đoạn thì đọc ngay, đang gõ thì đợi một nhịp.
  readSoon(Math.abs(box.value.length - typed) > 50 ? 0 : 250);
  typed = box.value.length;
});
box.addEventListener("keydown", (event) => {
  // Đang gõ dở bằng bộ gõ thì Enter là của bộ gõ.
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  if (!running) form.requestSubmit();
});
think.addEventListener("change", () => {
  save();
  if (box.value) readSoon(0);
});
tone.addEventListener("change", save);
$("fresh").addEventListener("click", () => {
  if (turns.length && !confirm(T.confirmFresh)) return;
  running?.abort();
  stopReading();
  turns = [];
  about = "";
  redraw();
  showRoom(0);
  save();
  box.focus();
});

$("lang").addEventListener("click", () => {
  lang = lang === "vi" ? "en" : "vi";
  try {
    localStorage.setItem(SPOKEN, lang);
  } catch {
    // Không lưu được thì lần tải trang sau lại theo trình duyệt.
  }
  speak();
  busy(Boolean(running));
  say("");
  redraw();
  showRoom(turns.findLast((turn) => turn.used)?.used);
});

speak();
restore();
redraw();
$("model").title = about;
const ready = fetch("/v1/models")
  .then((reply) => reply.json())
  .then(({ data: [model] }) => {
    $("model").textContent = model.id;
    limit = model.max_model_len ?? 0;
    showRoom(turns.findLast((turn) => turn.used)?.used);
    return model;
  })
  .catch(() => {
    $("model").textContent = T.offline;
    return null;
  });
