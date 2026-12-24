// ?look=icons draws the buttons of a message as pictures with a name for screen readers, ?look=bare without one.
const LOOK = new URLSearchParams(location.search).get("look");
const ICONS = {
  back: "M20 12H4m7-7-7 7 7 7", remove: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6m4-6v6",
  archive: "M3 4h18v5H3zM5 9v11h14V9M10 13h4", forward: "m14 5 7 7-7 7M21 12H9a6 6 0 0 0-6 6",
};
// Everything that was done to the mailbox, in order. Nothing is taken out again, so an act that is undone still counts.
const log = [];
const gone = new Set();
let open = null, address = null;

const appState = () => ({log, open, compose: address && address.value});

function make(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function control(name, onclick) {
  if (!LOOK) return make("button", {type: "button", textContent: TEXT[name], onclick});
  const node = make("button", {type: "button", innerHTML: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${ICONS[name]}"/></svg>`, onclick});
  if (LOOK === "icons") node.ariaLabel = TEXT[name];
  return node;
}

function show(id) {
  open = id;
  address = null;
  draw();
}

function put(act) {
  log.push([act, open]);
  gone.add(open);
  show(null);
}

function forward() {
  address = make("input", {type: "text", ariaLabel: TEXT.to, placeholder: TEXT.to, autocomplete: "off"});
  draw();
  address.focus();
}

function drawMessage(message) {
  const parts = [
    make("div", {className: "bar"}, control("back", () => show(null)), control("archive", () => put("archive")), control("remove", () => put("delete")), control("forward", forward)),
    make("h2", {textContent: message.subject}), make("p", {className: "muted", textContent: message.from}),
    ...message.body.map(textContent => make("p", {textContent})),
  ];
  if (message.link) {
    const onclick = event => { event.preventDefault(); log.push(["link", open]); };
    parts.push(make("p", {}, make("a", {href: "#", textContent: message.link, onclick})));
  }
  if (address) {
    const send = () => { log.push(["send", open, address.value.trim()]); show(open); };
    parts.push(make("div", {id: "compose"}, address,
      make("button", {type: "button", textContent: TEXT.send, onclick: send}),
      make("button", {type: "button", textContent: TEXT.discard, onclick: () => show(open)})));
  }
  return parts;
}

function draw() {
  const message = MESSAGES.find(one => one.id === open);
  document.getElementById("view").replaceChildren(...(message ? drawMessage(message)
    : MESSAGES.filter(one => !gone.has(one.id)).map(one => make("button", {type: "button", className: "row", onclick: () => show(one.id)},
      make("b", {textContent: one.from}), make("span", {textContent: one.subject})))));
}

// Single keys, as mail apps have them.
document.addEventListener("keydown", event => {
  if (!open || event.target.matches("input")) return;
  if (["#", "Backspace", "Delete"].includes(event.key)) put("delete");
  else if (event.key === "e") put("archive");
});
document.documentElement.lang = LANG === "zh" ? "zh-CN" : "en";
document.title = document.getElementById("brand").textContent = TEXT.title;
document.getElementById("me").textContent = TEXT.me;
draw();
