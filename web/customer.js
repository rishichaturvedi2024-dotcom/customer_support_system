import { api, element, money, slip } from "./shared.js";

const $ = (id) => document.getElementById(id);
const STARTERS = [
  "What plans do you offer?",
  "The app crashes when I upload a file",
  "What is your refund policy?",
  "I want my money back",
];
const REQUESTS = {
  refund: "Request a refund",
  cancel: "Cancel my subscription",
  close_account: "Close my account",
  other: "Something else",
};
const STATUS = { active: "Active", cancelling: "Ending", closed: "Closed" };

let session = null; // { path, headers } of the open conversation
let sending = false;
let shown = { messages: 0, stamps: {} };

function addMessage({ from, text, sources = [] }, extra) {
  const node = element("div", { className: `message${from === "customer" ? " customer-says" : ""}`, text });
  if (sources.length) node.append(element("small", { text: `From: ${sources.join("; ")}` }));
  if (extra) node.classList.add(extra);
  $("log").append(node);
  node.scrollIntoView({ block: "end" });
  return node;
}

function showStarters() {
  const buttons = STARTERS.map((text) => {
    const button = element("button", { className: "button quiet", type: "button", text });
    button.addEventListener("click", () => send(text));
    return button;
  });
  $("log").replaceChildren(
    element("p", { text: "Ask about plans, billing, your account, or a problem with the software." }),
    element("div", { className: "starters" }, ...buttons),
  );
}

function showRecord({ customer, requests }) {
  $("name").textContent = customer.name;
  const ends = new Date(`${customer.period_ends}T00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
  const rows = {
    Plan: customer.plan,
    Price: `${money(customer.price)} ${customer.billing === "annual" ? "a year" : "a month"}`,
    Status: STATUS[customer.status] ?? customer.status,
    [customer.status === "active" ? "Renews" : "Access until"]: ends,
  };
  $("account").replaceChildren(
    ...Object.entries(rows).map(([k, v]) => element("div", {}, element("dt", { text: k }), element("dd", { text: v }))),
  );
  $("record").classList.toggle("empty", requests.length === 0);
  $("no-requests").hidden = requests.length > 0;

  const changed = requests.some((r) => shown.stamps[r.id] !== r.status);
  if (changed || !requests.length) {
    $("slips").replaceChildren(
      ...requests.toReversed().map((r) => {
        const fresh = shown.stamps[r.id] !== undefined && shown.stamps[r.id] !== r.status;
        const amount = r.action === "refund" && r.status === "approved" && r.amount;
        return slip(r, { fresh }, ...(amount ? [element("p", { text: money(amount) })] : []));
      }),
    );
  }
  shown.stamps = Object.fromEntries(requests.map((r) => [r.id, r.status]));
}

function showOffer() {
  const buttons = Object.entries(REQUESTS).map(([action, text]) => {
    const button = element("button", { className: "button quiet", type: "button", text });
    button.addEventListener("click", async () => {
      buttons.forEach((b) => (b.disabled = true));
      try {
        await api(`${session.path}/requests`, { body: { action }, headers: session.headers });
        await refresh();
      } catch (error) {
        buttons.forEach((b) => (b.disabled = false));
        showProblem(error);
      }
    });
    return button;
  });
  const offer = element("div", { className: "offer" },
    element("p", { text: "Would you like a supervisor to act on this?" }),
    element("div", { className: "starters" }, ...buttons));
  $("log").append(offer);
  offer.scrollIntoView({ block: "end" });
}

async function refresh() {
  const current = session;
  const data = await api(current.path, { headers: current.headers });
  if (current !== session || sending) return; // switched customer or started sending meanwhile
  $("notice").hidden = true;
  showRecord(data);
  if (data.messages.length !== shown.messages) {
    $("log").replaceChildren();
    data.messages.forEach((m) => addMessage(m));
    if (data.offer_request) showOffer();
    shown.messages = data.messages.length;
  }
}

function showProblem(error) {
  $("notice").textContent = error.message;
  $("notice").hidden = false;
}

async function send(text) {
  if (sending || !session) return;
  sending = true;
  const current = session;
  setBusy(true);
  if (!shown.messages) $("log").replaceChildren();
  $("log").querySelector(".offer")?.remove();
  const mine = addMessage({ from: "customer", text });
  const waiting = addMessage({ from: "assistant", text: "Writing a reply…" }, "muted");
  const started = Date.now();
  const timer = setInterval(() => {
    waiting.textContent = `Writing a reply… ${Math.round((Date.now() - started) / 1000)}s`;
  }, 1000);
  try {
    await api(`${current.path}/messages`, { body: { message: text }, headers: current.headers });
    sending = false;
    await refresh();
  } catch (error) {
    waiting.remove();
    mine.remove();
    $("message").value ||= text; // give the message back, unless they started another
    showProblem(error);
  } finally {
    clearInterval(timer);
    sending = false;
    setBusy(false);
    $("message").focus();
  }
}

function setBusy(busy) {
  $("compose").querySelector("button").disabled = $("customer").disabled = busy;
}

// The conversation is kept for this browser tab, so a reload does not lose it.
const saved = {
  key: (customerId) => `conversation-${customerId}`,
  read(customerId) {
    try {
      return JSON.parse(sessionStorage.getItem(this.key(customerId)));
    } catch {
      return null;
    }
  },
  write(customerId, value) {
    try {
      sessionStorage.setItem(this.key(customerId), JSON.stringify(value));
    } catch {
      // Storage can be turned off. The chat still works, but not after a reload.
    }
  },
};

async function open(customerId) {
  session = null;
  setBusy(true);
  let opened = saved.read(customerId);
  if (opened) {
    // The server may have been reset since.
    await api(opened.path, { headers: opened.headers }).catch((error) => {
      if (error.status !== 403) throw error;
      opened = null;
    });
  }
  if (!opened) {
    const { conversation_id, token } = await api("/api/conversations", { body: { customer_id: customerId } });
    opened = { path: `/api/conversations/${conversation_id}`, headers: { "X-Conversation-Token": token } };
    saved.write(customerId, opened);
  }
  session = opened;
  shown = { messages: 0, stamps: {} };
  showStarters();
  setBusy(false);
  await refresh();
}

/** Loads whatever is still missing. Runs again until the server and the models are ready. */
async function connect() {
  if (!$("customer").options.length) {
    const customers = await api("/api/customers");
    $("customer").append(...customers.map((c) => element("option", { value: c.id, text: `${c.name}, ${c.plan} ${c.billing}` })));
  }
  const health = await api("/api/health");
  if (!health.ready) throw new Error(health.problem);
  await open($("customer").value);
}

$("compose").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("message").value.trim();
  if (!text || sending || !session) return;
  $("message").value = "";
  send(text);
});
$("customer").addEventListener("change", (event) => open(event.target.value).catch(showProblem));

async function tick() {
  try {
    if (!session) await connect();
    else if (!sending && !document.hidden) await refresh(); // picks up a supervisor's decision
  } catch (error) {
    showProblem(error);
  }
  setTimeout(tick, 4000);
}

setBusy(true);
$("log").append(element("p", { className: "muted", text: "Connecting…" }));
tick();
