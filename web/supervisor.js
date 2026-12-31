import { api, element, money, slip } from "./shared.js";

const $ = (id) => document.getElementById(id);
const VERDICTS = { true: "Within policy.", false: "Outside policy.", null: "Policy leaves this to you." };

let key = "";
let last = "";

function describe(request) {
  const amount = request.action === "refund" && request.within_policy ? ` Refund due: ${money(request.amount)}.` : "";
  return [
    element("p", { text: `${request.customer}, ${request.plan} plan, billed ${request.billing === "annual" ? "yearly" : "monthly"}` }),
    element("blockquote", { text: `“${request.message}”` }),
    element("p", {}, element("strong", { text: VERDICTS[request.within_policy] }), ` ${request.explanation}${amount}`),
  ];
}

function waitingSlip(request) {
  const id = `note-${request.id}`;
  const note = element("input", { id, className: "field", maxlength: 500, autocomplete: "off" });
  const error = element("p", { className: "error", role: "alert" });
  const approve = element("button", { className: "button", type: "button", text: "Approve" });
  const decline = element("button", { className: "button quiet", type: "button", text: "Decline" });

  const decide = async (approved) => {
    approve.disabled = decline.disabled = true;
    try {
      await api(`/api/requests/${request.id}`, { body: { approved, note: note.value }, headers: { "X-Supervisor-Key": key } });
      await refresh();
    } catch (problem) {
      error.textContent = problem.message;
      approve.disabled = decline.disabled = false;
    }
  };
  approve.addEventListener("click", () => decide(true));
  decline.addEventListener("click", () => decide(false));

  const node = slip(request, {}, ...describe(request));
  node.querySelector(".stamp").remove();
  node.append(
    element("div", { className: "decide" },
      element("label", { for: id, text: "Note to the customer (optional)" }), note,
      element("div", { className: "actions" }, approve, decline), error),
  );
  return node;
}

async function refresh() {
  const requests = await api("/api/requests", { headers: { "X-Supervisor-Key": key } });
  const snapshot = JSON.stringify(requests);
  if (snapshot === last) return;
  last = snapshot;

  const waiting = requests.filter((r) => r.status === "pending");
  // Keep slips that are already on screen, so a half-written note is not lost.
  const existing = new Map([...$("waiting").children].map((n) => [n.dataset.id, n]));
  $("waiting").replaceChildren(
    ...waiting.map((r) => {
      const node = existing.get(String(r.id)) ?? waitingSlip(r);
      node.dataset.id = r.id;
      return node;
    }),
  );
  $("none-waiting").hidden = waiting.length > 0;
  const decided = requests.filter((r) => r.status !== "pending").toReversed();
  $("decided-title").hidden = decided.length === 0;
  $("decided").replaceChildren(
    ...decided.map((r) => slip(r, {}, ...describe(r), ...(r.note ? [element("p", { text: `Note: ${r.note}` })] : []))),
  );
}

$("sign-in").addEventListener("submit", async (event) => {
  event.preventDefault();
  key = $("key").value;
  try {
    await refresh();
    $("sign-in").hidden = true;
    $("desk").hidden = false;
    setInterval(async () => {
      if (document.hidden) return;
      try {
        await refresh();
        $("notice").hidden = true;
      } catch (error) {
        $("notice").textContent = `This list may be out of date. ${error.message}`;
        $("notice").hidden = false;
      }
    }, 4000);
  } catch (error) {
    $("sign-in-error").textContent = error.message;
  }
});
