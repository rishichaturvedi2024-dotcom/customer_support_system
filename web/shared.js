export const ACTIONS = {
  refund: "Refund",
  cancel: "Cancellation",
  close_account: "Account closure",
  other: "Needs a supervisor",
};
const STAMPS = { pending: "Waiting", approved: "Approved", rejected: "Declined" };

// Text is always set with textContent, so messages can never run as HTML.
export function element(tag, { text, className, ...attributes } = {}, ...children) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

export const money = (amount) =>
  amount.toLocaleString("en-US", { style: "currency", currency: "USD" });

export function slip(request, { fresh = false } = {}, ...details) {
  const title = element("h3", {}, ACTIONS[request.action], element("span", { className: "number", text: `No. ${request.id}` }));
  const stamp = element("span", { className: `stamp${fresh ? " fresh" : ""}`, text: STAMPS[request.status] });
  return element("article", { className: `slip ${request.status}` }, title, ...details, stamp);
}

export async function api(path, { body, headers = {} } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method: body ? "POST" : "GET",
      headers: { "Content-Type": "application/json", ...headers },
      body: body && JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the server. Check that it is running, then try again.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : "Something in that request was not valid.");
    error.status = response.status;
    throw error;
  }
  return data;
}
