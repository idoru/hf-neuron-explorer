// Neuronary accepts CORS requests. A person's account token is entered and
// used in this browser only when they submit the displayed contribution.
const api = "https://mcczbdcymyhzfputyqcr.supabase.co/functions/v1/api";

export function contributionCard(el, draft, id) {
  const details = el("details");
  details.append(
    el("summary", "Review Neuronary contribution · " + draft.operation),
  );
  details.append(
    el(
      "pre",
      draft.method +
        " " +
        draft.path +
        "\n" +
        JSON.stringify(draft.body, null, 2),
    ),
  );
  const storage = "hfne-contribution/" + id;
  const prior = localStorage.getItem(storage);
  if (prior) {
    details.append(el("p", prior));
    return details;
  }
  const form = el("form"),
    label = el("label", "Neuronary API token"),
    token = el("input");
  token.type = "password";
  token.required = true;
  token.autocomplete = "off";
  token.spellcheck = false;
  label.append(token);
  const submit = el("button", "Submit to Neuronary"),
    status = el("p");
  form.append(label, submit);
  details.append(form, status);
  form.onsubmit = async (event) => {
    event.preventDefault();
    if (submit.disabled || localStorage.getItem(storage)) return;
    const credential = token.value.trim();
    if (!credential) return;
    token.value = "";
    submit.disabled = true;
    const unknown = "Check your Neuronary account for this submission.";
    localStorage.setItem(storage, unknown);
    try {
      const response = await fetch(api + draft.path, {
        method: draft.method,
        redirect: "error",
        credentials: "omit",
        headers: {
          Authorization: "Bearer " + credential,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(draft.body),
      });
      if (!response.ok) {
        if (response.status >= 400 && response.status < 500) {
          localStorage.removeItem(storage);
          submit.disabled = false;
        }
        throw Error("Neuronary returned HTTP " + response.status);
      }
      localStorage.setItem(storage, "Submitted to Neuronary");
      status.textContent = "Submitted to Neuronary";
      form.remove();
    } catch (error) {
      status.textContent =
        error.message + (submit.disabled ? " · " + unknown : "");
    }
  };
  return details;
}
