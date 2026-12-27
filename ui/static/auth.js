// Sign-in, access requests and the owner's page. Text from people is always shown with textContent, never as HTML.
const $ = (selector) => document.querySelector(selector);

async function post(url, data) {
  const form = new FormData();
  Object.entries(data).forEach(([name, value]) => form.set(name, value));
  const response = await fetch(url, { method: "POST", body: form, headers: { "X-Data-Kitchen": "1" } });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(body.error || `Request failed (${response.status})`), { status: response.status });
  return body;
}

function say(text, kind) {
  const box = $("#msg");
  box.textContent = text;
  box.className = kind || "";
}

if ($("#signin")) {
  const show = (signup) => {
    $("#signin").hidden = signup;
    $("#signup").hidden = !signup;
    $("#to-signup").hidden = signup;
    $("#to-signin").hidden = !signup;
    $("#heading").textContent = signup ? "Ask for access" : "Sign in";
    say("");
  };
  $("#to-signup").addEventListener("click", () => show(true));
  $("#to-signin").addEventListener("click", () => show(false));

  $("#signin").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    button.disabled = true;
    try {
      await post("/api/auth/login", { email: $("#email").value, password: $("#password").value });
      location.href = "/";
    } catch (error) {
      say(error.message, "error");
      button.disabled = false;
    }
  });

  $("#signup").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    button.disabled = true;
    try {
      const body = await post("/api/auth/signup", { name: $("#name").value, email: $("#email2").value, password: $("#password2").value });
      say(body.message, "ok");
      $("#signup").reset();
    } catch (error) {
      say(error.message, "error");
    }
    button.disabled = false;
  });
}

if ($("#people")) {
  const when = (seconds) => (seconds ? new Date(seconds * 1000).toLocaleString() : "never");
  const cell = (text) => Object.assign(document.createElement("td"), { textContent: text });

  async function load() {
    const response = await fetch("/api/admin/users");
    if (response.status === 401) { location.href = "/login"; return; }
    const { users } = await response.json();
    $("#people").replaceChildren(...users.map((person) => {
      const row = document.createElement("tr");
      const name = cell(person.name ? `${person.name}` : "");
      const mail = cell(person.email);
      const status = document.createElement("td");
      status.append(Object.assign(document.createElement("span"), { className: `tag ${person.status}`, textContent: person.role === "admin" ? "owner" : person.status }));
      const actions = document.createElement("td");
      if (person.role !== "admin") {
        const add = (label, action, confirmText) => {
          const button = Object.assign(document.createElement("button"), { type: "button", textContent: label });
          if (action === "approve") button.classList.add("main");
          button.addEventListener("click", async () => {
            if (confirmText && !confirm(confirmText)) return;
            try {
              const body = await post("/api/admin/users", { email: person.email, action });
              say(body.password ? `New password for ${person.email}: ${body.password}  (shown once; send it to them)` : "Done", "ok");
              load();
            } catch (error) { say(error.message, "error"); }
          });
          actions.append(button);
        };
        if (person.status !== "approved") add("Approve", "approve");
        if (person.status === "approved") add("Block", "block", `Block ${person.email}? They are signed out at once.`);
        add("New password", "reset", `Make a new temporary password for ${person.email}?`);
        add("Remove", "delete", `Remove ${person.email}?`);
      }
      row.append(name, mail, status, cell(when(person.created)), cell(when(person.last_login)), actions);
      return row;
    }));
  }
  load();
}
