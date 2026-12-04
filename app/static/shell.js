/* Theme and mobile navigation. No dependencies. Storage is wrapped: it can be unavailable (private mode, blocked cookies). */
(function () {
    var root = document.documentElement, KEY = "cx-theme";
    function read() { try { return localStorage.getItem(KEY) || "auto"; } catch (e) { return "auto"; } }
    function write(v) { try { localStorage.setItem(KEY, v); } catch (e) { /* ignore */ } }
    function apply(v) { if (v === "light" || v === "dark") root.setAttribute("data-theme", v); else root.removeAttribute("data-theme"); }
    apply(read());                                           // runs in <head>, before first paint: no flash of the wrong theme
    document.addEventListener("DOMContentLoaded", function () {
        var btn = document.getElementById("theme-toggle");
        var order = ["auto", "light", "dark"], names = { auto: "Theme: match system", light: "Theme: light", dark: "Theme: dark" };
        function label() { if (btn) btn.textContent = names[read()]; }
        if (btn) btn.addEventListener("click", function () { var next = order[(order.indexOf(read()) + 1) % 3]; write(next); apply(next); label(); if (window.cxRetheme) window.cxRetheme(); });
        label();
        var open = document.getElementById("nav-toggle"), body = document.body;
        function set(on) { body.classList.toggle("nav-open", on); if (open) open.setAttribute("aria-expanded", on ? "true" : "false"); }
        if (open) open.addEventListener("click", function () { set(!body.classList.contains("nav-open")); });
        document.addEventListener("keydown", function (e) { if (e.key === "Escape") set(false); });
        document.addEventListener("click", function (e) { if (body.classList.contains("nav-open") && !e.target.closest(".rail") && !e.target.closest("#nav-toggle")) set(false); });
    });

    /* Evidence forms: hash the chosen file in the browser (Web Crypto) and send only the fingerprint. The file never leaves this computer. */
    document.addEventListener("change", function (e) {
        var input = e.target;
        if (!input.matches || !input.matches("input[type=file][data-fingerprint]")) return;
        var form = input.form, out = form.querySelector("input[name=sha256]"), status = form.querySelector("[data-fingerprint-status]");
        var name = form.querySelector("input[name=filename]"), desc = form.querySelector("input[name=description]");
        var file = input.files && input.files[0];
        if (!file) return;
        if (!(window.crypto && crypto.subtle)) { if (status) status.textContent = "This browser cannot fingerprint files here (it needs https or localhost). Paste the SHA-256 instead."; return; }
        if (status) status.textContent = "Fingerprinting " + file.name + "...";
        file.arrayBuffer().then(function (buf) { return crypto.subtle.digest("SHA-256", buf); }).then(function (d) {
            var hex = Array.prototype.map.call(new Uint8Array(d), function (b) { return ("0" + b.toString(16)).slice(-2); }).join("");
            out.value = hex; if (name) name.value = file.name; if (desc && !desc.value) desc.value = file.name;
            if (status) status.textContent = "SHA-256 " + hex.slice(0, 16) + "... computed here; the file was not uploaded.";
        }).catch(function () { if (status) status.textContent = "Could not read that file. Paste the SHA-256 instead."; });
    });

    /* Check a document against the fingerprints already attached to a figure (so a reviewer can confirm the file they were sent is the one on record). */
    document.addEventListener("change", function (e) {
        var input = e.target;
        if (!input.matches || !input.matches("input[type=file][data-check]")) return;
        var box = input.closest("[data-hashes]"), out = box.querySelector("[data-check-result]"), file = input.files && input.files[0];
        if (!file) return;
        if (!(window.crypto && crypto.subtle)) { out.textContent = "This browser cannot fingerprint files here (it needs https or localhost)."; return; }
        var known = JSON.parse(box.getAttribute("data-hashes") || "[]");
        file.arrayBuffer().then(function (buf) { return crypto.subtle.digest("SHA-256", buf); }).then(function (d) {
            var hex = Array.prototype.map.call(new Uint8Array(d), function (b) { return ("0" + b.toString(16)).slice(-2); }).join("");
            var hit = known.filter(function (k) { return k.sha256 === hex; })[0];
            out.className = hit ? "notice ok" : "notice bad";
            out.textContent = hit ? "Match: this file is identical to '" + hit.description + "' attached on " + hit.when + "."
                                  : "No match: this file differs from every document attached to this figure. Ask the company which version is on record.";
        }).catch(function () { out.textContent = "Could not read that file."; });
    });

    /* Whole-number fields (credits are whole tonnes): say what is expected instead of the browser's generic message. */
    document.addEventListener("invalid", function (e) {
        var t = e.target;
        if (t.matches && t.matches("input[type=number][step='1']") && t.validity.stepMismatch) t.setCustomValidity("Enter a whole number, for example 1 or 2. Credits are whole tonnes and cannot be split.");
    }, true);
    document.addEventListener("input", function (e) { if (e.target.setCustomValidity && e.target.matches("input[type=number]")) e.target.setCustomValidity(""); });

    document.addEventListener("input", function (e) {         /* a pasted hash feeds the hidden field the form posts */
        var t = e.target;
        if (t.matches && t.matches("input[data-mirror]")) { var f = t.form.querySelector("input[name=" + t.getAttribute("data-mirror") + "]"); if (f) f.value = t.value; }
    });
})();
