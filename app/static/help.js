/* Field and heading help. Hover or focus a label or heading, or press its (i) button, to see what it means and what to enter.
   Copy lives here, in one place, so every page explains a term the same way. Entries are [pattern, text]; the first match wins. */
(function () {
    "use strict";
    var FIELDS = [
        [/^establishment name/, "The legal or trading name of the plant, mill or site. Credits and emissions are recorded against it."],
        [/^establishment type|^sector/, "The industry the site belongs to, for example steel or cement. It selects the emission factors and peer group."],
        [/^establishment$|^seller$/, "The company site this entry is for. You can only choose ones you act for."],
        [/^location/, "Town or district where the site operates."],
        [/^baseline emission/, "Total emissions in kg CO2e for the baseline year. Your allowance and credits are measured against it. Enter the figure from your last annual inventory."],
        [/^baseline year/, "The reference year the baseline figure belongs to, for example 2022."],
        [/^emission source/, "What was burned or consumed, such as grid electricity or diesel. Each source has its own emission factor."],
        [/^quantity$/, "How much was used, in the unit of the chosen source (for example kWh of electricity or litres of diesel). Numbers only."],
        [/^period$/, "The year the activity happened in, for example 2026."],
        [/^period \(yyyy-mm\)/, "The calendar month this record covers, written year-month, for example 2026-03."],
        [/^capacity/, "The most the plant can produce in a month, in tonnes."],
        [/^commissioned/, "The year the plant started operating. Used to estimate equipment age."],
        [/^fuel$/, "The main fuel the plant burns for heat."],
        [/^fuel \(gj\)/, "Energy from fuel used this month, in gigajoules (GJ). Take it from fuel invoices or meter readings."],
        [/^grid factor/, "kg of CO2e released per kWh of grid electricity. Use your grid operator's published figure; leave the default if you don't have one."],
        [/^management score/, "How well the site is run on energy efficiency, from 0 (poor) to 1 (excellent). An honest estimate is fine."],
        [/^automation/, "How automated the process is, from 0 (manual) to 1 (fully automated)."],
        [/^production/, "Tonnes of product made. Use the same unit as the capacity."],
        [/^planned production/, "What you intended to make this month, in tonnes. Leave blank if there was no plan."],
        [/^operating hours/, "Hours the plant actually ran in the month."],
        [/^electricity \(kwh\)/, "Electricity bought or generated and used, in kilowatt-hours. Take it from the electricity bill."],
        [/^renewable (electricity )?share/, "The fraction of that electricity from renewables, from 0 (none) to 1 (all)."],
        [/^raw material/, "Tonnes of raw material that went into production."],
        [/^waste/, "Tonnes of waste produced."],
        [/^avg temperature|^average temperature/, "Average outdoor temperature for the period, in degrees Celsius."],
        [/^equipment age/, "Average age of the main equipment, in years."],
        [/^planned maintenance/, "Tick if the plant was deliberately shut down for maintenance. It stops the low output being treated as an anomaly."],
        [/efficiency gain|process-emission saving|renewable electricity share/, "A what-if lever: the percentage by which you expect to improve. Leave at 0 to see business as usual."],
        [/^credits to sell|^credits$|^quantity \(whole tonnes\)/, "Whole tonnes of CO2e only: 1 credit = 1 tonne, and credits cannot be split into fractions. Enter 1, 2, 3 and so on."],
        [/^price per credit/, "The price you ask for each credit, in rupees."],
        [/^start price/, "The price at which the auction opens. It must be higher than the reserve."],
        [/^reserve/, "The lowest price you will accept. The price stops falling here, and if nobody buys by the end the credits come back to you."],
        [/^hours$|^days to deadline/, "How long the offer stays open. When time runs out the unsold credits return to the seller."],
        [/^side$/, "Buy if you want to purchase credits, sell if you want to sell them."],
        [/^risk aversion/, "How much you dislike a bad outcome compared with the average one. 0 means only the average matters; higher numbers favour safer timing."],
        [/^vintage/, "The year the emission reduction was achieved. It is part of the credit's serial number."],
        [/^beneficiary/, "Who the retirement is on behalf of, for example your company name and reporting year. It is shown on the public record."],
        [/^reason/, "Why you are retiring the credits, for example the emissions you are offsetting."],
        [/^year$/, "The calendar year to look at."],
        [/^what it is/, "A short description of the document, such as \"March electricity invoice\"."],
        [/^document$/, "Choose the file. It is fingerprinted in your browser and never uploaded; only the fingerprint is stored."],
        [/^sha-256/, "A 64-character fingerprint of the file. Paste one if you already have it. Anyone with the same file can reproduce it."],
        [/^note/, "Your reasoning, kept with the decision. Required when rejecting a figure or approving an unusually high one."],
        [/^ledger block number/, "The position of a trade block in the ledger, for example 12. You get a proof that this block is included in what was pinned to the chain."],
        [/^from$|^to$/, "Start and end dates of the report, written year-month-day."],
        [/^your question/, "Ask in plain words, up to 500 characters. The agent only reads your data; it cannot change anything."],
        [/^compare with/, "The group your figures are compared against."],
        [/^reduction target/, "The percentage cut in emissions you want to reach."],
        [/^planning years|^yearly budget/, "The planning horizon, or the money you can spend each year, used to choose the best upgrades."],
        [/^method shown/, "Which calculation the chart displays."],
        [/^name$/, "A label to recognise this key by, for example \"Reporting script\"."],
        [/^scopes/, "What this key is allowed to do. Give it only what it needs."],
        [/^requests per minute/, "The most calls this key may make in a minute."],
        [/^expires after/, "Number of days before the key stops working. Leave empty for no expiry."],
        [/^username/, "Your sign-in name. It cannot be changed later."],
        [/password/, "At least 8 characters. Use something you don't use elsewhere."]
    ];
    var HEADINGS = [
        [/^reference price/, "A suggested price per credit taken from recent trades. It is advice only; you set your own price."],
        [/^ai market forecast/, "A statistical forecast of the next price. It is shown only when it beats a simple baseline in testing."],
        [/^likely range/, "The span in which the next trade price is expected to fall most of the time."],
        [/^your risk score/, "A score out of 100 built from visible rules: how close you are to your limit, trend, volatility, coverage and behaviour. Higher means more to look at, not wrongdoing."],
        [/^dutch auction/, "The price starts high and falls steadily until a buyer accepts it or the reserve is reached. The first buyer to accept pays the price at that moment."],
        [/^review queue/, "Every emission figure, with whether it has evidence and has been reviewed. Only reviewed figures can back issued credits."],
        [/^evidence/, "Documents that back a figure. Only their fingerprints are kept, so a document can be proved genuine later."],
        [/^retire credits/, "Retiring permanently takes credits out of circulation to claim the reduction. A retired credit can never be sold or used again."]
    ];
    var tipEl, current;
    function norm(t) { return (t || "").replace(/\s+/g, " ").trim().toLowerCase(); }
    function lookup(list, text) { for (var i = 0; i < list.length; i++) if (list[i][0].test(text)) return list[i][1]; return null; }
    function ensure() {
        if (tipEl) return tipEl;
        tipEl = document.createElement("div"); tipEl.id = "help-tip"; tipEl.setAttribute("role", "tooltip"); tipEl.hidden = true;
        document.body.appendChild(tipEl); return tipEl;
    }
    function show(anchor, text) {
        var t = ensure(); t.textContent = text; t.hidden = false; current = anchor;
        var r = anchor.getBoundingClientRect(), w = Math.min(320, window.innerWidth - 16);
        t.style.maxWidth = w + "px";
        var left = Math.max(8, Math.min(r.left + window.scrollX, window.scrollX + window.innerWidth - w - 8));
        t.style.left = left + "px"; t.style.top = (r.bottom + window.scrollY + 6) + "px";
        anchor.setAttribute("aria-describedby", "help-tip");
    }
    function hide() { if (tipEl) tipEl.hidden = true; if (current) current.removeAttribute("aria-describedby"); current = null; }
    function attach(el, text) {
        if (el.getAttribute("data-help-done")) return;
        el.setAttribute("data-help-done", "1");
        var b = document.createElement("button");
        b.type = "button"; b.className = "tip"; b.textContent = "i";
        b.setAttribute("aria-label", "What is " + (el.textContent || "this").replace(/\s+/g, " ").trim() + "?");
        el.appendChild(document.createTextNode(" ")); el.appendChild(b);
        function on() { show(b, text); }
        b.addEventListener("click", function (e) { e.preventDefault(); e.stopPropagation(); (current === b && !tipEl.hidden) ? hide() : on(); });
        b.addEventListener("focus", on); b.addEventListener("blur", hide);
        el.addEventListener("mouseenter", on); el.addEventListener("mouseleave", hide);
        var f = el.control || (el.htmlFor && document.getElementById(el.htmlFor));
        if (f && !f.title) f.title = text;
    }
    function init() {
        var labels = document.querySelectorAll("label");
        for (var i = 0; i < labels.length; i++) {
            var l = labels[i]; if (l.classList.contains("visually-hidden") || l.querySelector("input[type=checkbox]") && !l.textContent.trim()) continue;
            var txt = lookup(FIELDS, norm(l.textContent)); if (txt) attach(l, txt);
        }
        var hs = document.querySelectorAll("main h2, main h3, .data-card h2, .sheet h2");
        for (var j = 0; j < hs.length; j++) { var h = hs[j], tx = lookup(HEADINGS, norm(h.textContent)); if (tx) attach(h, tx); }
        document.addEventListener("keydown", function (e) { if (e.key === "Escape") hide(); });
        document.addEventListener("click", function (e) { if (!e.target.closest || !e.target.closest(".tip")) hide(); });
        window.addEventListener("scroll", hide, { passive: true });
    }
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
