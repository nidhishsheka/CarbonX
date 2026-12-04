/* Makes every Chart.js chart follow the design tokens (text, grid, font, tooltip), in both themes. Loaded before the charting library:
   when the library assigns window.Chart, the setter below applies the theme before any page script creates a chart. */
(function () {
    var lib;
    function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
    function theme(Chart) {
        var d = Chart.defaults;
        d.font.family = css("--font-ui") || "sans-serif";
        d.font.size = 12;
        d.color = css("--ink-2");
        d.borderColor = css("--rule");
        d.plugins.legend.labels.usePointStyle = true;
        d.plugins.legend.labels.boxWidth = 8;
        d.plugins.tooltip.backgroundColor = css("--ink");
        d.plugins.tooltip.titleColor = css("--surface");
        d.plugins.tooltip.bodyColor = css("--surface");
        d.plugins.tooltip.cornerRadius = 2;
        d.elements.line.borderWidth = 2;
        d.elements.line.tension = d.elements.line.tension || 0;
    }
    window.cxRetheme = function () {                       // called after the theme toggle
        if (!lib) return;
        theme(lib);
        Object.keys(lib.instances || {}).forEach(function (k) { lib.instances[k].update(); });
    };
    Object.defineProperty(window, "Chart", { configurable: true, get: function () { return lib; }, set: function (v) { lib = v; try { theme(v); } catch (e) { /* a chart is better than none */ } } });
})();
