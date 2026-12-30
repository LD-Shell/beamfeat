// MathJax for the pages that typeset an equation, which pymdownx.arithmatex
// marks with the class arithmatex; other pages load nothing. The notebook
// template loads MathJax itself for the notebooks that show math.
if (document.querySelector(".arithmatex")) {
  window.MathJax = {
    tex: {
      inlineMath: [["\\(", "\\)"]],
      displayMath: [["\\[", "\\]"]],
      processEscapes: true,
      processEnvironments: true,
    },
    options: {
      ignoreHtmlClass: ".*|",
      processHtmlClass: "arithmatex",
    },
    // A long equation breaks across lines instead of running off the page.
    output: { displayOverflow: "linebreak" },
  };
  const script = document.createElement("script");
  script.src = "https://cdn.jsdelivr.net/npm/mathjax@4.1.3/tex-mml-chtml.js";
  script.async = true;
  document.head.appendChild(script);
}
