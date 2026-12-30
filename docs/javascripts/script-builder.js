/*
 * Build your script: the answers on the page write a beamfeat script.
 *
 * The wording, the parameter list and beamfeat's defaults arrive in the page
 * as JSON (#script-builder-data). Everything before "The page" is free of
 * the DOM, so the tests run the same code under Node.
 */
(function () {
  "use strict";

  /* ------------------------------------------------------------ the options */

  const LEVELS = ["beginner", "advanced"];
  const TASKS = ["regression", "classification", "features", "screen"];
  const KINDS = ["number", "class"];
  const DATA = ["csv", "excel", "dataframe", "numpy"];
  const PRIORITIES = {
    model: ["prediction", "short", "tested", "equation", "both"],
    screen: ["terms", "columns"],
  };
  // The nearest choice when the task changes between fitting and screening.
  const PRIORITY_SWAP = {
    prediction: "terms", short: "terms", tested: "columns", equation: "columns", both: "columns",
    terms: "prediction", columns: "tested",
  };
  const OUTPUTS = {
    regression: ["heldout", "sizes", "latex", "sympy", "stability", "save"],
    classification: ["heldout", "sizes", "latex", "sympy", "stability", "save"],
    features: ["heldout", "sizes", "latex", "sympy", "table", "stability", "save"],
    screen: [],
  };
  const CLASSES = {
    regression: "BeamFeatRegressor",
    classification: "BeamFeatClassifier",
    features: "BeamFeatTransformer",
  };
  const SCREEN_PARAMETERS = ["q", "correction", "test", "random_state"];
  const TEXT_FIELDS = ["file", "target", "equation", "angles", "units", "time"];
  const LINE = 79;

  function hasOptions(state) {
    if (state.task === "screen") return ["missing", "ordered"];
    if (state.data === "numpy") return ["missing", "angles", "units", "tall", "ordered"];
    return ["missing", "categorical", "angles", "units", "tall", "ordered"];
  }

  function targetKind(state) {
    if (state.task === "classification") return "class";
    if (state.task === "features") return state.target_kind;
    return "number";
  }

  // The example a text field starts from, which depends on the kind of data.
  function example(field, dataKind, data) {
    const examples = data.examples;
    const numpy = dataKind === "numpy";
    switch (field) {
      case "file": return dataKind === "excel" ? examples.excel : examples.csv;
      case "target": return examples.target;
      case "equation": return numpy ? examples.equation_numpy : examples.equation;
      case "angles": return numpy ? examples.angles_numpy : examples.angles;
      case "units": return numpy ? examples.units_numpy : examples.units;
      case "time": return examples.time;
    }
    return "";
  }

  function initialState(data) {
    const state = {
      level: "beginner",
      task: "regression",
      target_kind: "number",
      data: "csv",
      priority: "prediction",
      has: [],
      outputs: ["heldout"],
      params: {},
    };
    for (const field of TEXT_FIELDS) state[field] = example(field, state.data, data);
    return state;
  }

  // The parameters a task offers, in the order of the wording file.
  function parameters(state, data) {
    if (state.task === "screen") return SCREEN_PARAMETERS.slice();
    const own = data.defaults[state.task];
    const classTarget = targetKind(state) === "class";
    return Object.keys(data.parameters).filter((name) =>
      name in own && !(data.parameters[name].number_only && classTarget));
  }

  function choices(name, state, data) {
    const control = data.parameters[name].control;
    const hidden = targetKind(state) === "class" ? [...(control.number_only || [])] : [];
    // Whole-equation testing needs a forward step.
    if (name === "parsimony" && state.priority === "equation") hidden.push(null);
    return control.choices.filter((choice) => !hidden.includes(choice));
  }

  function blankValue(control) {
    return control.blank === undefined ? null : control.blank;
  }

  function accepts(name, value, state, data) {
    const control = data.parameters[name].control;
    switch (control.type) {
      case "bool":
        return typeof value === "boolean";
      case "choice":
        return choices(name, state, data).includes(value);
      case "set":
        return Array.isArray(value)
          && value.every((item) => control.choices.includes(item))
          && new Set(value).size === value.length;
      case "int":
      case "float":
        if (value === blankValue(control)) return Boolean(control.optional);
        if (typeof value !== "number" || !Number.isFinite(value)) return false;
        if (control.type === "int" && !Number.isInteger(value)) return false;
        if (value < control.min || value > control.max) return false;
        return !(control.not || []).includes(value);
    }
    return false;
  }

  function same(a, b) {
    if (Array.isArray(a) && Array.isArray(b)) {
      return a.length === b.length && a.every((item) => b.includes(item));
    }
    return a === b;
  }

  function only(values, allowed) {
    const list = Array.isArray(values) ? values : [];
    return allowed.filter((value) => list.includes(value));
  }

  function normalise(input, data) {
    const given = input || {};
    const state = Object.assign(initialState(data), given);
    const pick = (value, allowed) => (allowed.includes(value) ? value : allowed[0]);
    state.level = pick(state.level, LEVELS);
    state.task = pick(state.task, TASKS);
    state.target_kind = pick(state.target_kind, KINDS);
    state.data = pick(state.data, DATA);
    const group = state.task === "screen" ? "screen" : "model";
    if (!PRIORITIES[group].includes(state.priority)) {
      const swapped = PRIORITY_SWAP[state.priority];
      state.priority = PRIORITIES[group].includes(swapped) ? swapped : PRIORITIES[group][0];
    }
    // input_test="equation" is for regression only.
    if (state.priority === "equation" && state.task !== "regression") state.priority = "tested";
    for (const field of TEXT_FIELDS) {
      if (typeof given[field] !== "string") state[field] = example(field, state.data, data);
    }
    state.has = only(state.has, hasOptions(state));
    state.outputs = only(state.outputs, OUTPUTS[state.task]);
    const params = {};
    for (const [name, value] of Object.entries(state.params || {})) {
      if (data.parameters[name] && accepts(name, value, state, data)) params[name] = value;
    }
    state.params = params;
    return state;
  }

  /* ---------------------------------------------------- reading the fields */

  function parseUnits(text) {
    const pairs = [];
    for (const line of String(text).split("\n")) {
      const match = line.match(/^\s*([^,:=]+?)\s*[,:=]\s*(\S.*?)\s*$/);
      if (match) pairs.push([match[1], match[2]]);
    }
    return pairs;
  }

  function parseAngles(text, numpy) {
    const items = String(text).split(",").map((item) => item.trim()).filter(Boolean);
    return numpy ? items.filter((item) => /^\d+$/.test(item)).map(Number) : items;
  }

  function field(state, name, data) {
    const value = state[name].trim();
    return value || example(name, state.data, data);
  }

  // The column that orders rows recorded over time: none when it is left
  // empty, and none for arrays, whose rows are taken as already in order.
  function timeColumn(state) {
    return state.has.includes("ordered") && state.data !== "numpy" ? state.time.trim() : "";
  }

  /* -------------------------------------------- the options a script sets */

  // A parameter set under a question: the value typed in, or the suggested one.
  function linked(name, state, data) {
    const value = state.params[name];
    if (state.level === "advanced" && value !== undefined && accepts(name, value, state, data)) {
      return value;
    }
    return data.parameters[name].control.suggest;
  }

  // The [name, value] pairs that differ from beamfeat's defaults, in the
  // order of the constructor's signature.
  function settings(state, data) {
    const own = data.defaults[state.task];
    const chosen = {};
    const has = (option) => state.has.includes(option);
    if (state.task === "screen") {
      if (state.priority === "columns") chosen.input_test = true;
    } else {
      if (state.priority === "short" || state.priority === "both") {
        chosen.parsimony_alpha = linked("parsimony_alpha", state, data);
      }
      if (state.priority === "tested" || state.priority === "both") chosen.input_test = true;
      if (state.priority === "equation") chosen.input_test = "equation";
      if (has("units")) {
        const units = parseUnits(state.units);
        if (units.length) chosen.units = { dict: units };
      }
      if (has("angles")) {
        const angles = parseAngles(state.angles, state.data === "numpy");
        if (angles.length) chosen.angle_columns = { list: angles };
      }
      if (has("tall")) chosen.max_search_rows = linked("max_search_rows", state, data);
      if (state.task === "features" && targetKind(state) === "class") {
        chosen.problem_type = "classification";
      }
    }
    if (state.level === "advanced") {
      for (const name of parameters(state, data)) {
        if (data.parameters[name].with) continue;
        const value = state.params[name];
        if (value !== undefined && accepts(name, value, state, data)) chosen[name] = value;
      }
    }
    return Object.keys(own)
      .filter((name) => name in chosen && !same(chosen[name], own[name]))
      .map((name) => {
        const value = chosen[name];
        if (Array.isArray(value)) return [name, { tuple: ordered(value, own[name], name, data) }];
        return [name, value];
      });
  }

  // A set of operators in the default's order, then the others in the page's.
  function ordered(value, fallback, name, data) {
    const order = (fallback || []).concat(data.parameters[name].control.choices);
    return order.filter((item, index) => value.includes(item) && order.indexOf(item) === index);
  }

  /* -------------------------------------------------------- writing Python */

  function py(text) {
    return '"' + String(text)
      .replace(/\\/g, "\\\\")
      .replace(/"/g, '\\"')
      .replace(/\n/g, "\\n")
      .replace(/\r/g, "\\r")
      .replace(/\t/g, "\\t") + '"';
  }

  function number(value) {
    if (Number.isInteger(value) && Math.abs(value) >= 10000) {
      return String(value).replace(/\B(?=(\d{3})+(?!\d))/g, "_");
    }
    return String(value);
  }

  // A value as a node of the formatter below.
  function node(value) {
    if (value && typeof value === "object" && !Array.isArray(value)) {
      if (value.dict) {
        return { open: "{", close: "}", items: value.dict.map(([key, item]) => [py(key) + ": ", node(item)]) };
      }
      if (value.list) return { open: "[", close: "]", items: value.list.map((item) => ["", node(item)]) };
      if (value.tuple) {
        return { open: "(", close: ")", items: value.tuple.map((item) => ["", node(item)]), tuple: true };
      }
      return value;
    }
    if (value === null) return { code: "None" };
    if (value === true) return { code: "True" };
    if (value === false) return { code: "False" };
    if (typeof value === "number") return { code: number(value) };
    return { code: py(value) };
  }

  const code = (text) => ({ code: text });

  function call(name, args, kwargs, after) {
    const items = (args || []).map((arg) => ["", arg]);
    for (const [key, value] of kwargs || []) items.push([key + "=", node(value)]);
    return { open: name + "(", close: ")", items, after: after || "" };
  }

  function noted(item, note) {
    return Object.assign({}, item, { note });
  }

  function inline(item) {
    if (item.code !== undefined) return item.code;
    const inner = item.items.map(([prefix, child]) => prefix + inline(child)).join(", ");
    const comma = item.tuple && item.items.length === 1 ? "," : "";
    return item.open + inner + comma + item.close + (item.after || "");
  }

  function hasNote(item) {
    return Boolean(item.items) && item.items.some(([, child]) => child.note || hasNote(child));
  }

  // Black's layout, at PEP 8's line length: one line if it fits; else, for a
  // call, the arguments on one indented line; else one item per line, each
  // with a trailing comma. A list, tuple or dict of several items that does
  // not fit goes straight to one item per line, as Black does. `tail` counts
  // what follows the item's last line, such as that comma, which the line
  // must leave room for.
  function render(prefix, item, indent, tail = 0) {
    const pad = " ".repeat(indent);
    const flat = pad + prefix + inline(item);
    if (item.code !== undefined || !item.items.length || (!hasNote(item) && flat.length + tail <= LINE)) {
      return [flat];
    }
    const close = pad + item.close + (item.after || "");
    const literal = ["(", "[", "{"].includes(item.open) && item.items.length > 1;
    if (!hasNote(item) && !literal) {
      const inner = " ".repeat(indent + 4)
        + item.items.map(([key, child]) => key + inline(child)).join(", ");
      if (inner.length <= LINE) return [pad + prefix + item.open, inner, close];
    }
    const lines = [pad + prefix + item.open];
    for (const [key, child] of item.items) {
      const part = render(key, child, indent + 4, 1);
      part[part.length - 1] += ",";
      if (child.note) part[part.length - 1] += "  # " + child.note;
      lines.push(...part);
    }
    lines.push(close);
    return lines;
  }

  function Imports() {
    this.plain = new Set();
    this.from = {};
  }

  Imports.prototype.module = function (name) {
    this.plain.add(name);
  };

  Imports.prototype.names = function (module, ...names) {
    this.from[module] = this.from[module] || new Set();
    for (const name of names) this.from[module].add(name);
  };

  const ALIASES = { numpy: "np", pandas: "pd" };

  // isort's order: plain imports, then from-imports; classes before functions.
  function sortNames(names) {
    const isClass = (name) => (/^[A-Z]/.test(name) ? 0 : 1);
    return names.sort((a, b) => isClass(a) - isClass(b) || (a < b ? -1 : a > b ? 1 : 0));
  }

  Imports.prototype.lines = function () {
    const lines = [...this.plain].sort()
      .map((name) => "import " + name + (ALIASES[name] ? " as " + ALIASES[name] : ""));
    for (const module of Object.keys(this.from).filter((name) => name !== "beamfeat").sort()) {
      lines.push("from " + module + " import " + sortNames([...this.from[module]]).join(", "));
    }
    if (this.from.beamfeat) {
      if (lines.length) lines.push("");
      lines.push("from beamfeat import " + sortNames([...this.from.beamfeat]).join(", "));
    }
    return lines;
  };

  /* ------------------------------------------------------------ the script */

  function generate(input, data) {
    const state = normalise(input, data);
    const imports = new Imports();
    const has = (option) => state.has.includes(option);
    const wants = (output) => state.outputs.includes(output);
    const numpy = state.data === "numpy";
    const screen = state.task === "screen";
    const target = field(state, "target", data);
    const ordered = has("ordered");
    const time = timeColumn(state);
    const blocks = [];

    // The data.
    const load = [];
    if (state.data === "csv" || state.data === "excel") {
      imports.module("pandas");
      const reader = state.data === "csv" ? "read_csv" : "read_excel";
      const kwargs = time ? [["parse_dates", { list: [time] }]] : [];
      load.push(...render("data = ", call("pd." + reader, [node(field(state, "file", data))], kwargs), 0));
    } else if (state.data === "dataframe") {
      load.push("data = ...  # your DataFrame, with the target in column " + py(target));
    }
    if (time) load.push("data = data.sort_values(" + py(time) + ")");
    if (numpy) {
      load.push("X = ...  # your inputs: one row per sample, one column per input");
      load.push("y = ...  # your target: one value per row");
      if (screen && has("missing")) {
        imports.module("numpy");
        load.push("rows = ~(np.isnan(X).any(axis=1) | np.isnan(y))", "X, y = X[rows], y[rows]");
      }
    } else {
      if (has("missing")) {
        load.push(screen ? "data = data.dropna()" : "data = data.dropna(subset=[" + py(target) + "])");
      }
      const dropped = time ? { list: [target, time] } : target;
      load.push(...render("X = ", call("data.drop", [], [["columns", dropped]]), 0));
      load.push("y = data[" + py(target) + "]");
    }
    blocks.push(load);

    if (screen) {
      imports.names("sklearn.model_selection", "train_test_split");
      imports.names("beamfeat", "screen_equation");
      const half = [["test_size", code("0.5")], ordered ? ["shuffle", code("False")] : ["random_state", code("0")]];
      blocks.push([
        ordered
          ? "# Fit the other tool on X_search, y_search (the earlier half) only."
          : "# Fit the other tool on X_search, y_search only; the screen needs unseen rows.",
        ...render("X_search, X_held, y_search, y_held = ", call("train_test_split",
          [code("X"), code("y")], half), 0),
      ]);
      blocks.push([
        "reported = " + py(field(state, "equation", data)),
        ...render("found = ", call("screen_equation",
          [code("reported"), code("X_held"), code("y_held")], settings(state, data)), 0),
        "print(found.summary())",
        ...(ordered ? noGuarantee("The screen's test assumes", "its FDR guarantee") : []),
      ]);
      return finish(state, data, imports, blocks);
    }

    const classTarget = targetKind(state) === "class";
    const heldout = wants("heldout");
    if (heldout) {
      imports.names("sklearn.model_selection", "train_test_split");
      const kwargs = [["test_size", code("0.25")]];
      if (ordered) {
        kwargs.push(["shuffle", code("False")]);
        load.push("# The latest 25% of rows are held out, to score the model on later data.");
      } else {
        if (classTarget) kwargs.push(["stratify", code("y")]);
        kwargs.push(["random_state", code("0")]);
      }
      load.push(...render("X_train, X_test, y_train, y_test = ",
        call("train_test_split", [code("X"), code("y")], kwargs), 0));
    }

    // Missing values and categories: filled in and encoded before the fit.
    const prepare = [];
    if (has("categorical")) {
      imports.names("sklearn.compose", "make_column_selector", "make_column_transformer");
      imports.names("sklearn.preprocessing", "OneHotEncoder");
      const parts = [];
      if (has("missing")) {
        imports.names("sklearn.impute", "SimpleImputer");
        prepare.push('numbers = make_column_selector(dtype_include="number")');
        parts.push({ open: "(", close: ")", items: [["", code('SimpleImputer(strategy="median")')], ["", code("numbers")]] });
      }
      prepare.push('categories = make_column_selector(dtype_exclude="number")');
      parts.push({ open: "(", close: ")", items: [
        ["", code('OneHotEncoder(handle_unknown="ignore", sparse_output=False)')], ["", code("categories")],
      ] });
      const kwargs = has("missing") ? [] : [["remainder", "passthrough"]];
      kwargs.push(["verbose_feature_names_out", false]);
      prepare.push(...render("prepare = ", call("make_column_transformer", parts, kwargs,
        '.set_output(transform="pandas")'), 0));
    } else if (has("missing")) {
      imports.names("sklearn.impute", "SimpleImputer");
      prepare.push('prepare = SimpleImputer(strategy="median")'
        + (numpy ? "" : '.set_output(transform="pandas")'));
    }
    if (prepare.length) blocks.push(prepare);

    const fitX = heldout ? "X_train" : "X";
    const fitY = heldout ? "y_train" : "y";
    const estimator = call(CLASSES[state.task], [], settings(state, data));
    imports.names("beamfeat", CLASSES[state.task]);
    const fit = [];
    let whole;  // what is fitted, scored and saved
    let model;  // the fitted beamfeat estimator
    let seen;   // X as the beamfeat estimator sees it
    if (state.task === "features") {
      imports.names("sklearn.pipeline", "make_pipeline", "make_union");
      imports.names("sklearn.impute", "SimpleImputer");
      imports.names("sklearn.preprocessing", "StandardScaler");
      const steps = prepare.length ? [code("prepare")] : [];
      steps.push(call("make_union", [code('"passthrough"'), estimator]));
      steps.push(noted(code('SimpleImputer(strategy="median")'), "rows outside a formula's domain"));
      steps.push(code("StandardScaler()"));
      if (classTarget) {
        imports.names("sklearn.linear_model", "LogisticRegression");
        steps.push(code("LogisticRegression(max_iter=1000)"));
      } else {
        imports.names("sklearn.linear_model", "RidgeCV");
        steps.push(code("RidgeCV()"));
      }
      fit.push(...render("model = ", call("make_pipeline", steps), 0));
      fit.push("model.fit(" + fitX + ", " + fitY + ")");
      fit.push("features = model[" + (prepare.length ? 1 : 0) + '].named_transformers["beamfeattransformer"]');
      whole = "model";
      model = "features";
      seen = prepare.length ? "model[0].transform(X)" : "X";
    } else if (prepare.length) {
      imports.names("sklearn.pipeline", "make_pipeline");
      fit.push(...render("pipeline = ", call("make_pipeline", [code("prepare"), estimator]), 0));
      fit.push("pipeline.fit(" + fitX + ", " + fitY + ")");
      fit.push("model = pipeline[-1]");
      whole = "pipeline";
      model = "model";
      seen = "pipeline[0].transform(X)";
    } else {
      fit.push(...render("model = ", estimator, 0));
      fit.push("model.fit(" + fitX + ", " + fitY + ")");
      whole = model = "model";
      seen = "X";
    }
    blocks.push(fit);

    const results = [
      state.task === "features" ? "print(features.formulas())" : "print(" + model + ".equation())",
    ];
    if (ordered) {
      results.push(...noGuarantee("beamfeat's tests assume", "the FDR guarantee"));
    } else {
      results.push(
        "if " + model + ".fdr_controlled_:",
        '    print("The FDR guarantee covers the", ' + model + ".fdr_scope_)",
        "else:",
        '    print("No FDR guarantee: see the warning above")',
      );
    }
    if (heldout) {
      results.push("print(" + py("Held-out " + (classTarget ? "accuracy:" : "R^2:"))
        + ", round(" + whole + ".score(X_test, y_test), 3))");
    }
    blocks.push(results);

    const more = [];
    if (wants("sizes")) more.push("print(" + model + ".equations())");
    if (wants("latex")) {
      more.push("print(" + model + "." + (state.task === "features" ? "latex_formulas" : "latex") + "())");
    }
    if (wants("sympy")) more.push("print(" + model + ".to_sympy())");
    if (more.length) blocks.push(more);
    if (wants("table")) {
      imports.module("pandas");
      blocks.push([
        ...render("table = ", call("pd.DataFrame", [code("features.transform(" + seen + ")")],
          [["columns", code("features.get_feature_names_out()")]]), 0),
        "print(table.head())",
      ]);
    }
    if (wants("stability")) {
      imports.names("beamfeat", "stability_report");
      if (ordered) imports.names("sklearn.model_selection", "TimeSeriesSplit");
      blocks.push([
        ...(ordered ? ["# Each split fits on earlier rows and scores on the rows that follow them."] : []),
        ...render("report = ", call("stability_report", [code(model), code(seen), code("y")],
          ordered ? [["cv", code("TimeSeriesSplit(n_splits=5)")]] : []), 0),
        "print(report)",
      ]);
    }
    if (wants("save")) {
      imports.module("joblib");
      blocks.push(["joblib.dump(" + whole + ', "model.joblib")  # joblib.load reads it back']);
    }
    return finish(state, data, imports, blocks);
  }

  // What the script says about the guarantee when the rows are in time order.
  function noGuarantee(tests, guarantee) {
    return [
      "# " + tests + " independent rows; rows close in time usually",
      "# move together, so " + guarantee + " does not apply here.",
      'print("No FDR guarantee: the rows are in time order")',
    ];
  }

  function finish(state, data, imports, blocks) {
    const lines = ["# Written for beamfeat " + data.version + ".", ""].concat(imports.lines());
    for (const block of blocks) lines.push("", ...block);
    return {
      state,
      script: lines.join("\n") + "\n",
      install: install(state, imports),
      shape: shape(state, data),
    };
  }

  function install(state, imports) {
    const units = state.task !== "screen" && state.has.includes("units") && parseUnits(state.units).length > 0;
    const sympy = state.task === "screen" || state.outputs.includes("latex") || state.outputs.includes("sympy");
    const pandas = imports.plain.has("pandas") || state.data === "dataframe";
    const excel = state.data === "excel";
    const extras = [];
    if (units) extras.push("units");
    if (sympy) extras.push("display");
    const others = [];
    if (pandas) others.push("pandas");
    if (excel) others.push("openpyxl");
    const conda = ["beamfeat"];
    if (units) conda.push("pint");
    if (sympy) conda.push("sympy");
    return {
      pip: ["pip install", extras.length ? '"beamfeat[' + extras.join(",") + ']"' : "beamfeat"]
        .concat(others).join(" "),
      conda: ["conda install -c conda-forge"].concat(conda, others).join(" "),
    };
  }

  /* -------------------------------------------- how the data should look */

  const SAMPLE = [["1.20", "2.75", "0.90"], ["0.35", "0.80", "0.55"], ["4.0", "2.5", "7.0"]];
  const SAMPLE_ANGLE = ["0.52", "1.31", "2.09"];
  const SAMPLE_CATEGORY = ["steel", "glass", "steel"];
  const SAMPLE_NUMBER = ["6.9", "7.2", "3.5"];
  const SAMPLE_CLASS = ["yes", "no", "yes"];
  const SAMPLE_TIME = ["2026-01-05", "2026-01-06", "2026-01-07"];

  function shape(state, data) {
    const words = data.shape;
    const has = (option) => state.has.includes(option);
    const numpy = state.data === "numpy";
    const screen = state.task === "screen";
    const target = field(state, "target", data);
    const time = timeColumn(state);
    const fill = (text) => text.replace("{target}", target).replace("{time}", time);

    let inputs = numpy ? ["x0", "x1", "x2"] : data.examples.inputs.slice();
    if (!numpy && !screen && has("units")) {
      const named = parseUnits(state.units).map(([name]) => name);
      if (named.length) inputs = named;
    }
    const columns = inputs.map((name, index) => ({ name, values: SAMPLE[index % SAMPLE.length] }));
    if (!screen && has("angles") && !numpy) {
      for (const name of parseAngles(state.angles, false)) {
        if (!inputs.includes(name)) columns.push({ name, values: SAMPLE_ANGLE });
      }
    }
    if (!screen && has("categorical")) {
      columns.push({ name: data.examples.category, values: SAMPLE_CATEGORY });
    }
    const classTarget = targetKind(state) === "class";
    columns.push({ name: numpy ? "y" : target, values: classTarget ? SAMPLE_CLASS : SAMPLE_NUMBER, target: true });
    if (time) columns.unshift({ name: time, values: SAMPLE_TIME });
    const missing = has("missing");
    const empty = state.data === "csv" || state.data === "excel" ? "" : "NaN";
    const gap = time ? 1 : 0;  // the column of the example's missing value: the first input
    const rows = [0, 1, 2].map((row) => columns.map((column, index) =>
      missing && row === 1 && index === gap ? empty : column.values[row]));

    const notes = [words[state.data]];
    if (!numpy) {
      notes.push(fill(screen ? words.screened : classTarget ? words.class : words.number));
      notes.push(has("categorical") ? words.inputs_categorical : words.inputs);
    }
    if (missing) {
      if (screen) notes.push(words.missing_screen);
      else if (numpy) notes.push(words.missing_numpy);
      else notes.push(state.data === "dataframe" ? words.missing_frame : words.missing_file);
    }
    if (!screen && has("angles")) notes.push(words.angles);
    if (!screen && has("units")) notes.push(words.units);
    if (has("ordered")) notes.push(time ? fill(words.ordered_time) : words.ordered);
    if (screen) notes.push(words.equation);
    return {
      csv: state.data === "csv",
      head: columns.map((column) => column.name),
      rows,
      notes,
    };
  }

  /* ------------------------------------------------------- the URL's part */

  const QUERY = { task: "task", level: "level", target_kind: "target", data: "data", priority: "priority" };
  const QUERY_TEXT = {
    file: "file", target: "column", equation: "equation", angles: "angles", units: "units", time: "time",
  };

  function encode(value) {
    if (value === null) return "None";
    if (value === true) return "True";
    if (value === false) return "False";
    return Array.isArray(value) ? value.join(",") : String(value);
  }

  function decode(text, control) {
    switch (control.type) {
      case "bool":
        return text === "True" ? true : text === "False" ? false : undefined;
      case "choice":
        return control.choices.find((choice) => encode(choice) === text);
      case "set":
        return text ? text.split(",") : [];
      default:
        if (text === "" || text === "None") return null;
        if (text === control.blank) return control.blank;
        return Number(text);
    }
  }

  function readQuery(search, data) {
    const query = new URLSearchParams(search);
    const state = { params: {} };
    for (const [key, name] of Object.entries(QUERY)) if (query.has(name)) state[key] = query.get(name);
    for (const [key, name] of Object.entries(QUERY_TEXT)) if (query.has(name)) state[key] = query.get(name);
    if (query.has("has")) state.has = query.get("has").split(",");
    if (query.has("out")) state.outputs = query.get("out").split(",");
    for (const [key, text] of query) {
      const name = key.startsWith("p.") ? key.slice(2) : null;
      if (name && Object.prototype.hasOwnProperty.call(data.parameters, name)) {
        const value = decode(text, data.parameters[name].control);
        if (value !== undefined) state.params[name] = value;
      }
    }
    return state;
  }

  function writeQuery(state, data) {
    const query = new URLSearchParams();
    const start = initialState(data);
    for (const [key, name] of Object.entries(QUERY)) {
      if (state[key] !== start[key]) query.set(name, state[key]);
    }
    for (const [key, name] of Object.entries(QUERY_TEXT)) {
      if (state[key] !== example(key, state.data, data)) query.set(name, state[key]);
    }
    if (state.has.length) query.set("has", state.has.join(","));
    if (!same(state.outputs, start.outputs)) query.set("out", state.outputs.join(","));
    if (state.level === "advanced") {
      const own = state.task === "screen" ? data.defaults.screen : data.defaults[state.task];
      for (const [name, value] of Object.entries(state.params)) {
        if (!same(value, own[name])) query.set("p." + name, encode(value));
      }
    }
    return query.toString();
  }

  /* ----------------------------------------------------------- highlighting */

  const KEYWORDS = new Set(["as", "def", "else", "for", "if", "lambda", "return", "while", "with"]);
  const WORD_OPERATORS = new Set(["and", "in", "is", "not", "or"]);
  const CONSTANTS = new Set(["False", "None", "True"]);
  const BUILTINS = new Set(["len", "list", "print", "range", "round", "set", "sorted"]);
  const TOKEN = /(#.*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(\s+)|(\.\.\.|[=+\-*/<>!%~|&^@]+|\.)|([()[\]{},:;])|(.)/g;

  function escapeHtml(text) {
    return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function span(kind, text) {
    return kind ? '<span class="' + kind + '">' + escapeHtml(text) + "</span>" : escapeHtml(text);
  }

  // Pygments' classes for the Python the builder writes, so the theme's
  // code colours apply.
  function highlight(line) {
    const imported = line.match(/^(from)(\s+)([\w.]+)(\s+)(import)(\s+)(.*)$/);
    if (imported) {
      return span("kn", imported[1]) + imported[2] + span("nn", imported[3]) + imported[4]
        + span("kn", imported[5]) + imported[6]
        + imported[7].split(/(,\s*)/).map((part, index) => span(index % 2 ? "p" : "n", part)).join("");
    }
    const plain = line.match(/^(import)(\s+)([\w.]+)(?:(\s+)(as)(\s+)(\w+))?$/);
    if (plain) {
      return span("kn", plain[1]) + plain[2] + span("nn", plain[3])
        + (plain[5] ? plain[4] + span("k", plain[5]) + plain[6] + span("nn", plain[7]) : "");
    }
    let html = "";
    for (const match of line.matchAll(TOKEN)) {
      const [text, comment, string, digits, word, space, operator, punctuation] = match;
      if (comment) html += span("c1", text);
      else if (string) html += span(text[0] === '"' ? "s2" : "s1", text);
      else if (digits) html += span(/[.eE]/.test(text) ? "mf" : "mi", text);
      else if (word) {
        if (KEYWORDS.has(word)) html += span("k", word);
        else if (WORD_OPERATORS.has(word)) html += span("ow", word);
        else if (CONSTANTS.has(word)) html += span("kc", word);
        else if (BUILTINS.has(word)) html += span("nb", word);
        else html += span("n", word);
      } else if (space) html += text;
      else if (operator) html += span("o", text);
      else if (punctuation) html += span("p", text);
      else html += escapeHtml(text);
    }
    return html;
  }

  /* ------------------------------------------------- what a change touched */

  // Compares two versions of the script line by line. `added` lists the lines
  // of `after` that are new or rewritten; `removed` lists where lines were
  // taken out with nothing written in their place, as the index of the line
  // that now follows (after.length at the end). Blank lines count as neither,
  // so spacing that moves between blocks marks nothing.
  function changes(before, after) {
    const width = after.length + 1;
    // shared[i * width + j]: the most lines before[i:] and after[j:] share in order.
    const shared = new Uint16Array((before.length + 1) * width);
    for (let i = before.length - 1; i >= 0; i -= 1) {
      for (let j = after.length - 1; j >= 0; j -= 1) {
        shared[i * width + j] = before[i] === after[j]
          ? shared[(i + 1) * width + j + 1] + 1
          : Math.max(shared[(i + 1) * width + j], shared[i * width + j + 1]);
      }
    }
    const added = [];
    const removed = [];
    let taken = false;
    let written = false;
    const close = (at) => {
      if (taken && !written) removed.push(at);
      taken = false;
      written = false;
    };
    let i = 0;
    let j = 0;
    while (i < before.length || j < after.length) {
      if (i < before.length && j < after.length && before[i] === after[j]) {
        close(j);
        i += 1;
        j += 1;
      } else if (j < after.length && (i === before.length || shared[i * width + j + 1] >= shared[(i + 1) * width + j])) {
        if (after[j].trim()) {
          added.push(j);
          written = true;
        }
        j += 1;
      } else {
        if (before[i].trim()) taken = true;
        i += 1;
      }
    }
    close(after.length);
    return { added, removed };
  }

  const api = {
    generate, normalise, initialState, parameters, choices, settings, hasOptions,
    readQuery, writeQuery, highlight, changes, OUTPUTS, PRIORITIES, TASKS, DATA,
  };

  if (typeof module === "object" && module.exports) {
    module.exports = api;
    return;
  }

  /* --------------------------------------------------------------- the page */

  function element(tag, attributes, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attributes || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "text") node.textContent = value;
      else if (key === "className") node.className = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children || []) if (child) node.append(child);
    return node;
  }

  function builder(mount, data) {
    const base = mount.dataset.base || ".";
    const words = data;
    let state = normalise(readQuery(location.search, data), data);
    let tool = new URLSearchParams(location.search).get("install") === "conda" ? "conda" : "pip";
    let previous = null;
    const shown = [];   // [element, test of the state]
    const texts = [];   // [element, text from the state]
    const syncs = [];   // functions that set a control from the state
    let count = 0;

    const link = (path) => (path ? base.replace(/\/$/, "") + "/" + path : null);
    const id = (name) => "sb-" + name.replace(/[^\w-]/g, "-");
    const when = (node, test) => { shown.push([node, test]); return node; };
    const text = (node, make) => { texts.push([node, make]); return node; };

    function helpButton(label, panel) {
      const button = element("button", {
        type: "button", className: "sb-about", "aria-expanded": "false",
        "aria-controls": panel.id, "aria-label": words.panels.about + ": " + label, text: "?",
      });
      button.addEventListener("click", () => {
        const open = button.getAttribute("aria-expanded") !== "true";
        button.setAttribute("aria-expanded", String(open));
        panel.hidden = !open;
      });
      return button;
    }

    // The help under a control: its sentence, then links to the guide and API.
    function helpPanel(make) {
      const panel = element("div", { className: "sb-help", id: "sb-help-" + (count += 1), hidden: true });
      text(panel, (current) => {
        const help = make(current);
        const parts = [document.createTextNode(help.text + " ")];
        const links = [];
        if (help.link) links.push(element("a", { href: link(help.link), text: words.panels.more }));
        if (help.api) links.push(element("a", { href: link(help.api), text: words.panels.api }));
        links.forEach((anchor, index) => {
          if (index) parts.push(document.createTextNode(" · "));
          parts.push(anchor);
        });
        return parts;
      });
      return panel;
    }

    function taskApi(current) {
      return words.task.options[current.task].api;
    }

    function selectQuestion(key, wording, options, change) {
      const select = element("select", { id: id(key) });
      for (const option of options) {
        select.append(element("option", { value: option, text: wording.options[option].label }));
      }
      select.addEventListener("change", () => change(select.value));
      syncs.push((current) => { select.value = current[key]; });
      const panel = helpPanel((current) => {
        const chosen = wording.options[current[key]];
        return { text: chosen.help, link: chosen.link, api: chosen.api };
      });
      return element("div", { className: "sb-field" }, [
        element("div", { className: "sb-label" }, [
          element("label", { for: select.id, text: wording.label }), helpButton(wording.label, panel),
        ]),
        select,
        panel,
      ]);
    }

    function textField(key, label, attributes, help) {
      const multiline = attributes && attributes.rows;
      const input = element(multiline ? "textarea" : "input", Object.assign({
        id: id(key), spellcheck: "false", autocomplete: "off",
      }, multiline ? {} : { type: "text" }, attributes || {}));
      input.addEventListener("input", () => {
        state[key] = input.value;
        update();
      });
      syncs.push((current) => { if (input.value !== current[key]) input.value = current[key]; });
      const name = text(element("label", { for: input.id }),
        (current) => [typeof label === "function" ? label(current) : label]);
      if (!help) return element("div", { className: "sb-field sb-text" }, [name, input]);
      const panel = helpPanel(() => help);
      return element("div", { className: "sb-field sb-text" }, [
        element("div", { className: "sb-label" }, [name, helpButton(label, panel)]),
        input,
        panel,
      ]);
    }

    function checkList(key, wording, available, extra) {
      const list = element("fieldset", { className: "sb-field sb-checks" }, [
        element("legend", { text: wording.label }),
      ]);
      for (const option of Object.keys(wording.options)) {
        const box = element("input", { type: "checkbox", id: id(key + "-" + option), value: option });
        box.addEventListener("change", () => {
          const chosen = new Set(state[key]);
          if (box.checked) chosen.add(option); else chosen.delete(option);
          state[key] = [...chosen];
          update();
        });
        syncs.push((current) => { box.checked = current[key].includes(option); });
        const label = wording.options[option].label;
        const panel = helpPanel((current) => {
          const chosen = wording.options[option];
          const screen = current.task === "screen";
          const features = current.task === "features";
          const method = features && chosen.method_features ? chosen.method_features : chosen.method;
          let apiLink = chosen.api;
          if (!apiLink && method) apiLink = taskApi(current) + "." + method;
          return {
            text: (screen && chosen.help_screen) || (features && chosen.help_features) || chosen.help,
            link: chosen.link,
            api: apiLink,
          };
        });
        const row = element("div", { className: "sb-check" }, [
          box, element("label", { for: box.id, text: label }), helpButton(label, panel),
        ]);
        list.append(when(element("div", { className: "sb-option" }, [row, panel].concat(
          extra ? extra(option) : [])), (current) => available(current).includes(option)));
      }
      return list;
    }

    function parameterControl(name, current) {
      const spec = data.parameters[name];
      const control = spec.control;
      const inputId = id("p-" + name);
      const fallback = () => {
        const own = state.task === "screen" ? data.defaults.screen : data.defaults[state.task];
        return own[name];
      };
      const value = () => (name in state.params ? state.params[name] : spec.with ? control.suggest : fallback());
      // Controls of options the task does not offer keep their last value.
      const sync = (apply) => syncs.push((now) => { if (current(now)) apply(); });
      const set = (next) => {
        if (next === undefined) delete state.params[name];
        else state.params[name] = next;
        update();
      };
      let input;
      if (control.type === "bool") {
        input = element("input", { type: "checkbox", id: inputId });
        input.addEventListener("change", () => set(input.checked));
        sync(() => { input.checked = Boolean(value()); });
      } else if (control.type === "choice") {
        input = element("select", { id: inputId });
        for (const choice of control.choices) {
          const option = element("option", { value: encode(choice), text: encode(choice) });
          input.append(when(option, (now) => choices(name, now, data).includes(choice)));
        }
        input.addEventListener("change", () => set(decode(input.value, control)));
        sync(() => { input.value = encode(value()); });
      } else if (control.type === "set") {
        input = element("div", { className: "sb-set", role: "group", "aria-labelledby": inputId + "-label" });
        for (const choice of control.choices) {
          const box = element("input", { type: "checkbox", id: inputId + "-" + choice, value: choice });
          box.addEventListener("change", () => {
            const chosen = new Set(value());
            if (box.checked) chosen.add(choice); else chosen.delete(choice);
            set(control.choices.filter((item) => chosen.has(item)));
          });
          sync(() => { box.checked = value().includes(choice); });
          input.append(element("label", { className: "sb-chip" }, [box, document.createTextNode(choice)]));
        }
      } else {
        const blank = blankValue(control);
        input = element("input", {
          type: "number", id: inputId, inputmode: control.type === "int" ? "numeric" : "decimal",
          min: control.min, max: control.max, step: control.type === "int" ? 1 : control.step,
          placeholder: control.optional ? encode(blank) : undefined,
        });
        input.addEventListener("input", () => {
          const raw = input.value.trim();
          const next = raw === "" ? (control.optional ? blank : undefined) : Number(raw);
          const ok = next === undefined || accepts(name, next, state, data);
          input.setAttribute("aria-invalid", String(!ok));
          if (ok) set(next);
        });
        sync(() => {
          if (document.activeElement === input) return;
          const now = value();
          input.value = now === blank || now === null ? "" : String(now);
          input.removeAttribute("aria-invalid");
        });
      }
      const panel = helpPanel((now) => ({ text: spec.help, link: spec.link, api: taskApi(now) }));
      const label = control.type === "set"
        ? element("span", { id: inputId + "-label", className: "sb-name", text: spec.label })
        : element("label", { for: inputId, className: "sb-name", text: spec.label });
      const head = [label, helpButton(spec.label, panel), element("code", { text: name })];
      const row = control.type === "bool"
        ? element("div", { className: "sb-param" }, [element("div", { className: "sb-check" }, [input, ...head]), panel])
        : element("div", { className: "sb-param" }, [element("div", { className: "sb-label" }, head), input, panel]);
      return when(row, current);
    }

    /* The form. */
    const form = element("form", { className: "sb-form", novalidate: true });
    form.addEventListener("submit", (event) => event.preventDefault());

    const level = element("fieldset", { className: "sb-level" }, [
      element("legend", { text: words.level.label }),
    ]);
    const levelRow = element("div", { className: "sb-toggle" });
    for (const option of LEVELS) {
      const radio = element("input", { type: "radio", name: "sb-level", id: id("level-" + option), value: option });
      radio.addEventListener("change", () => { state.level = option; update(); });
      syncs.push((current) => { radio.checked = current.level === option; });
      levelRow.append(radio, element("label", { for: radio.id, text: words.level.options[option].label }));
    }
    level.append(levelRow, text(element("p", { className: "sb-hint" }),
      (current) => [words.level.options[current.level].help]));
    form.append(level);

    form.append(selectQuestion("task", words.task, TASKS, (value) => {
      state.task = value;
      update();
    }));
    form.append(when(selectQuestion("target_kind", words.target_kind, KINDS, (value) => {
      state.target_kind = value;
      update();
    }), (current) => current.task === "features"));

    form.append(selectQuestion("data", words.data, DATA, (value) => {
      for (const name of TEXT_FIELDS) {
        if (state[name] === example(name, state.data, data)) state[name] = example(name, value, data);
      }
      state.data = value;
      update();
    }));
    const files = element("div", { className: "sb-pair" }, [
      when(textField("file", words.data.file), (current) => current.data === "csv" || current.data === "excel"),
      when(textField("target", words.data.target), (current) => current.data !== "numpy"),
    ]);
    form.append(when(files, (current) => current.data !== "numpy"));
    form.append(when(textField("equation", words.equation.label, {},
      { text: words.equation.help, link: words.equation.link }), (current) => current.task === "screen"));

    form.append(checkList("has", words.has, hasOptions, (option) => {
      if (option === "angles") {
        return [when(textField("angles", (current) => (current.data === "numpy"
          ? words.has.options.angles.field_numpy : words.has.options.angles.field)),
        (current) => current.has.includes("angles"))];
      }
      if (option === "units") {
        return [when(textField("units", words.has.options.units.field, { rows: 4 }),
          (current) => current.has.includes("units"))];
      }
      if (option === "tall") {
        return [parameterControl("max_search_rows", (current) => current.level === "advanced"
          && current.has.includes("tall"))];
      }
      if (option === "ordered") {
        return [when(textField("time", words.has.options.ordered.field),
          (current) => current.has.includes("ordered") && current.data !== "numpy")];
      }
      return [];
    }));

    const shapeBox = element("section", { className: "sb-shape", "aria-labelledby": "sb-shape-title" }, [
      element("h2", { id: "sb-shape-title", text: words.shape.label }),
    ]);
    const shapeBody = element("div");
    shapeBox.append(shapeBody);
    form.append(shapeBox);

    form.append(selectQuestion("priority", words.priority, PRIORITIES.model.concat(PRIORITIES.screen),
      (value) => { state.priority = value; update(); }));
    const priorityField = form.lastChild;
    const prioritySelect = priorityField.querySelector("select");
    for (const option of prioritySelect.options) {
      when(option, (current) => PRIORITIES[current.task === "screen" ? "screen" : "model"].includes(option.value)
        && (option.value !== "equation" || current.task === "regression"));
    }
    priorityField.append(parameterControl("parsimony_alpha", (current) => current.level === "advanced"
      && current.task !== "screen" && (current.priority === "short" || current.priority === "both")));

    const outputs = checkList("outputs", words.outputs, (current) => OUTPUTS[current.task]);
    outputs.append(element("p", { className: "sb-hint", text: words.outputs.note }));
    form.append(when(outputs, (current) => current.task !== "screen"));

    const advanced = element("div", { className: "sb-advanced" });
    for (const [group, label] of Object.entries(words.groups)) {
      const names = Object.keys(data.parameters).filter((name) =>
        data.parameters[name].group === group && !data.parameters[name].with);
      if (!names.length) continue;
      const counter = element("span", { className: "sb-count" });
      const details = element("details", { className: "sb-group" }, [
        element("summary", {}, [element("span", { text: label }), counter]),
      ]);
      for (const name of names) {
        details.append(parameterControl(name, (current) => parameters(current, data).includes(name)));
      }
      text(counter, (current) => {
        const set = settings(current, data).filter(([name]) => names.includes(name)).length;
        return set ? [String(set)] : [];
      });
      advanced.append(when(details, (current) => names.some((name) => parameters(current, data).includes(name))));
    }
    form.append(when(advanced, (current) => current.level === "advanced"));

    /* The script and its install line. */
    const copyStatus = element("span", { className: "sb-status", role: "status" });

    function copyButton(getText) {
      const button = element("button", { type: "button", className: "md-button sb-button", text: words.panels.copy });
      button.addEventListener("click", async () => {
        const value = getText();
        try {
          await navigator.clipboard.writeText(value);
        } catch (error) {
          const area = element("textarea", { className: "sb-offscreen", readonly: true });
          area.value = value;
          document.body.append(area);
          area.select();
          document.execCommand("copy");
          area.remove();
        }
        button.textContent = words.panels.copied;
        copyStatus.textContent = words.panels.copied;
        setTimeout(() => {
          button.textContent = words.panels.copy;
          copyStatus.textContent = "";
        }, 1500);
      });
      return button;
    }

    let result = null;
    const installCode = element("code");
    const installTabs = element("div", { className: "sb-toggle sb-toggle--small", role: "radiogroup", "aria-label": words.panels.install });
    for (const option of ["pip", "conda"]) {
      const radio = element("input", { type: "radio", name: "sb-install", id: id("install-" + option), value: option });
      radio.checked = tool === option;
      radio.addEventListener("change", () => { tool = option; update(); });
      installTabs.append(radio, element("label", { for: radio.id, text: option }));
    }
    const installPanel = element("section", { className: "sb-panel", "aria-labelledby": "sb-install-title" }, [
      element("div", { className: "sb-panel__head" }, [
        element("h2", { id: "sb-install-title", text: words.panels.install }),
        installTabs,
        copyButton(() => result.install[tool]),
      ]),
      element("div", { className: "language-bash highlight" }, [element("pre", {}, [installCode])]),
    ]);

    const scriptCode = element("code");
    const download = element("button", { type: "button", className: "md-button sb-button", text: words.panels.download });
    download.addEventListener("click", () => {
      const blob = new Blob([result.script], { type: "text/x-python" });
      const url = URL.createObjectURL(blob);
      const anchor = element("a", { href: url, download: words.panels.filename });
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    const scriptPanel = element("section", { className: "sb-panel sb-panel--script", id: "sb-script", "aria-labelledby": "sb-script-title" }, [
      element("div", { className: "sb-panel__head" }, [
        element("h2", { id: "sb-script-title", text: words.panels.script }),
        copyButton(() => result.script),
        download,
        copyStatus,
      ]),
      element("div", { className: "language-python highlight" }, [
        element("pre", { tabindex: "0", "aria-labelledby": "sb-script-title" }, [scriptCode]),
      ]),
    ]);

    const output = element("div", { className: "sb-output" }, [installPanel, scriptPanel]);
    const jump = element("a", { className: "sb-jump md-button md-button--primary", href: "#sb-script", text: words.panels.jump });
    mount.replaceChildren(element("div", { className: "sb" }, [form, output]), jump);

    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver((entries) => {
        for (const entry of entries) jump.classList.toggle("sb-jump--hidden", entry.isIntersecting);
      });
      observer.observe(scriptPanel);
    }

    function renderShape(current) {
      const box = [];
      if (current.csv) {
        const lines = [current.head.join(",")].concat(current.rows.map((row) => row.join(",")), ["…"]);
        box.push(element("pre", {}, [element("code", { text: lines.join("\n") })]));
      } else {
        const head = element("tr", {}, current.head.map((name) => element("th", { text: name })));
        const rows = current.rows.map((row) => element("tr", {}, row.map((value) => element("td", { text: value }))));
        rows.push(element("tr", {}, current.head.map(() => element("td", { text: "…" }))));
        box.push(element("table", {}, [element("thead", {}, [head]), element("tbody", {}, rows)]));
      }
      box.push(element("ul", {}, current.notes.map((note) => element("li", { text: note }))));
      shapeBody.replaceChildren(...box);
    }

    const still = window.matchMedia("(prefers-reduced-motion: reduce)");
    const header = document.querySelector(".md-header");

    // Scrolls the script, never the page, to the first change after the
    // imports (most choices change an import too) when it is out of sight.
    function reveal(lines, rows, marks) {
      const box = scriptCode;
      if (!marks.length || box.scrollHeight <= box.clientHeight + 1) return;
      const body = lines.findIndex((line) => /^(?!#|import |from )\S/.test(line));
      const later = marks.filter((index) => index >= body);
      const first = later.length ? later[0] : marks[0];
      let last = first;
      while (marks.includes(last + 1)) last += 1;
      const frame = box.getBoundingClientRect();
      const top = Math.max(frame.top, header ? header.getBoundingClientRect().bottom : 0);
      const bottom = Math.min(frame.bottom, window.innerHeight);
      const room = 2 * rows[first].offsetHeight;
      const start = rows[first].getBoundingClientRect().top - room;
      const end = rows[last].getBoundingClientRect().bottom + room;
      let by = 0;
      if (start < top) by = start - top;
      else if (end > bottom) by = Math.min(start - top, end - bottom);
      if (by) box.scrollBy({ top: by, behavior: still.matches ? "auto" : "smooth" });
    }

    // The lines the last change wrote stay marked, and so does each place
    // lines were taken out, until the script changes again.
    function renderScript(script) {
      const lines = script.replace(/\n$/, "").split("\n");
      if (previous && lines.join("\n") === previous.join("\n")) return;
      const { added, removed } = previous ? changes(previous, lines) : { added: [], removed: [] };
      const rows = lines.map((line) => {
        const row = element("span", { className: "sb-line" });
        row.innerHTML = line ? highlight(line) : " ";
        return row;
      });
      for (const index of added) rows[index].classList.add("sb-line--changed");
      for (const index of removed) {
        if (index < rows.length) rows[index].classList.add("sb-line--removed-above");
        else rows[rows.length - 1].classList.add("sb-line--removed-below");
      }
      scriptCode.replaceChildren(...rows);
      previous = lines;
      const marks = [...new Set(added.concat(removed.map((index) => Math.min(index, rows.length - 1))))];
      reveal(lines, rows, marks.sort((a, b) => a - b));
    }

    function update() {
      state = normalise(state, data);
      result = generate(state, data);
      for (const sync of syncs) sync(state);
      for (const [node, test] of shown) {
        const visible = Boolean(test(state));
        node.hidden = !visible;
        if (node.tagName === "OPTION") node.disabled = !visible;
      }
      for (const [node, make] of texts) node.replaceChildren(...make(state));
      renderShape(result.shape);
      renderScript(result.script);
      installCode.textContent = result.install[tool];
      const query = writeQuery(state, data) + (tool === "conda" ? "&install=conda" : "");
      const search = query.replace(/^&/, "");
      history.replaceState(history.state, "", location.pathname + (search ? "?" + search : "") + location.hash);
    }

    update();
  }

  function start() {
    const mount = document.getElementById("script-builder");
    const source = document.getElementById("script-builder-data");
    if (mount && source) builder(mount, JSON.parse(source.textContent));
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
