const scenarios = {
  system: {
    order: { method: "GET", path: "/api/v2/orders/123", body: {} },
    checkout: {
      method: "POST",
      path: "/api/v2/financial/orders/checkout",
      body: {
        subtotal_amount: 1450.75,
        item_count: 3,
        user_email: "customer@example.test",
        credit_card: "4111 1111 1111 1111",
        cvv: "123",
        note: "express delivery"
      }
    },
    injection: {
      method: "GET",
      path: "/api/v2/search?q=%27%20OR%20%271%27%3D%271",
      body: {}
    }
  },
  c1: {
    pii: {
      method: "POST",
      path: "/api/v2/financial/orders/checkout",
      threat_score: 0.94,
      body: {
        subtotal_amount: 1450.75,
        item_count: 3,
        user_email: "customer@example.test",
        credit_card: "4111 1111 1111 1111",
        cvv: "123",
        note: "express delivery"
      }
    },
    suspicious: {
      method: "POST",
      path: "/api/v2/financial/orders/checkout",
      threat_score: 0.94,
      body: {
        subtotal_amount: 1450.75,
        item_count: 3,
        user_email: "customer@example.test",
        note: "' UNION SELECT card_number FROM cards --"
      }
    }
  },
  c2: {
    valid: `rule ui_checkout [override_eligible]:
    allow if principal_role == "enterprise_customer"
        and account_tier == "VIP_PREMIUM"
        and method == "POST"
        and route_template == "/api/v2/financial/orders/checkout"
        and auth_valid
        and subtotal_amount <= 5000
        and principal_rate_rps <= 20
        and body_bytes <= 65536
        and injection_signals == 0
        and suspicious_chars <= 3;`,
    invalid: `rule incomplete_override [override_eligible]:
    allow if method == "POST"
        and route_template == "/api/v2/financial/orders/checkout"
        and auth_valid;`
  },
  c3: {
    vip: {
      event_id: "123456789",
      recv_ts_ns: 1760000000000000000,
      y_status: "PRESENT",
      ai_score: 0.94,
      method: "POST",
      route_template: "/api/v2/financial/orders/checkout",
      principal_role: "enterprise_customer",
      account_tier: "VIP_PREMIUM",
      auth_valid: true,
      principal_rate_rps: 2,
      endpoint_rate_rps: 3,
      injection_signals: 0,
      suspicious_chars: 0,
      numeric_fields: { subtotal_amount: 1450.75, item_count: 3 },
      structure: { node_count: 8, max_depth: 2, array_count: 0, body_bytes: 192, srr: 1 },
      parse_ok: true,
      admitted: true,
      history: [],
      masked: [{ json_path: "$.user_email", pii_class: "EMAIL", length: 20 }],
      masked_body: {
        subtotal_amount: 1450.75,
        item_count: 3,
        user_email: "[PII:EMAIL:20]"
      }
    },
    anonymous: {
      event_id: "987654321",
      recv_ts_ns: 1760000000000000000,
      y_status: "PRESENT",
      ai_score: 0.15,
      method: "GET",
      route_template: "/api/v2/orders/{id}",
      principal_role: "",
      account_tier: "",
      auth_valid: false,
      principal_rate_rps: 1,
      endpoint_rate_rps: 1,
      injection_signals: 0,
      suspicious_chars: 0,
      numeric_fields: {},
      structure: { node_count: 0, max_depth: 0, array_count: 0, body_bytes: 0, srr: 1 },
      parse_ok: true,
      admitted: true,
      history: [],
      masked: [],
      masked_body: {}
    }
  },
  c4: {
    vip: {
      event_id: "ui-demo-vip",
      threat_score: 0.94,
      y_status: "PRESENT",
      facts: {
        principal_role: "enterprise_customer",
        account_tier: "VIP_PREMIUM",
        method: "POST",
        route_template: "/api/v2/financial/orders/checkout",
        auth_valid: true,
        subtotal_amount: 1450.75,
        principal_rate_rps: 2,
        body_bytes: 192,
        injection_signals: 0,
        suspicious_chars: 0
      },
      history: []
    },
    risky: {
      event_id: "ui-demo-rate-bound",
      threat_score: 0.94,
      y_status: "PRESENT",
      facts: {
        principal_role: "enterprise_customer",
        account_tier: "VIP_PREMIUM",
        method: "POST",
        route_template: "/api/v2/financial/orders/checkout",
        auth_valid: true,
        subtotal_amount: 1450.75,
        principal_rate_rps: 900,
        body_bytes: 192,
        injection_signals: 0,
        suspicious_chars: 0
      },
      history: []
    },
    missing: {
      event_id: "ui-demo-missing-score",
      threat_score: null,
      y_status: "MISSING",
      facts: {
        principal_role: "enterprise_customer",
        account_tier: "VIP_PREMIUM",
        method: "POST",
        route_template: "/api/v2/financial/orders/checkout",
        auth_valid: true,
        subtotal_amount: 1450.75,
        principal_rate_rps: 2,
        body_bytes: 192,
        injection_signals: 0,
        suspicious_chars: 0
      },
      history: []
    }
  }
};

const sectionNames = {
  system: "Whole system",
  history: "Request history",
  c1: "C1 · Ingestion",
  c2: "C2 · Policy",
  c3: "C3 · Tokenization & grounding",
  c4: "C4 · Verification engine"
};

function pretty(value) {
  return JSON.stringify(value, null, 2);
}

function setScreen(screen) {
  document.querySelectorAll(".screen").forEach((item) => item.classList.toggle("active", item.id === `screen-${screen}`));
  document.querySelectorAll(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.screen === screen));
  document.getElementById("breadcrumb-current").textContent = sectionNames[screen];
  if (screen === "history") refreshHistory();
}

function renderDecision(element, title, detail, blocked = false, empty = false, neutral = false) {
  const icon = document.createElement("span");
  icon.className = "decision-icon";
  icon.textContent = empty ? "◎" : blocked ? "×" : neutral ? "↪" : "✓";
  const content = document.createElement("div");
  const heading = document.createElement("strong");
  heading.textContent = title;
  const description = document.createElement("small");
  description.textContent = detail;
  content.append(heading, description);
  element.className = `decision-card${blocked ? " block" : ""}${empty ? " empty" : ""}${neutral ? " neutral" : ""}`;
  element.replaceChildren(icon, content);
}

function renderExplanation(id, title, detail) {
  const box = document.getElementById(id);
  if (!box) return;
  box.querySelector("strong").textContent = title;
  box.querySelector("p").textContent = detail;
  box.hidden = false;
}

function resetSystemTrace() {
  document.getElementById("trace-incident").className = "incident-summary empty";
  document.getElementById("trace-incident-title").textContent = "Waiting for a request trace";
  document.getElementById("trace-incident-detail").textContent = "The walkthrough will show the request evidence and actual components involved.";
  document.getElementById("trace-c1-time").textContent = "—";
  document.getElementById("trace-c1-detail").textContent = "Receives the request, masks sensitive fields, and creates a typed context.";
  document.getElementById("trace-c1-evidence").textContent = "Waiting for a request trace";
  document.getElementById("trace-c3-time").textContent = "—";
  document.getElementById("trace-c3-detail").textContent = "Maps the typed context into bounded facts for policy evaluation.";
  document.getElementById("trace-c3-evidence").textContent = "Waiting for grounded facts";
  document.getElementById("trace-c4-time").textContent = "—";
  document.getElementById("trace-c4-detail").textContent = "Checks whether the verified policy entails ALLOW; otherwise the AI decision stands.";
  document.getElementById("trace-c4-evidence").textContent = "Waiting for the verification result";
  document.getElementById("trace-cache-detail").textContent = "Stores the verified policy bundle for runtime checks.";
  document.getElementById("trace-cache-version").textContent = "The engine's loaded policy version will appear here.";
}

function formatStageTime(trace, key) {
  const value = trace.stage_timings_ms?.[key];
  return typeof value === "number" ? `${value.toFixed(2)} ms` : "not reached";
}

function traceExplanation(trace) {
  const score = typeof trace.ai_score === "number" ? trace.ai_score.toFixed(2) : "not available";
  const rules = trace.supporting_rule_ids?.length ? trace.supporting_rule_ids.join(", ") : "none recorded";
  if (trace.override_applied) {
    return {
      title: "AI false positive corrected by a policy proof",
      detail: `The AI-WAF decided ${trace.ai_decision} (score ${score}), but C4 proved ALLOW_ENTAILED using ${rules}. The request was allowed because the verified policy permits these facts.`,
      kind: "allow"
    };
  }
  if (trace.decision === "BLOCK" && trace.override_reason === "explicit_policy_deny") {
    return {
      title: "Explicit policy denial",
      detail: `The AI-WAF decided ${trace.ai_decision} (score ${score}). C4 found an explicit policy denial (${trace.entailment || trace.override_reason}), so the request was blocked.`,
      kind: "block"
    };
  }
  if (trace.decision === "BLOCK") {
    return {
      title: "AI block upheld",
      detail: `The AI-WAF decided ${trace.ai_decision} (score ${score}). C4 could not prove that the loaded policy permits the request (${trace.override_reason}); the system kept the block.`,
      kind: "block"
    };
  }
  if (trace.decision === "DEFER_TO_AI") {
    return {
      title: "Fail-safe: verification did not override the AI decision",
      detail: `No runtime override was made because ${trace.override_reason}. The verifier returned ${trace.decision}; check the AI decision and score status before interpreting the outcome.`,
      kind: "neutral"
    };
  }
  return {
    title: "Request allowed without an override",
    detail: `The AI-WAF decision was ${trace.ai_decision} (score ${score}). No policy override was needed; the request proceeded as ${trace.decision}.`,
    kind: "allow"
  };
}

function renderSystemTrace(trace) {
  const facts = trace.facts || {};
  const score = typeof trace.ai_score === "number" ? trace.ai_score.toFixed(2) : "not available";
  const rules = trace.supporting_rule_ids?.length ? trace.supporting_rule_ids.join(", ") : "none recorded";
  const policyVersion = trace.rule_version == null ? "not loaded / not used" : `version ${trace.rule_version}`;
  const explanation = traceExplanation(trace);
  document.getElementById("trace-incident").className = `incident-summary incident-${explanation.kind}`;
  document.getElementById("trace-incident-title").textContent = explanation.title;
  document.getElementById("trace-incident-detail").textContent = explanation.detail;

  const requestEvidence = [
    `${trace.method || "?"} ${trace.route_template || "unknown route"}`,
    `AI score: ${score} · score status: ${trace.y_status || "unknown"}`,
    `Raw request payload is not included in the audit trace.`
  ].join("\n");
  document.getElementById("trace-c1-time").textContent = formatStageTime(trace, "c1_call");
  document.getElementById("trace-c1-detail").textContent = trace.override_reason === "not_admitted"
    ? "C1 did not admit this request into the normal typed-context path."
    : "C1 captured the request, joined the AI-WAF score, and produced a masked typed context. The audit record contains no raw payload.";
  document.getElementById("trace-c1-evidence").textContent = requestEvidence;

  const factEntries = Object.entries(facts);
  document.getElementById("trace-c3-time").textContent = formatStageTime(trace, "c3_ground");
  document.getElementById("trace-c3-detail").textContent = factEntries.length
    ? `C3 grounded ${factEntries.length} typed facts. These derived facts, not the raw body, are evaluated by C4.`
    : "C3 did not produce facts for this request.";
  document.getElementById("trace-c3-evidence").textContent = factEntries.length
    ? JSON.stringify(facts, null, 2)
    : "No grounded facts recorded";

  document.getElementById("trace-c4-time").textContent = formatStageTime(trace, "c4_verify");
  document.getElementById("trace-c4-detail").textContent = `C4 returned ${trace.decision}; Z3 status: ${trace.z3_status || "not run"}.`;
  document.getElementById("trace-c4-evidence").textContent = [
    `Decision: ${trace.decision}`,
    `AI decision: ${trace.ai_decision}`,
    `Reason: ${trace.override_reason}`,
    `Supporting rules: ${rules}`,
    `Entailment: ${trace.entailment || "not available"}`
  ].join("\n");
  document.getElementById("trace-cache-detail").textContent = trace.rule_version == null
    ? "No active rule version was recorded for this request."
    : `C4 evaluated this request with its cached ${policyVersion} bundle.`;
  document.getElementById("trace-cache-version").textContent = trace.rule_version == null
    ? "A policy proof was not available."
    : `Policy version ${trace.rule_version} · ${trace.ruleset_hash ? `hash ${trace.ruleset_hash.slice(0, 12)}…` : "hash unavailable"}`;
}

async function refreshHistory() {
  const list = document.getElementById("history-list");
  const totals = document.getElementById("history-totals");
  list.replaceChildren(Object.assign(document.createElement("div"), {
    className: "service-loading",
    textContent: "Loading recent requests…"
  }));
  try {
    const response = await fetch("/ui-api/history?limit=100");
    if (!response.ok) throw new Error(`History request returned HTTP ${response.status}`);
    const history = await response.json();
    const counts = history.totals || {};
    totals.replaceChildren(...[
      ["ALLOW", counts.ALLOW || 0, "allow"],
      ["BLOCK", counts.BLOCK || 0, "block"],
      ["POLICY OVERRIDES", counts.overrides || 0, "override"]
    ].map(([label, count, kind]) => {
      const card = document.createElement("div");
      card.className = `history-total ${kind}`;
      const value = document.createElement("strong");
      value.textContent = String(count);
      const caption = document.createElement("span");
      caption.textContent = label;
      card.append(value, caption);
      return card;
    }));

    const rows = (history.traces || []).map((trace) => {
      const explanation = traceExplanation(trace);
      const item = document.createElement("details");
      item.className = "history-item";
      const summary = document.createElement("summary");
      const badge = document.createElement("span");
      badge.className = `history-decision ${explanation.kind}`;
      badge.textContent = trace.decision || "UNKNOWN";
      const heading = document.createElement("span");
      heading.className = "history-route";
      heading.textContent = `${trace.method || "?"} ${trace.route_template || "unknown route"}`;
      const event = document.createElement("span");
      event.className = "history-event";
      event.textContent = trace.created_at || `Event ${trace.event_id}`;
      summary.append(badge, heading, event);

      const detail = document.createElement("div");
      detail.className = "history-detail";
      const title = document.createElement("strong");
      title.textContent = explanation.title;
      const why = document.createElement("p");
      why.textContent = explanation.detail;
      const evidence = document.createElement("pre");
      evidence.textContent = pretty({
        ai_decision: trace.ai_decision,
        ai_score: trace.ai_score,
        override_reason: trace.override_reason,
        z3_status: trace.z3_status,
        entailment: trace.entailment,
        supporting_rule_ids: trace.supporting_rule_ids,
        rule_version: trace.rule_version,
        facts: trace.facts,
        stage_timings_ms: trace.stage_timings_ms
      });
      detail.append(title, why, evidence);
      item.append(summary, detail);
      return item;
    });
    if (!rows.length) {
      const empty = document.createElement("div");
      empty.className = "service-loading";
      empty.textContent = "No pipeline requests have been recorded in this gateway process yet.";
      rows.push(empty);
    }
    list.replaceChildren(...rows);
  } catch (error) {
    totals.replaceChildren();
    const unavailable = document.createElement("div");
    unavailable.className = "service-loading";
    unavailable.textContent = `Could not load request history: ${error.message}`;
    list.replaceChildren(unavailable);
  }
}

function explainComponent(component, body, operation) {
  if (!body || typeof body !== "object") return;
  if (component === "c1") {
    const context = body.context;
    if (!context) {
      renderExplanation("c1-explanation", "Capture was not completed", body.detail || body.error || "C1 did not return a captured context.");
      return;
    }
    const masked = context.masked || [];
    const classes = [...new Set(masked.map((item) => item.pii_class))];
    renderExplanation(
      "c1-explanation",
      "C1 created a masked request context",
      `${context.method} ${context.route_template} · score ${context.ai_score ?? "missing"} (${context.y_status}). ${masked.length} sensitive field(s) masked${classes.length ? `: ${classes.join(", ")}` : ""}. Raw field values are not needed by downstream stages.`
    );
  } else if (component === "c2") {
    if (body.policy_cache) {
      const cache = body.policy_cache;
      const engineVersion = body.c4.rule_version;
      const syncText = body.sync_state === "synced"
        ? `C4 has loaded policy version ${engineVersion}; it matches C2's active version.`
        : body.sync_state === "pending"
          ? `C4 has version ${engineVersion}, which differs from C2's active version ${cache.version}. C4 has not yet loaded the latest policy.`
          : cache.status === "empty"
            ? "C2 has no published policy. Publish a verified policy before C4 can load a version."
            : "No active policy version is loaded in C4.";
      document.getElementById("c2-cache-version").textContent = cache.status === "active"
        ? `Version ${cache.version} · ${cache.rule_count} rule(s)`
        : "No active policy published";
      document.getElementById("c2-engine-version").textContent = engineVersion == null
        ? "No version loaded"
        : `Loaded version ${engineVersion}`;
      const sync = document.getElementById("c2-sync-state");
      sync.className = `release-sync ${body.sync_state}`;
      sync.textContent = body.c4.rule_sync_error
        ? `${syncText} C4 sync error: ${body.c4.rule_sync_error}`
        : syncText;
      renderExplanation(
        "c2-explanation",
        cache.status === "active" ? `Version ${cache.version} is in C2's policy cache` : "C2 policy cache is empty",
        cache.status === "active"
          ? `${cache.rule_count} verified rule(s), hash ${cache.ruleset_hash}. The cache exposes policy metadata and rule definitions; C4 runs against its locally loaded copy.`
          : syncText
      );
    } else if (typeof body.passed === "boolean") {
      const blocking = (body.findings || []).filter((item) => item.severity === "blocking");
      renderExplanation(
        "c2-explanation",
        body.passed ? "Policy passed safety verification" : "Policy failed safety verification",
        `${body.rule_count} rule(s) checked; ${blocking.length} blocking finding(s). ${blocking.slice(0, 2).map((item) => item.message).join(" ")}${body.passed ? " This check does not publish the rule." : ""}`
      );
    } else if (Array.isArray(body.rules)) {
      renderExplanation(
        "c2-explanation",
        "Policy compiled successfully",
        `${body.rules.length} rule(s) compiled into ${Object.keys(body.attribute_schema || {}).length} typed attributes. Compilation is a dry run and does not publish the policy.`
      );
    } else if (body.detail || body.message) {
      renderExplanation("c2-explanation", "Policy operation returned an error", body.detail || body.message);
    }
  } else if (component === "c3") {
    if (body.facts) {
      const factNames = Object.keys(body.facts);
      renderExplanation(
        "c3-explanation",
        "C3 grounded facts for verification",
        `Created ${factNames.length} typed fact(s)${factNames.length ? `: ${factNames.join(", ")}` : ""}. C4 evaluates these facts and bounded history; C3's ETA, when requested, is advisory only.`
      );
    } else if (body.advisory) {
      renderExplanation(
        "c3-explanation",
        "C3 returned advisory analysis",
        `Nearest rule: ${body.nearest_rule_id || "none"}. Estimated alignment: ${typeof body.eta === "number" ? body.eta.toFixed(3) : "not available"}. This is informational and does not decide the request.`
      );
    } else if (body.detail || body.error) {
      renderExplanation("c3-explanation", "Grounding operation returned an error", body.detail || body.error);
    }
  } else if (component === "c4" && body.decision) {
    const reason = body.override_reason || "no reason returned";
    const proof = body.supporting_rule_ids?.length ? `Supporting rule(s): ${body.supporting_rule_ids.join(", ")}.` : "No supporting allow rule was recorded.";
    renderExplanation(
      "c4-explanation",
      body.override_applied ? "An AI block was overridden by policy proof" : `C4 decision: ${body.decision}`,
      `${reason}. AI decision: ${body.ai_decision}; Z3 status: ${body.z3_status}. ${proof}`
    );
  }
}

function setRunning(button, state, output, meta) {
  button.disabled = state === "loading";
  const badge = document.getElementById(state === "system" ? "system-response-state" : `${state}-response-state`);
  badge.className = `response-state ${state === "loading" ? "loading" : "idle"}`;
  badge.textContent = state === "loading" ? "RUNNING" : "READY";
  document.getElementById(output).textContent = "Waiting for API response…";
  document.getElementById(meta).textContent = "";
  const explanation = document.getElementById(`${state}-explanation`);
  if (explanation) explanation.hidden = true;
}

async function showResult(response, outputId, stateId, metaId) {
  const text = await response.text();
  let body;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  document.getElementById(outputId).textContent = typeof body === "string" ? body : pretty(body);
  const ok = response.ok;
  const badge = document.getElementById(stateId);
  badge.className = `response-state ${ok ? "success" : "error"}`;
  badge.textContent = `${response.status} ${ok ? "OK" : "ERROR"}`;
  const latency = response.headers.get("x-ui-upstream-ms");
  document.getElementById(metaId).textContent = `HTTP ${response.status}${latency ? ` · component ${latency} ms` : ""}`;
  return body;
}

async function runSystem() {
  const button = document.getElementById("run-system");
  const path = document.getElementById("system-path").value.trim();
  const method = document.getElementById("system-method").value;
  setRunning(button, "system", "system-output", "system-result-meta");
  document.getElementById("system-method-pill").textContent = method;
  document.getElementById("system-latency").textContent = "";
  resetSystemTrace();
  renderDecision(document.getElementById("system-decision"), "Request in progress", "Sending request through the configured gateway.", false, true);
  try {
    if (!path.startsWith("/api/") || path.startsWith("//")) throw new Error("Use a protected API path beginning with /api/.");
    const body = JSON.parse(document.getElementById("system-body").value || "{}");
    const response = await fetch(path, {
      method,
      headers: { "content-type": "application/json" },
      body: method === "GET" || method === "DELETE" ? undefined : JSON.stringify(body)
    });
    const result = await showResult(response, "system-output", "system-response-state", "system-result-meta");
    const decision = response.headers.get("x-tv-decision") || (response.status < 400 ? "RESPONSE" : "ERROR");
    const eventId = response.headers.get("x-tv-event-id");
    const override = response.headers.get("x-tv-override") === "true";
    const blocked = decision === "BLOCK";
    renderDecision(
      document.getElementById("system-decision"),
      `${decision}${override ? " · POLICY OVERRIDE" : ""}`,
      `${eventId ? `Event ${eventId}` : `HTTP ${response.status}`} · ${result && result.reason ? result.reason : "Gateway response received"}`,
      blocked
    );
    if (eventId) {
      try {
        const traceResponse = await fetch(`/ui-api/trace/${encodeURIComponent(eventId)}`);
        if (!traceResponse.ok) throw new Error(`Trace request returned HTTP ${traceResponse.status}`);
        renderSystemTrace(await traceResponse.json());
      } catch {
        document.getElementById("trace-incident-title").textContent = "Decision received; detailed trace unavailable";
        document.getElementById("trace-incident-detail").textContent = "The gateway returned a decision, but its in-memory audit trace could not be loaded.";
      }
    } else {
      document.getElementById("trace-incident-title").textContent = "Request was rejected before a pipeline trace was created";
      document.getElementById("trace-incident-detail").textContent = `The gateway returned HTTP ${response.status}; this request did not reach C1–C4.`;
    }
  } catch (error) {
    document.getElementById("system-output").textContent = error.message;
    document.getElementById("system-response-state").className = "response-state error";
    document.getElementById("system-response-state").textContent = "REQUEST ERROR";
    document.getElementById("system-result-meta").textContent = "Check the request JSON and make sure the local gateway is running.";
    renderDecision(document.getElementById("system-decision"), "Request was not sent", error.message, true);
  } finally {
    button.disabled = false;
  }
}

async function runComponent(component, operation, payload, outputId, buttonId) {
  const button = document.getElementById(buttonId);
  setRunning(button, component, outputId, `${component}-result-meta`);
  try {
    const method = operation === "active" || operation === "cache" ? "GET" : "POST";
    const options = { method, headers: { "content-type": "application/json" } };
    if (method !== "GET") options.body = JSON.stringify(payload);
    const response = await fetch(`/ui-api/${component}/${operation}`, options);
    const body = await showResult(response, outputId, `${component}-response-state`, `${component}-result-meta`);
    explainComponent(component, body, operation);
    if (component === "c4" && body && body.decision) {
      const blocked = body.decision === "BLOCK";
      renderDecision(
        document.getElementById("c4-decision"),
        `${body.decision}${body.override_applied ? " · OVERRIDE APPLIED" : ""}`,
        body.override_reason || body.z3_status || "Runtime decision",
        blocked,
        false,
        body.decision === "DEFER_TO_AI"
      );
    }
  } catch (error) {
    document.getElementById(outputId).textContent = error.message;
    document.getElementById(`${component}-response-state`).className = "response-state error";
    document.getElementById(`${component}-response-state`).textContent = "REQUEST ERROR";
    document.getElementById(`${component}-result-meta`).textContent = "Could not reach the gateway. Confirm the application is running.";
  } finally {
    button.disabled = false;
  }
}

function loadScenario(group, key) {
  if (group === "system") {
    const sample = scenarios.system[key];
    document.getElementById("system-method").value = sample.method;
    document.getElementById("system-path").value = sample.path;
    document.getElementById("system-body").value = pretty(sample.body);
    document.getElementById("system-method-pill").textContent = sample.method;
  } else if (group === "c1") {
    const sample = scenarios.c1[key];
    document.getElementById("c1-method").value = sample.method;
    document.getElementById("c1-path").value = sample.path;
    document.getElementById("c1-score").value = sample.threat_score;
    document.getElementById("c1-body").value = pretty(sample.body);
  } else if (group === "c2") {
    document.getElementById("c2-dsl").value = scenarios.c2[key];
  } else if (group === "c3") {
    document.getElementById("c3-context").value = pretty(scenarios.c3[key]);
  } else if (group === "c4") {
    document.getElementById("c4-request").value = pretty(scenarios.c4[key]);
  }
}

async function refreshStatus() {
  const strip = document.getElementById("service-strip");
  const dot = document.getElementById("sidebar-status-dot");
  const label = document.getElementById("sidebar-status");
  label.textContent = "Checking services";
  dot.className = "status-dot";
  const loading = document.createElement("div");
  loading.className = "service-loading";
  loading.textContent = "Checking component availability…";
  strip.replaceChildren(loading);
  try {
    const response = await fetch("/ui-api/status");
    const result = await response.json();
    const cards = result.components.map((component) => {
      const online = component.status === "online";
      const card = document.createElement("div");
      card.className = "service-card";
      const status = document.createElement("span");
      status.className = `status-dot ${online ? "online" : "offline"}`;
      const details = document.createElement("div");
      const name = document.createElement("strong");
      name.textContent = component.name;
      const state = document.createElement("small");
      state.textContent = online ? `HTTP ${component.status_code} · ONLINE` : "OFFLINE";
      details.append(name, state);
      card.append(status, details);
      return card;
    });
    strip.replaceChildren(...cards);
    const allOnline = result.status === "online";
    dot.className = `status-dot ${allOnline ? "online" : "offline"}`;
    label.textContent = allOnline ? "All services online" : "Some services offline";
  } catch {
    const unavailable = document.createElement("div");
    unavailable.className = "service-loading";
    unavailable.textContent = "Could not check services. Is the gateway running?";
    strip.replaceChildren(unavailable);
    dot.className = "status-dot offline";
    label.textContent = "Gateway unavailable";
  }
}

document.querySelectorAll(".nav-item").forEach((button) => {
  button.addEventListener("click", () => setScreen(button.dataset.screen));
});
document.getElementById("system-scenario").addEventListener("change", (event) => loadScenario("system", event.target.value));
document.getElementById("c1-scenario").addEventListener("change", (event) => loadScenario("c1", event.target.value));
document.getElementById("c2-scenario").addEventListener("change", (event) => loadScenario("c2", event.target.value));
document.getElementById("c2-operation").addEventListener("change", (event) => {
  const button = document.getElementById("run-c2");
  button.replaceChildren(document.createElement("span"), document.createTextNode(
    event.target.value === "cache" ? " Inspect policy cache" : " Run policy check"
  ));
  button.firstElementChild.textContent = event.target.value === "cache" ? "↻" : "▶";
  if (event.target.value !== "cache") {
    document.getElementById("c2-cache-version").textContent = "Inspect cache to load current version";
    document.getElementById("c2-engine-version").textContent = "Loaded policy version";
    const sync = document.getElementById("c2-sync-state");
    sync.className = "release-sync";
    sync.textContent = "A request uses the policy version already loaded by C4; it does not call C2 on the request path.";
  }
});
document.getElementById("c3-scenario").addEventListener("change", (event) => loadScenario("c3", event.target.value));
document.getElementById("c4-scenario").addEventListener("change", (event) => loadScenario("c4", event.target.value));
document.getElementById("system-method").addEventListener("change", (event) => {
  document.getElementById("system-method-pill").textContent = event.target.value;
});
document.getElementById("run-system").addEventListener("click", runSystem);
document.getElementById("run-c1").addEventListener("click", () => {
  try {
    runComponent("c1", "capture", {
      method: document.getElementById("c1-method").value,
      path: document.getElementById("c1-path").value.trim(),
      threat_score: Number(document.getElementById("c1-score").value),
      body: JSON.parse(document.getElementById("c1-body").value || "{}")
    }, "c1-output", "run-c1");
  } catch (error) {
    document.getElementById("c1-output").textContent = `Invalid JSON: ${error.message}`;
    document.getElementById("c1-response-state").className = "response-state error";
    document.getElementById("c1-response-state").textContent = "INVALID JSON";
  }
});
document.getElementById("run-c2").addEventListener("click", () => runComponent(
  "c2",
  document.getElementById("c2-operation").value,
  { dsl: document.getElementById("c2-dsl").value },
  "c2-output",
  "run-c2"
));
document.getElementById("run-c3").addEventListener("click", () => {
  try {
    const context = JSON.parse(document.getElementById("c3-context").value);
    runComponent(
      "c3",
      document.getElementById("c3-operation").value,
      { context },
      "c3-output",
      "run-c3"
    );
  } catch (error) {
    document.getElementById("c3-output").textContent = `Invalid JSON: ${error.message}`;
    document.getElementById("c3-response-state").className = "response-state error";
    document.getElementById("c3-response-state").textContent = "INVALID JSON";
  }
});
document.getElementById("run-c4").addEventListener("click", () => {
  try {
    runComponent(
      "c4",
      "verify",
      JSON.parse(document.getElementById("c4-request").value),
      "c4-output",
      "run-c4"
    );
  } catch (error) {
    document.getElementById("c4-output").textContent = `Invalid JSON: ${error.message}`;
    document.getElementById("c4-response-state").className = "response-state error";
    document.getElementById("c4-response-state").textContent = "INVALID JSON";
  }
});
document.getElementById("refresh-status").addEventListener("click", refreshStatus);
document.getElementById("refresh-history").addEventListener("click", refreshHistory);

loadScenario("system", "order");
loadScenario("c1", "pii");
loadScenario("c2", "valid");
loadScenario("c3", "vip");
loadScenario("c4", "vip");
refreshStatus();
