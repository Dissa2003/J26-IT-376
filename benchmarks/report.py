"""Build docs/results/EVALUATION.md from the experiment results: ``python -m benchmarks.report``.

Every number and every verdict is computed from the JSON files, so the report cannot say
more than the measurements do.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "results"


def load(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def ms(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def verdict(ok: bool | None) -> str:
    return {True: "**Met**", False: "**Not met**", None: "Not measured"}[ok]


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines + [""]


def hypotheses(e) -> list[str]:
    rows = []

    # H1
    h1 = None
    detail = "E2 not run"
    if e["e2"]:
        rates = e["e2"]["result"]["rates"]
        best = None
        for rate, data in sorted(rates.items(), key=lambda x: int(x[0])):
            total = data["stages_ms"]["total_excl_wait"]["p99"]["mean"]
            kept_up = data["achieved_rps_mean"] >= 0.95 * int(rate)
            if total <= 1.0 and kept_up:
                best = (int(rate), total)
        reached = best is not None and best[0] >= 10_000
        h1 = reached
        detail = (
            f"Tested up to {max(int(r) for r in rates):,} RPS. Highest rate with p99 at most 1 ms: "
            + (f"{best[0]:,} RPS (p99 {best[1]:.2f} ms)" if best else "none")
            + ". The target rate of 10,000 RPS needs the native hot path, which this machine cannot build."
        )
    rows.append(["H1", "Ingestion p99 at most 1 ms at 10k RPS", verdict(h1), detail])

    # H2
    h2 = None
    detail = "E4 not run"
    if e["e4"]:
        three = e["e4"]["result"]["overloads"]["3.0"]
        arms = three["arms"]
        h2 = all(
            arms["twde"]["high_threat_loss_rate"] < arms[other]["high_threat_loss_rate"]
            and three[f"twde_vs_{other}"]["p_value"] < 0.05
            for other in ("fifo", "lru")
        )
        detail = (
            f"At 3x overload TWDE lost {pct(arms['twde']['high_threat_loss_rate'])} of high-threat entries, "
            f"FIFO {pct(arms['fifo']['high_threat_loss_rate'])}, LRU {pct(arms['lru']['high_threat_loss_rate'])} "
            f"(p = {three['twde_vs_fifo']['p_value']:.3f})."
        )
    rows.append(["H2", "TWDE loses fewer high-threat events (p < 0.05)", verdict(h2), detail])

    # H3
    h3 = None
    detail = "E5 not run"
    if e["e5"]:
        pii = e["e5"]["result"]["pii_corpus"]
        csic = e["e5"]["result"]["csic"]
        delta = csic.get("delta_f1")
        h3 = pii["recall"] >= 0.99 and pii["srr_mean"] >= 0.95 and delta is not None and delta <= 0.01
        detail = (
            f"Recall {pii['recall']:.4f}, precision {pii['precision']:.4f}, SRR {pii['srr_mean']:.4f}, "
            f"F1 change on real CSIC 2010 {delta if delta is None else format(delta, '.4f')}. "
            "Corpus labels come from the same formats the validators accept, so recall is an upper bound."
        )
    rows.append(["H3", "PII recall at least 0.99, SRR at least 0.95, F1 change at most 0.01", verdict(h3), detail])

    # H4
    h4 = None
    detail = "E6 not run"
    if e["e6"]:
        result = e["e6"]["result"]
        arms = result["arms"]
        wipe = arms["bytearray_and_wipe"]["recoverable_share_mean"]
        http = arms["http_layer"]["recoverable_share_mean"]
        h4 = result["positive_control_found_everything"] and wipe == 0.0
        detail = (
            f"Positive control found {pct(arms['control_keeps_strings']['recoverable_share_mean'])} of canaries. "
            f"C1 buffer path: {pct(wipe)} recoverable. Naive str masking: "
            f"{pct(arms['naive_str']['recoverable_share_mean'])}. "
            f"Through the HTTP layer: {pct(http)}, the residual risk the doc's Section 7.1.5 names."
        )
    rows.append(["H4", "No canary recoverable from process memory", verdict(h4), detail])

    # H5
    h5 = None
    detail = "E7 not run"
    if e["e7"]:
        result = e["e7"]["result"]
        conflict = result["seeded_conflicts"]["conflict"]
        rate = result["round_trip"]["rate"]
        h5 = rate == 1.0 and conflict["fn"] == 0
        detail = (
            f"Round trip {pct(rate)} of {result['round_trip']['total']} rule sets; seeded conflicts: "
            f"{conflict['fn']} false negatives, {conflict['fp']} false positives of {result['seeded_conflicts']['cases']}."
        )
    rows.append(["H5", "100% round trip, no false negatives on seeded conflicts", verdict(h5), detail])

    # H6
    h6 = None
    detail = "E9 not run"
    if e["e9"]:
        result = e["e9"]["result"]
        at_doc = result["models"]["mlp"]["0.8"]
        logistic = result["models"]["logistic"]["0.8"]
        reduction = min(at_doc["fp_reduction_share"]["mean"], logistic["fp_reduction_share"]["mean"])
        bypass = max(at_doc["attack_bypass_rate"]["mean"], logistic["attack_bypass_rate"]["mean"])
        rates = result["latency"]["rates"]
        low_rate = min(rates, key=int)
        p99 = rates[low_rate]["decision_ms"]["p99"]["mean"]
        h6 = reduction >= 0.5 and bypass <= 0.005 and p99 <= 5.0
        detail = (
            f"FP reduction at least {pct(reduction)}, attack bypass at most {pct(bypass, 2)} on the mixed traffic; "
            f"decision p99 {p99:.2f} ms at {low_rate} RPS in process."
        )
    rows.append(["H6", "FP reduction at least 50%, bypass at most 0.5%, p99 at most 5 ms", verdict(h6), detail])
    return table(["", "Hypothesis", "Result", "Evidence"], rows)


def section_e1(data) -> list[str]:
    result = data["result"]
    arms = ["json", "orjson", "protobuf_struct"]
    rows = []
    for size, entry in result["generic_document"].items():
        cells = [f"{int(size) // 1024} KiB", f"{entry['json_bytes']:,} / {entry['protobuf_bytes']:,}"]
        for arm in arms:
            value = entry["arms"].get(arm)
            cells.append(f"{value['p50']['mean']:.1f}" if value else "n/a")
        rows.append(cells)
    typed = result["typed_context_record"]
    lines = ["## E1: serialization", "", "Median decode time in microseconds.", ""]
    lines += table(["Payload", "JSON / Protobuf bytes", "json", "orjson", "Protobuf Struct"], rows)
    lines += [
        f"For the typed record the pipeline ships: Protobuf {typed['protobuf_bytes']} bytes against JSON "
        f"{typed['json_bytes']} bytes; decode median "
        f"{typed['decode_us']['protobuf_typed']['p50']['mean']:.1f} us (Protobuf, into the Pydantic model) against "
        f"{typed['decode_us']['pydantic_json']['p50']['mean']:.1f} us (Pydantic's native JSON).",
        "",
        "**Reading:** Protobuf's measured advantage here is size. In Python it is not the fastest decoder, so the "
        "v1.0 claim of a 97.52% parsing reduction is not supported by this measurement. "
        f"{result['perf_stat']}.",
        "",
    ]
    return lines


def section_e2(data) -> list[str]:
    result = data["result"]
    budgets = result["budgets_ms_p99"]
    stages = list(budgets)
    rows = [["Budget (p99 ms)", "", *[f"{budgets[s]:.2f}" for s in stages], ""]]
    for rate, entry in sorted(result["rates"].items(), key=lambda x: int(x[0])):
        rows.append([
            f"{int(rate):,}", f"{entry['achieved_rps_mean']:,.0f}",
            *[f"{entry['stages_ms'][s]['p99']['mean']:.2f}" for s in stages],
            f"{entry['stages_ms']['open_loop_total']['p99']['mean']:.1f}",
        ])
    lines = ["## E2: ingestion latency by stage", "", result["implementation"].capitalize() + ".", ""]
    lines += table(["Offered RPS", "Achieved", *stages, "Total with queueing"], rows)
    return lines


def section_e3(data) -> list[str]:
    result = data["result"]["distributions"]
    windows = list(next(iter(result.values()))["windows_ms"])
    rows = []
    for label, entry in result.items():
        arrival = entry["score_arrival_ms"]
        rows.append([
            label.replace("_", " "), f"{arrival['p50']:.2f} / {arrival['p99']:.2f}",
            *[pct(entry["windows_ms"][w]["fusion_success_rate"]) for w in windows],
        ])
    lines = ["## E3: fusion success against the window T", ""]
    lines += table(["AI score channel", "Arrival p50 / p99 (ms)", *[f"T = {w} ms" for w in windows]], rows)
    lines += [
        "**Reading:** the doc's default T = 2 ms works when the AI score comes from the same host's process; over "
        "this machine's local HTTP it almost never fits, so that deployment uses T = 50 ms. A missing score is safe "
        "(no override), it only costs availability.",
        "",
    ]
    return lines


def section_e4(data) -> list[str]:
    result = data["result"]
    rows = []
    for overload, entry in result["overloads"].items():
        arms = entry["arms"]
        rows.append([
            f"{overload}x", *[pct(arms[a]["high_threat_loss_rate"]) for a in ("twde", "fifo", "lru", "random")],
            pct(arms["twde"]["overall_loss_rate"]), f"{entry['twde_vs_fifo']['p_value']:.3f}",
        ])
    adversarial = result["adversarial_mix_50pct_high_threat_5x_overload"]
    lines = ["## E4: overload eviction", "", f"Weights calibrated on a training split: {result['calibrated_on_training_split']}.", ""]
    lines += table(["Overload", "TWDE", "FIFO", "LRU", "Random", "TWDE overall loss", "p (TWDE vs FIFO)"], rows)
    lines += [
        "Adversarial mix (half the traffic high-threat at 5x, more than the service can drain): "
        + ", ".join(f"{name} {pct(value['high_threat_loss_rate'])}" for name, value in adversarial.items())
        + ". Here some loss is unavoidable for any policy.",
        "",
        f"Insert into a full buffer, Python reference: p50 {result['insert_when_full_us_python_reference']['p50']:.1f} us, "
        f"p99 {result['insert_when_full_us_python_reference']['p99']:.1f} us. The traces are synthetic.",
        "",
    ]
    return lines


def section_e5(data) -> list[str]:
    result = data["result"]
    pii = result["pii_corpus"]
    csic = result["csic"]
    lines = ["## E5: masking quality", ""]
    lines += table(
        ["Metric", "Value"],
        [
            ["PII precision (synthetic corpus)", f"{pii['precision']:.4f}"],
            ["PII recall (synthetic corpus)", f"{pii['recall']:.4f}"],
            ["Structural retention ratio", f"{pii['srr_mean']:.4f}"],
            ["Non-PII value preservation", f"{pii['non_pii_preservation']:.4f}"],
            ["Detector F1, original CSIC 2010", f"{csic['f1_original']['f1']:.4f}" if "f1_original" in csic else "n/a"],
            ["Detector F1, masked CSIC 2010", f"{csic['f1_masked']['f1']:.4f}" if "f1_masked" in csic else "n/a"],
        ],
    )
    return lines


def section_e6(data) -> list[str]:
    arms = data["result"]["arms"]
    rows = [
        [name.replace("_", " "), pct(arm["recoverable_share_mean"]), arm["runs"][0]["scanned_mb"]]
        for name, arm in arms.items()
    ]
    lines = ["## E6: memory residue", "", data["result"]["method"] + ".", ""]
    lines += table(["Arm", "Canaries recoverable", "Memory scanned (MB)"], rows)
    return lines


def section_e7(data) -> list[str]:
    result = data["result"]
    lines = ["## E7: policy compiler", "", f"Round trip: {pct(result['round_trip']['rate'])} of {result['round_trip']['total']} rule sets.", ""]
    conflict, dead = result["seeded_conflicts"]["conflict"], result["seeded_conflicts"]["dead_rule"]
    lines += table(
        ["Seeded (oracle not using Z3)", "TP", "FP", "FN", "Precision", "Recall"],
        [
            ["Conflicts", conflict["tp"], conflict["fp"], conflict["fn"], conflict["precision"], conflict["recall"]],
            ["Dead rules", dead["tp"], dead["fp"], dead["fn"], dead["precision"], dead["recall"]],
        ],
    )
    rows = [
        [f"{row['rules']:,}", f"{row['parse_ms_median']:.0f}", f"{row['static_check_ms_median']:.0f}",
         f"{row['checker_build_ms_median']:.0f}", f"{row['decision_ms_p50']:.2f}", f"{row['decision_ms_p99']:.2f}"]
        for row in result["scaling"]
    ]
    lines += table(["Rules", "Parse (ms)", "Static check (ms)", "Checker build (ms)", "Decision p50 (ms)", "Decision p99 (ms)"], rows)
    return lines


def section_e8(data) -> list[str]:
    result = data["result"]
    pb = result["protobuf_removed"]
    warm = result["prewarm_removed"]
    fresh = result["incremental_removed"]
    lines = ["## E8: ablation", ""]
    lines += table(
        ["Removed", "With it", "Without it"],
        [
            ["Protobuf (serialize, us; bytes)",
             f"{pb['serialize_us']['protobuf']['p50']['mean']:.1f} us; {pb['bytes']['protobuf']} B",
             f"{pb['serialize_us']['json']['p50']['mean']:.1f} us; {pb['bytes']['json']} B"],
            ["Solver pre-warm (first decision, ms)",
             f"{warm['first_decision_ms_with_prewarm']['p50']:.2f}", f"{warm['first_decision_ms_without_prewarm']['p50']:.2f}"],
            ["Incremental push/pop (decision, ms)",
             f"{fresh['decision_ms_incremental']['p50']:.2f}", f"{fresh['decision_ms_fresh_solver_one_rule']['p50']:.2f} (a fresh solver, one rule)"],
        ],
    )
    rows = [
        [name.replace("_", " "), pct(entry["attack_bypass_rate"]["mean"], 2), pct(entry["fp_reduction_share"]["mean"]),
         ", ".join(entry["bypassed_kinds"]) or "none"]
        for name, entry in result["rule_terms_removed"].items()
    ]
    lines += ["Removing a rule term, on the mixed traffic:", ""]
    lines += table(["Rule set", "Attack bypass", "FP reduction", "What gets through"], rows)
    return lines


def section_e9(data) -> list[str]:
    result = data["result"]
    lines = ["## E9: end-to-end safety and performance", "", f"{result['traffic'].capitalize()}. {result['requests_per_run']:,} requests per run.", ""]
    rows = []
    for model, thresholds in result["models"].items():
        for theta, entry in thresholds.items():
            rows.append([
                model, theta, pct(entry["fpr_ai"]["mean"]), pct(entry["fpr_ai_plus_tv"]["mean"]),
                pct(entry["fp_reduction_share"]["mean"]), pct(entry["attack_bypass_rate"]["mean"], 2),
                pct(entry["override_precision"]["mean"]), f"{entry['solver_fallbacks_mean']:.0f}",
            ])
    lines += table(
        ["Model", "Theta", "FPR, AI alone", "FPR, AI + TransVerify", "FP reduction", "Attack bypass", "Override precision", "Solver fallbacks"],
        rows,
    )
    csic = result["csic_worst_case"]
    if "models" in csic:
        lines += [f"**Worst case on real attacks:** {csic['scenario']}.", ""]
        lines += table(
            ["Model", "Attacks", "Blocked by AI", "Attack bypass", "Overrides"],
            [[m, v["attacks"], v["attacks_blocked_by_ai"], pct(v["attack_bypass_rate"], 2), v["overrides"]] for m, v in csic["models"].items()],
        )
    latency = result["latency"]
    rows = [
        [f"{int(rate):,}", f"{entry['achieved_rps_mean']:,.0f}", entry["errors"],
         f"{entry['decision_ms']['p50']['mean']:.2f}", f"{entry['decision_ms']['p95']['mean']:.2f}",
         f"{entry['decision_ms']['p99']['mean']:.2f}",
         f"[{entry['decision_ms']['p99']['ci95_low']:.2f}, {entry['decision_ms']['p99']['ci95_high']:.2f}]",
         f"{entry['decision_ms']['p99_9']['mean']:.2f}", f"{entry['c4_verify_ms']['p99']['mean']:.2f}", pct(entry["fallback_share"])]
        for rate, entry in sorted(latency["rates"].items(), key=lambda x: int(x[0]))
    ]
    lines += [f"**Added latency.** {latency['deployment'].capitalize()}.", ""]
    lines += table(
        ["Offered RPS", "Achieved", "Errors", "p50", "p95", "p99", "p99 95% CI", "p99.9", "C4 p99", "Fail-safe share"],
        rows,
    )
    return lines


def section_c3(data) -> list[str]:
    result = data["result"]
    eta = result["eta"]
    deletion = result["explanation_deletion"]
    fuzz = result["vocabulary_under_fuzz"]
    lines = ["## C3: grounding and alignment", ""]
    lines += table(
        ["Metric", "Value"],
        [
            ["Grounding correctness", f"{result['grounding']['correctness']:.4f} of {result['grounding']['facts_checked']:,} facts"],
            ["Correlation of eta with Z3 proving an override", f"{eta['correlation_eta_with_override']:.3f}"],
            ["Mean eta when Z3 proves / does not prove", f"{eta['eta_mean_when_override']:.3f} / {eta['eta_mean_when_no_override']:.3f}"],
            ["Eta drop removing the top token / a random token", f"{deletion['eta_drop_removing_top_token']:.3f} / {deletion['eta_drop_removing_random_token']:.3f}"],
            ["Vocabulary under fuzzing", f"{fuzz['vocabulary_size_before']} to {fuzz['vocabulary_size_after']} tokens, {fuzz['heap_growth_kb']:.1f} KB growth over {fuzz['fuzzed_tokens']:,} tokens"],
        ],
    )
    lines += [
        "**Reading:** eta agrees closely with Z3 because both read the same rules and bucketed tokens. This shows "
        "the model captured the rules; it does not show that eta predicts anything the rules do not. eta stays "
        "advisory and no decision reads it.",
        "",
    ]
    return lines


def main() -> int:
    names = ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "c3"]
    data = {name: load(name) for name in names}
    environment = next((d["environment"] for d in data.values() if d), None)
    if environment is None:
        print("No results found. Run: python -m benchmarks.experiments", file=sys.stderr)
        return 1
    lines = [
        "# TransVerify evaluation results",
        "",
        "Generated by `python -m benchmarks.report` from the JSON files beside this one. Experiments follow the "
        "research doc's Section 9 as far as this machine allows; the differences are listed below.",
        "",
        "## Hypotheses",
        "",
    ]
    lines += hypotheses(data)
    lines += [
        "## Environment and differences from the protocol",
        "",
        f"- **Machine:** {environment['processor']}, {environment['logical_cpus']} logical CPUs, {environment['machine']}; "
        f"Python {environment['python']}, Z3 {environment['z3']}.",
        f"- **Not the reference machine.** {environment['note']} Numbers should be re-measured there before being quoted as results.",
        "- **Pure Python.** No C or Rust toolchain was available, so there is no native hot path; TWDE is the labelled functional reference.",
        "- **Windows.** No `perf stat`, and no Unix domain sockets between services (keep-alive HTTP instead).",
        "- **Shorter windows.** Latency runs use 10 to 12 s windows after 2 s warm-up rather than the protocol's 60 s warm-up and 200 s windows. "
        "The load generator is the project's open-model harness (`benchmarks/stats.py`), on the same machine as the system under test.",
        "- **Datasets.** CSIC 2010 and NSL-KDD are the real public files. UNSW-NB15 is not used. NSL-KDD only sets the stand-in models' prior, as the doc specifies. "
        "API traffic is synthetic, generated from this project's routes rather than from OpenAPI specifications.",
        "- **Stand-in AI-WAF.** Two small models (logistic and MLP) stand in for a commercial product; a real AI-WAF may behave differently.",
        "",
    ]
    sections = {
        "e1": section_e1, "e2": section_e2, "e3": section_e3, "e4": section_e4, "e5": section_e5,
        "e6": section_e6, "e7": section_e7, "e8": section_e8, "e9": section_e9, "c3": section_c3,
    }
    for name, section in sections.items():
        if data[name]:
            lines += section(data[name])
    (RESULTS / "EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {RESULTS / 'EVALUATION.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
