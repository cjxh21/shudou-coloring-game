"""离线对比同题的三档评测记录，保留原判定和逐题审查证据。"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path, PureWindowsPath
from statistics import fmean


VARIANTS = ("png_512", "png_1024", "png_512_noisy")
PAINTS = {"paint": "2× 原宽", "game_paint": "2× 固定", "svg": "8× 原宽", "game_svg": "8× 固定"}
DEFECTS = {"missing": "漏区", "split": "多切", "spill": "串色", "islands": "孤岛",
           "buried": "遮住", "extra": "多区"}
FLAGS = {**DEFECTS, "thin": "窄区"}
PAINT_COUNTS = ("regions", "visible", *FLAGS)
FIT = {"iou": "IoU", "chamfer_bidir_px": "Chamfer", "p95_px": "墨线 P95", "max_px": "墨线最大偏差",
       "missing_ink_pct": "漏笔%", "extra_ink_pct": "多笔%", "delta_e_mean": "平均色差",
       "region_coverage_color_match": "颜色覆盖"}
COUNTS = ("gt_segments", "segments", "ink_segments", "closed_fills", "fills",
          "endpoint_error", "loop_error", "small_regions_retained", "small_regions_total",
          "cost_gt", "stored", "expanded", "unique", "fixed", "crossings")
MEASURES = {"segments": "显式段", "ink_segments": "墨线段", "stored": "存储", "expanded": "展开",
         "unique": "共享", "fixed": "固定", "endpoint_error": "端点差", "loop_error": "闭环差",
         "unclosed": "未闭合", "crossings": "疑似交叉", "small_lost": "丢失小区", "seg_ratio": "显式段倍率", **FIT}
HIGHER = {"iou", "region_coverage_color_match"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def _object(pairs):
    data = {}
    for key, value in pairs:
        check(key not in data, f"JSON 键重复 {key}")
        data[key] = value
    return data


def read(path):
    try:
        return json.loads(path.read_bytes(), object_pairs_hook=_object,
                          parse_constant=lambda k: check(False, f"非法数值 {k}"))
    except ValueError as exc:
        raise ValueError(f"{path} — {exc}") from exc


def same_keys(actual, expected, label):
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    check(not missing and not extra, f"{label} 不匹配，缺少 {sorted(missing)}，多出 {sorted(extra)}")


def number(stem):
    match = re.match(r"^b([0-9]+)(?:_|$)", stem)
    check(match and int(match[1]) > 0, f"B 题号无效 {stem}")
    return int(match[1])


def truth_path(raw):
    parts = PureWindowsPath(raw).parts
    if "roundtrip_bench" in parts:
        parts = parts[parts.index("roundtrip_bench") + 1:]
    return "/".join(parts)


def count(value, name):
    check(type(value) is int and value >= 0, f"{name} 计数无效 {value}")
    return value


def validate_paint(paint, regions):
    for key in ("expected", *PAINT_COUNTS):
        count(paint[key], key)
    check(paint["regions"] == regions == paint["visible"] + paint["buried"], "涂色区数不一致")
    check(max(paint["missing"], paint["split"]) <= paint["expected"], "原区问题数超过原区总数")
    check(max(paint[k] for k in ("thin", "islands", "spill", "extra")) <= paint["visible"],
          "可见区问题数超过可见总数")
    flags = Counter(f for issue in paint["issues"] for f in issue["flags"])
    # 多切统计的是被切开的原区，同一原区可能在多条还原记录中出现。
    check(len(paint["lost"]) == paint["missing"] and bool(flags["split"]) == bool(paint["split"])
          and all(flags[k] == paint[k] for k in ("thin", "islands", "spill", "extra", "buried")),
          "涂色问题数与逐块记录不一致")


class Audit:
    """跨版本、跨档核对可从评测记录验证的真值和口径。"""

    def __init__(self):
        self.facts = {}

    def agree(self, stem, **values):
        facts = self.facts.setdefault(stem, {})
        for key, value in values.items():
            check(facts.setdefault(key, value) == value,
                  f"{stem} 的 {key} 不一致，{facts[key]} 与 {value}")

    def page(self, row, track, diag):
        stem = row["stem"]
        check(row["track"] == track and (track == "A" or row["sample_id"] == stem), "轨道或题号错误")
        check(PureWindowsPath(row["gt_svg"]).stem == stem == PureWindowsPath(row["pred_svg"]).stem,
              "文件名与题号不一致")
        par, gate = row["parsimony"], row["geometry_gate"]
        ends, loops = (row["topology"][k] for k in ("endpoints", "closed_loops"))
        check(row["eval_size"] == 512 and gate["thresholds"], "评测尺寸或门槛错误")
        self.agree("evaluator", eval_size=row["eval_size"], thresholds=gate["thresholds"],
                   micro_seg_len_px=par["micro_seg_len_px"])
        check(par["micro_seg_len_px"] == gate["thresholds"]["micro_seg_len_px"], "短段门槛不一致")
        check(gate["passed"] == (gate["verdict"] == "PASS"), "几何判定矛盾")
        check(row["verdict"] != "PASS" or gate["passed"], "几何未通过却标为 PASS")
        check((par["gt_ref_segments"], par["pred_ref_segments"]) ==
              (diag["gt_segments"], diag["segments"]), "显式段计数不一致")
        check((ends["gt"], ends["pred"]) == (diag["gt_open_ends"], diag["open_ends"]),
              "端点计数不一致")
        self.agree(stem, track=track, gt_svg=truth_path(row["gt_svg"]), sample_id=row["sample_id"],
                   gt_segments=diag["gt_segments"], gt_ink_px=row["lineart"]["gt_ink_px"],
                   gt_open_ends=ends["gt"], gt_closed_loops=loops["gt"],
                   gt_elem_counts=par.get("gt_elem_counts"))
        item = dict(verdict=row["verdict"], geometry=gate["verdict"],
                    ink_ok=row["stroke_check"]["is_single_stroke_ink"],
                    fail_reasons=list(dict.fromkeys(row["fail_reasons"] + gate["reasons"]
                                                    + row["stroke_check"]["reasons"])),
                    issues=diag["issues"], p95_px=diag["p95_px"], max_px=diag["max_px"],
                    missing_ink_pct=diag["missing_ink_pct"], extra_ink_pct=diag["extra_ink_pct"],
                    iou=row["lineart"]["iou"], chamfer_bidir_px=row["lineart"]["chamfer_bidir_px"],
                    segments=diag["segments"], gt_segments=diag["gt_segments"], seg_ratio=par.get("seg_ratio"),
                    ink_segments=diag["ink_segments"], closed_fills=diag["closed_fills"], fills=diag["fills"],
                    endpoint_error=abs(ends["gt"] - ends["pred"]), loop_error=abs(loops["gt"] - loops["pred"]))
        check(item["closed_fills"] <= item["fills"], "闭合区超过填色总数")
        if track == "A":
            self.agree(stem, stroke_width_gt=row["stroke_width_gt"])
        else:
            b, cost = row["track_b"], diag["cost"]
            self.agree(stem, cost_gt=cost["gt"], expected=diag["paint"]["expected"],
                       small_regions_total=b["small_regions_total"], gt_region_count=b["gt_region_count"])
            check(cost["expanded"] >= cost["stored"], "展开段数小于存储段数")
            check(cost["unique"] == row.get("planar", {}).get("shared_game_segments"),
                  "共享段计数与 shared_game_segments 不符")
            check(b["small_regions_retained"] <= b["small_regions_total"], "小区保留数超过总数")
            item.update(cost_gt=cost["gt"], stored=cost["stored"], expanded=cost["expanded"],
                        unique=cost["unique"], fixed=cost["fixed"], crossings=diag.get("crossings"),
                        delta_e_mean=b["delta_e_mean"], region_coverage_color_match=b["region_coverage_color_match"],
                        small_regions_retained=b["small_regions_retained"], small_regions_total=b["small_regions_total"])
            for key in ("paint", "game_paint"):
                if key in diag:
                    validate_paint(diag[key], row["num_regions"])
                    self.agree(stem, expected=diag[key]["expected"])
                    item[key] = diag[key]
            if "review" in item["paint"]:
                review = item["paint"]["review"]
                check(review["scale"] == 8, "选择复核倍率错误")
                validate_paint(review, row["num_regions"])
                self.agree(stem, expected_8x=review["expected"])
        for key in (*COUNTS, *FIT, "seg_ratio"):
            if key not in item or (item[key] is None and key in ("unique", "crossings", "max_px", "p95_px", "seg_ratio")):
                continue
            if key in FIT or key == "seg_ratio":
                check(math.isfinite(item[key]) and item[key] >= 0, f"{key} 数值无效")
            else:
                count(item[key], key)
        return item

    def recheck(self, path, result, b_stems):
        data = read(path)
        check(data["scale"] == 8, f"{path} 复核倍率错误")
        exports = ["svg"]
        if any(k.endswith("/game_svg") for k in data["pages"]):
            exports.append("game_svg")
        required = {f"{v}/{e}" for v in VARIANTS for e in exports}
        for key in ("pages", "totals"):
            same_keys(data[key], required, f"{path} {key}")
        for name, pages in data["pages"].items():
            variant, export = name.split("/")
            same_keys(pages, b_stems, f"{path} {name}")
            for stem, page in pages.items():
                item = result[variant, stem]
                check(page["scale"] == 8, f"{path} {name}/{stem} 倍率错误")
                validate_paint(page, item["paint"]["regions"])
                for key in ("source_sha256", "svg_sha256"):
                    check(re.fullmatch("[0-9a-f]{64}", page[key]), f"{path} {stem} 的 {key} 无效")
                self.agree(stem, expected_8x=page["expected"], source_sha256=page["source_sha256"])
                if export == "svg" and "review" in item["paint"]:
                    check(all(page[k] == v for k, v in item["paint"]["review"].items()),
                          f"{path} {name}/{stem} 选择复核与全量复核不一致")
                item[export] = page
            totals = {k: sum(p[k] for p in pages.values()) for k in PAINT_COUNTS}
            check(data["totals"][name] == totals, f"{path} {name} 复核合计与逐题数据不符")

    def batch(self, root):
        result = {}
        for variant in VARIANTS:
            folder = root / variant
            data = read(folder / f"summary_{variant}.json")
            check(data["variant"] == variant, f"{folder} 评测档位错误")
            path = folder / f"roundtrip_metrics_{variant}.json"
            metrics = read(path) if path.is_file() else None
            stems = set()
            for track in "AB":
                key = "track_" + track.lower()
                rows = data[key]
                check(len(rows) == data[key + "_count"] and
                      sum(r["verdict"] == "PASS" for r in rows) == data[key + "_pass"],
                      f"{folder} {track} 题数或 PASS 汇总与逐题数据不符")
                if key + "_ink_ok" in data:
                    check(sum(r["stroke_check"]["is_single_stroke_ink"] for r in rows) == data[key + "_ink_ok"],
                          f"{folder} {track} 单线检查汇总与逐题数据不符")
                for row in rows:
                    stem = row["stem"]
                    check(stem not in stems, f"{folder} 重复题目 {stem}")
                    stems.add(stem)
                    diag = row.get("diagnostics")
                    if metrics is not None:
                        check(stem in metrics and (diag is None or diag == metrics[stem]),
                              f"{path} 与 summary 不符 {stem}")
                        diag = metrics[stem]
                    check(diag is not None, f"{folder} {stem} 缺少诊断")
                    try:
                        result[variant, stem] = self.page(row, track, diag)
                    except (KeyError, ValueError, TypeError) as exc:
                        raise ValueError(f"{folder} {stem} — {exc}") from exc
            if metrics is not None:
                same_keys(metrics, stems, str(path))
            if variant == VARIANTS[0]:
                reference = stems
            else:
                same_keys(stems, reference, str(folder))
        check(reference, f"{root} 评测为空")
        path = root / "paint_8x.json"
        if path.is_file():
            self.recheck(path, result, {s for s in reference if self.facts[s]["track"] == "B"})
        return result

    def manifest(self, path, stems):
        data = read(path)
        for track in "AB":
            key = "track_" + track.lower()
            if key not in data and track == "A":
                continue
            expected = set()
            for question in data[key]:
                for entry in (question["variants"] if track == "A" else [question]):
                    stem = entry["stem"] if track == "A" else entry["id"]
                    check(stem not in expected, f"{path} 重复题目 {stem}")
                    expected.add(stem)
                    self.agree(stem, gt_svg=truth_path(entry["gt_svg"]), sample_id=question["id"])
                    if track == "A":
                        self.agree(stem, stroke_width_gt=entry["stroke_width"])
            same_keys(stems[track], expected, f"{path} {track}")


def summarize(rows):
    if not rows:
        return None
    result = dict(n=len(rows), verdicts=Counter(r["verdict"] for r in rows),
                  geometry=Counter(r["geometry"] for r in rows), ink_ok=sum(r["ink_ok"] for r in rows),
                  flagged=sum(bool(r["issues"]) for r in rows), coverage={})
    for key in (*COUNTS, *FIT):
        values = [r[key] for r in rows if r.get(key) is not None]
        if len(values) != len(rows):
            result["coverage"][key] = len(values)
            result[key] = None
        else:
            result[key] = fmean(values) if key in FIT else sum(values)
    for key in PAINTS:
        pages = [r[key] for r in rows if key in r]
        # 部分归档缺失时不把子集和整批直接作比。已有逐题记录仍在 cases 中。
        if len(pages) == len(rows):
            totals = {k: sum(p[k] for p in pages) for k in ("expected", *PAINT_COUNTS)}
            totals["flagged"] = sum(any(p[k] for k in DEFECTS) for p in pages)
        else:
            totals = dict.fromkeys(("flagged", "expected", *PAINT_COUNTS))
        result[key] = dict(n=len(pages), **totals)
    result["selective_8x"] = sum("review" in r.get("paint", {}) for r in rows)
    return result


def risks(row):
    if not row:
        return {}
    values = {k: row[k] for k in MEASURES if row.get(k) is not None}
    values.update(unclosed=row["fills"] - row["closed_fills"],
                  nonpass=int(row["verdict"] != "PASS"), rejected=int(row["geometry"] != "PASS"),
                  ink_fail=int(not row["ink_ok"]), flagged=int(bool(row["issues"])))
    if "paint" in row:
        values["small_lost"] = row["small_regions_total"] - row["small_regions_retained"]
        for name in PAINTS:
            if name in row:
                values.update({f"{name}.{k}": row[name][k] for k in FLAGS})
    return values


def comparison(cases):
    result = {key: summarize([c[key] for c in cases if c[key]]) for key in ("baseline", "candidate")}
    worst, regressions, paired = {}, {}, Counter()
    for case in cases:
        old, new = risks(case["baseline"]), risks(case["candidate"])
        for key, value in new.items():
            sign = -1 if key in HIGHER else 1
            entry = dict(stem=case["stem"], variant=case["variant"], baseline=old.get(key), candidate=value)
            if key not in worst or sign * (value - worst[key]["candidate"]) > 0:
                worst[key] = entry
            if key not in old:
                continue
            paired[key] += 1
            if key not in case["regressions"]:
                continue
            change = regressions.setdefault(key, dict(n=0, largest=entry))
            change["n"] += 1
            top = change["largest"]
            if sign * (value - old[key]) > sign * (top["candidate"] - top["baseline"]):
                change["largest"] = entry
    return dict(**result, worst_candidate=worst, regressions=regressions, paired=paired)


def build_report(baselines, candidate, manifest=None, boundaries=(14, 42)):
    a, b = boundaries
    check(0 < a < b, "分组边界应为两个递增正整数")
    audit = Audit()
    old = {}
    for root in baselines:
        batch = audit.batch(root)
        overlap = sorted({s for v, s in old.keys() & batch.keys()})
        check(not overlap, f"基线批次重叠 {overlap}")
        old.update(batch)
    new = audit.batch(candidate)
    stems = {}
    for track in "AB":
        left, right = ({s for v, s in rows if audit.facts[s]["track"] == track} for rows in (old, new))
        if track == "B" or (left and right):
            same_keys(right, left, f"{track} 候选与基线")
        stems[track] = left | right
    if manifest:
        audit.manifest(manifest, stems)
    numbers = sorted(map(number, stems["B"]))
    check(numbers == list(range(1, len(numbers) + 1)) and numbers,
          f"B 题号必须从 1 连续，不能跳号或重复，实际为 {numbers}")
    n = len(numbers)
    ranges = [(1, min(n, a), "原始"), (a + 1, min(n, b), "开发"), (b + 1, n, "保留")]
    groups = {"B 全部": stems["B"]}
    for start, end, label in ranges:
        if start <= end:
            groups[f"B{start:02d}–{end:02d} {label}"] = {s for s in stems["B"] if start <= number(s) <= end}
    if stems["A"]:
        groups["A"] = stems["A"]

    cases = [dict(stem=s, variant=v, baseline=old.get((v, s)), candidate=new.get((v, s)))
             for s in sorted(stems["A"] | stems["B"]) for v in VARIANTS]
    for case in cases:
        left, right = risks(case["baseline"]), risks(case["candidate"])
        case["regressions"] = [k for k in right if k in left and
                               (left[k] > right[k] if k in HIGHER else left[k] < right[k])]
    summary = {}
    for group, members in groups.items():
        subset = [c for c in cases if c["stem"] in members]
        summary[group] = {v: comparison([c for c in subset if v == "合计" or c["variant"] == v])
                          for v in (*VARIANTS, "合计")}
    return dict(baselines=list(map(str, baselines)), candidate=str(candidate), boundaries=list(boundaries),
                manifest=str(manifest) if manifest else None, evaluator=audit.facts.pop("evaluator"),
                truth=audit.facts, groups=summary, cases=cases,
                candidate_failures=sum(r["verdict"] != "PASS" for r in new.values()))


def fmt(value):
    if value is None:
        return "—"
    return f"{value:.5f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def describe(row):
    if not row:
        return "—"
    notes = []
    if row["verdict"] != "PASS":
        notes.append(row["verdict"])
    if row["geometry"] != "PASS":
        notes.append("几何 " + row["geometry"])
    if not row["ink_ok"]:
        notes.append("单线检查未过")
    notes += row["fail_reasons"] + row["issues"]
    pages = [(label, row[key]) for key, label in PAINTS.items() if key in row]
    if "review" in row.get("paint", {}) and "svg" not in row:
        pages.append(("8× 选择复核", row["paint"]["review"]))
    for label, page in pages:
        flags = [f"{text}{page[k]}" for k, text in FLAGS.items() if page[k]]
        if flags:
            notes.append(label + " " + "、".join(flags))
    return "；".join(notes)


def paint_status(summary):
    return "，".join(f"{name} {fmt(summary[key]['flagged'])}" for key, name in PAINTS.items())


def markdown(report):
    groups = report["groups"]
    pair = groups["B 全部"]["合计"]
    old, new = pair["baseline"], pair["candidate"]
    lines = ["# SVG 同题评测对比", "",
             f"B 轨共 {new['n'] // len(VARIANTS)} 题。三档合计 {new['n']} 图次，"
             f"通过 {old['verdicts'].get('PASS', 0)} → {new['verdicts'].get('PASS', 0)}，"
             f"显式段 {old['segments']} → {new['segments']}，固定笔宽展开段 {old['fixed']} → {new['fixed']}。",
             f"原诊断警告 {old['flagged']} → {new['flagged']} 图次。下列涂色问题可能与警告重叠。", "",
             f"- 基线涂色问题图次，{paint_status(old)}。",
             f"- 候选涂色问题图次，{paint_status(new)}。", "",
             "基线 " + "、".join(report["baselines"]), "", f"候选 {report['candidate']}", "",
             "题单 " + (report["manifest"] or "未提供，仅核对两版题集与连续编号"),
             "", "各格按基线 → 候选排列。— 表示无记录或覆盖不全，括号标出不完整的覆盖数。合计按图次计，同一题的三档输入分别计数。",
             "按题号配对，核对已有真值路径、计数和门槛。仅比较归档记录，无法从记录重新验证原文件内容或算法是否看过保留题。", ""]

    def table(title, header, rows):
        lines.extend([f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        for cells in rows:
            lines.append("| " + " | ".join(str(c).replace("|", r"\|").replace("\n", " ") for c in cells) + " |")
        lines.append("")

    if not any("保留" in g for g in groups):
        lines.extend(["本次没有保留组题目。", ""])
    if "A" not in groups:
        lines.extend(["两版均无 A 轨记录。", ""])
    elif not all(groups["A"]["合计"][key] for key in ("baseline", "candidate")):
        lines.extend(["A 轨只有一版有记录，仅列实测值，无法对比。", ""])

    def metric(r, key):
        if key in ("verdicts", "geometry"):
            return f"{r[key].get('PASS', 0)}/{r['n']}"
        if key in r["coverage"]:
            return f"—({r['coverage'][key]}/{r['n']})"
        return fmt(r[key])

    def section(title, columns, only_b=False):
        rows = []
        for group, variants in groups.items():
            if only_b and group == "A":
                continue
            for variant, pair in variants.items():
                cells = [group, variant]
                for keys in columns.values():
                    cells.append(" → ".join(" / ".join(metric(r, key) for key in keys.split()) if r else "—"
                                            for r in (pair["baseline"], pair["candidate"])))
                rows.append(cells)
        table(title, ["分组", "档位", *columns], rows)

    section("原判定与诊断", {"PASS/总数": "verdicts", "几何通过/总数": "geometry", "单线通过": "ink_ok",
                            "有诊断警告": "flagged", "真值显式段": "gt_segments", "显式段": "segments", "墨线段": "ink_segments"})
    lines.extend(["显式段和墨线段沿用原评测与诊断。下表另按实际几何计入闭合边，圆和椭圆各计两段。",
                  "存储计一次定义，展开加上复用实例。共享取 shared_game_segments，固定为 1.6 笔宽独立色块含孔洞的展开段数。", ""])
    section("B 几何成本", {"真值": "cost_gt", "存储": "stored", "展开": "expanded", "共享": "unique", "固定": "fixed"}, True)
    lines.extend(["拟合按图次取均值。墨线在 512 画布上统一为 1 px，取双向较差值。漏笔和多笔为偏差超过 2 px 的方向占比。", ""])
    section("拟合", {label: key for key, label in FIT.items() if key not in ("delta_e_mean", "region_coverage_color_match")})
    section("闭合与端点", {"闭合 / 填色": "closed_fills fills", "端点绝对差合计": "endpoint_error", "闭环绝对差合计": "loop_error"})
    section("B 颜色与区域", {"平均色差": "delta_e_mean", "平均颜色覆盖": "region_coverage_color_match",
                            "小区保留 / 总数": "small_regions_retained small_regions_total", "疑似交叉": "crossings",
                            "有 8× 选择复核记录的图次": "selective_8x"}, True)
    lines.extend(["涂色按可见区模拟，原宽与固定笔宽分别统计。8× 只列独立全量复核文件，选择复核不替代 2× 或全量结果。",
                  "有问题图次按前六类去重，窄区只作提示。漏区、多切按原区计，其余按还原区计。各类可能重叠。仅比较覆盖相同的记录。", ""])
    def paint_cell(summary, key, field):
        page = summary[key]
        if field == "n":
            return f"{page['n']}/{summary['n']}"
        return fmt(page[field])

    paint_rows = []
    for group, variants in groups.items():
        if group == "A":
            continue
        for variant, pair in variants.items():
            for key, label in PAINTS.items():
                cells = [group, variant, label]
                for field in ("n", "expected", "regions", "visible", "flagged", *FLAGS):
                    cells.append(" → ".join(paint_cell(pair[k], key, field) for k in ("baseline", "candidate")))
                paint_rows.append(cells)
    table("B 模拟涂色", ["分组", "档位", "导出", "覆盖", "原区", "还原", "可见", "有问题图次", *FLAGS.values()], paint_rows)

    def example(entry):
        if not entry:
            return "—"
        return f"{entry['stem']} {entry['variant']} {fmt(entry['baseline'])} → {fmt(entry['candidate'])}"

    labels = {"nonpass": "未通过", "rejected": "几何未通过", "ink_fail": "单线未过", "flagged": "有诊断警告", **MEASURES}
    labels.update({f"{k}.{f}": f"{label} {flag}" for k, label in PAINTS.items() for f, flag in FLAGS.items()})
    rows = []
    for group in ("B 全部", "A"):
        if group not in groups:
            continue
        pair = groups[group]["合计"]
        for key, worst in pair["worst_candidate"].items():
            change = pair["regressions"].get(key)
            if not change and (not worst["candidate"] and key not in FIT):
                continue
            count = pair["paired"].get(key)
            rows.append([group, labels[key], example(worst), f"{change['n'] if change else 0}/{count}" if count else "—",
                         example(change["largest"]) if change else "—"])
    lines.extend(["逐项列出候选最差值及同题退步最多的例子。段数增加只表示成本上升。缺对照不计退步，并列取首例。", ""])
    table("最差例和退步", ["分组", "指标", "候选最差例", "退步 / 可比图次", "退步最大例"], rows)
    rows = []
    for case in report["cases"]:
        old, new = describe(case["baseline"]), describe(case["candidate"])
        if any(x and x != "—" for x in (old, new)):
            rows.append([case["stem"], case["variant"], old or "无", new or "无"])
    table("所有未通过项和警告", ["题目", "档位", "基线", "候选"], rows)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, action="append", required=True, help="可重复指定互不重叠的批次")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="核对题单")
    parser.add_argument("--boundaries", default="14,42", help="原始与开发组的最后题号，默认 14,42")
    parser.add_argument("--out", type=Path, required=True, help="写入 report.md 和 report.json 的目录")
    args = parser.parse_args(argv)
    try:
        bounds = tuple(map(int, args.boundaries.split(",")))
        check(len(bounds) == 2, "请给出两个边界，例如 14,42")
        report = build_report(args.baseline, args.candidate, args.manifest, bounds)
        md = markdown(report)
        data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(md, encoding="utf-8")
        (args.out / "report.json").write_text(data + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f"无法生成同题报告，{exc}")
    for group in ("B 全部", "A"):
        if group in report["groups"]:
            pair = report["groups"][group]["合计"]
            print(group, "PASS", " -> ".join(f"{r['verdicts'].get('PASS', 0)}/{r['n']}" if r else "无记录"
                                            for r in (pair["baseline"], pair["candidate"])))
            if pair["candidate"]:
                print("候选诊断警告图次", pair["candidate"]["flagged"])
                if group == "B 全部":
                    print("候选涂色问题图次", paint_status(pair["candidate"]))
    print(f"候选未通过 {report['candidate_failures']} 图次，详见 {args.out}")
    return int(bool(report["candidate_failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
