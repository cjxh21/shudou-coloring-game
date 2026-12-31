"""合成小批次，离线测试真实目录结构及 CLI 退出码。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import roundtrip_report as report
else:
    import roundtrip_report as report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def paint(**updates):
    values = dict({"regions": 3, "expected": 3, "visible": 3, **dict.fromkeys(report.FLAGS, 0)}, **updates)
    values["lost"] = [{"ref": n + 1} for n in range(values["missing"])]
    flags = [k for k in report.FLAGS if k != "missing" and values[k]]
    values["issues"] = [dict(id=1, flags=flags)] if flags else []
    return values


def sample(n, modern=False):
    stem = f"b{n:02d}_test" if n else "a01_test_w1p5"
    segments = n * 10 + (1 if modern and n == 1 else 0)
    diag = dict(segments=segments, gt_segments=10, ink_segments=8, gt_open_ends=0, open_ends=0,
                closed_fills=3, fills=3, missing_ink_pct=0.1, extra_ink_pct=0, p95_px=0.2, max_px=2,
                issues=["局部警告"] if modern and n == 2 else [])
    row = dict(track="B" if n else "A", stem=stem, sample_id=stem if n else "a01_test",
               eval_size=512, gt_svg=f"roundtrip_bench/svg/{stem}.svg", pred_svg=f"out/{stem}.svg",
               verdict="PASS", fail_reasons=[], stroke_check=dict(is_single_stroke_ink=True, reasons=[]),
               geometry_gate=dict(passed=True, verdict="PASS", reasons=[], thresholds={"micro_seg_len_px": 6}),
               topology=dict(endpoints=dict(gt=0, pred=0), closed_loops=dict(gt=3, pred=3)),
               lineart=dict(iou=0.95, chamfer_bidir_px=0.05, gt_ink_px=200),
               parsimony=dict(gt_ref_segments=10, pred_ref_segments=segments, micro_seg_len_px=6),
               diagnostics=diag)
    if n:
        row.update(num_regions=3, track_b=dict(small_regions_total=1, small_regions_retained=1,
                                             delta_e_mean=0.2, region_coverage_color_match=0.99, gt_region_count=3))
        diag.update(cost=dict(gt=11, stored=25, expanded=30, unique=20 if modern else None, fixed=44),
                    paint=paint(thin=int(modern)))
        if modern:
            row["planar"] = {"shared_game_segments": 20}
            diag["game_paint"] = paint(spill=int(n == 2))
            if n == 1:
                diag["paint"] = paint(thin=1, split=1, review=paint(scale=8, missing=1))
    else:
        row["stroke_width_gt"] = 1.5
    return row


def batch(root, numbers, modern=False, full=False, change=None):
    pages = {}
    for variant in report.VARIANTS:
        rows = [sample(n, modern) for n in numbers]
        if change and variant == report.VARIANTS[0]:
            change(rows)
        data = {"variant": variant}
        for track in "AB":
            key = "track_" + track.lower()
            data[key] = [r for r in rows if r["track"] == track]
            data[key + "_count"] = len(data[key])
            data[key + "_pass"] = sum(r["verdict"] == "PASS" for r in data[key])
        write(root / variant / f"summary_{variant}.json", data)
        write(root / variant / f"roundtrip_metrics_{variant}.json", {r["stem"]: r["diagnostics"] for r in rows})
        if full:
            for export in ("svg", "game_svg"):
                pages[f"{variant}/{export}"] = {
                    r["stem"]: paint(scale=8, missing=int(export == "svg" and r["stem"] == "b01_test"),
                                     source_sha256="a" * 64, svg_sha256="b" * 64)
                    for r in data["track_b"]}
    if pages:
        totals = {name: {k: sum(p[k] for p in group.values()) for k in report.PAINT_COUNTS}
                  for name, group in pages.items()}
        write(root / "paint_8x.json", dict(scale=8, totals=totals, pages=pages))


class RoundtripReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.old, self.new, self.extra, self.out = [root / name for name in ("old", "new", "extra", "out")]
        self.manifest = root / "manifest.json"
        batch(self.old, [1, 2])
        batch(self.new, [2, 1], modern=True)

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", "-X", "utf8", report.__file__, "--baseline", self.old,
                               "--candidate", self.new, "--out", self.out, *args], capture_output=True,
                              encoding="utf-8", check=False)

    def test_cli_disjoint_reordered_manifest_groups_and_one_sided_a(self):
        batch(self.extra, [3])
        batch(self.new, [0, 3, 2, 1], modern=True, full=True)
        write(self.manifest, dict(track_b=[dict(id=sample(n)["stem"], gt_svg=sample(n)["gt_svg"]) for n in (1, 2, 3)],
                                  track_a=[dict(id="a01_test", variants=[dict(stem=sample(0)["stem"],
                                                gt_svg=sample(0)["gt_svg"], stroke_width=1.5)])]))
        proc = self.run_cli("--baseline", self.extra, "--manifest", self.manifest, "--boundaries", "1,2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("候选涂色问题图次 2× 原宽 3，2× 固定 3，8× 原宽 3，8× 固定 0", proc.stdout)
        data = report.read(self.out / "report.json")
        groups = data["groups"]
        self.assertEqual(set(groups), {"A", "B 全部", "B01–01 原始", "B02–02 开发", "B03–03 保留"})
        self.assertIsNone(groups["A"]["合计"]["baseline"])
        self.assertEqual(groups["A"]["合计"]["candidate"]["n"], 3)
        pair = groups["B 全部"]["合计"]
        self.assertEqual(pair["candidate"]["n"], 9)
        self.assertIsNone(pair["baseline"]["unique"])
        self.assertEqual(pair["baseline"]["game_paint"]["n"], 0)
        self.assertIsNone(pair["baseline"]["game_paint"]["spill"])
        self.assertEqual(pair["candidate"]["unique"], 180)
        self.assertEqual(pair["candidate"]["fixed"], 396)
        self.assertEqual(pair["candidate"]["game_paint"]["spill"], 3)
        self.assertEqual(pair["candidate"]["paint"]["split"], 3)
        self.assertEqual(pair["candidate"]["paint"]["thin"], 9)
        self.assertEqual(pair["candidate"]["paint"]["flagged"], 3)
        self.assertEqual(pair["candidate"]["svg"]["missing"], 3)
        self.assertEqual(pair["candidate"]["game_svg"]["n"], 9)
        delta = pair["regressions"]["segments"]
        self.assertEqual(delta["n"], 3)
        self.assertEqual(delta["largest"]["stem"], "b01_test")
        self.assertEqual(delta["largest"]["baseline"], 10)
        self.assertEqual(delta["largest"]["candidate"], 11)
        md = (self.out / "report.md").read_text(encoding="utf-8")
        for text in ("局部警告", "8× 原宽 漏区", "2× 固定 串色", "窄区", "—(0/9)", "只有一版"):
            self.assertIn(text, md)

    def test_failed_verdict_survives_and_selective_review_is_not_full(self):
        def fail(rows):
            rows[0].update(verdict="FAIL", fail_reasons=["失败原因"])
            rows[1].update(verdict="REJECT", fail_reasons=["拒绝原因"])
        batch(self.new, [1, 2], modern=True, change=fail)
        proc = self.run_cli()
        self.assertEqual(proc.returncode, 1, proc.stderr)
        result = report.read(self.out / "report.json")
        self.assertEqual(result["candidate_failures"], 2)
        pair = result["groups"]["B 全部"]["合计"]
        self.assertEqual(pair["candidate"]["verdicts"], {"PASS": 4, "FAIL": 1, "REJECT": 1})
        self.assertEqual(pair["candidate"]["selective_8x"], 3)
        self.assertEqual(pair["candidate"]["svg"]["n"], 0)
        self.assertEqual(pair["regressions"]["nonpass"]["n"], 2)
        text = (self.out / "report.md").read_text(encoding="utf-8")
        for value in ("失败原因", "拒绝原因", "FAIL", "REJECT", "8× 选择复核 漏区"):
            self.assertIn(value, text)

    def test_partial_coverage_is_not_a_full_total(self):
        batch(self.extra, [3], modern=True, full=True)
        batch(self.new, [1, 2, 3], modern=True, full=True)
        data = report.build_report([self.old, self.extra], self.new)
        pair = data["groups"]["B 全部"]["合计"]
        self.assertEqual(pair["baseline"]["svg"]["n"], 3)
        self.assertIsNone(pair["baseline"]["svg"]["flagged"])
        self.assertIsNone(pair["baseline"]["unique"])
        self.assertEqual(pair["baseline"]["coverage"]["unique"], 3)
        self.assertEqual(pair["paired"]["svg.thin"], 3)
        self.assertEqual(pair["candidate"]["svg"]["n"], 9)

    def test_rejects_incomparable_runs(self):
        bad_inputs = [
            ("重复题目", lambda rows: rows.append(rows[0])),
            ("缺少", lambda rows: rows.pop()),
            ("显式段", lambda rows: rows[0]["diagnostics"].update(segments=9)),
            ("cost_gt", lambda rows: rows[0]["diagnostics"]["cost"].update(gt=45)),
            ("gt_svg", lambda rows: rows[0].update(gt_svg="other/b01_test.svg")),
            ("thresholds", lambda rows: rows[0]["geometry_gate"].update(thresholds={"different": 1})),
            ("共享段", lambda rows: rows[0]["diagnostics"]["cost"].update(unique=40)),
            ("涂色区数", lambda rows: rows[0]["diagnostics"]["game_paint"].update(visible=1)),
            ("逐块记录", lambda rows: rows[0]["diagnostics"]["paint"].update(thin=2)),
            ("非法数值", lambda rows: rows[0]["diagnostics"].update(max_px=float("nan"))),
        ]
        for reason, change in bad_inputs:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                batch(self.new, [1, 2], modern=True, change=change)
                report.build_report([self.old], self.new)

    def test_rejects_overlap_wrong_manifest_and_duplicate_json_keys(self):
        with self.assertRaisesRegex(ValueError, "重叠"):
            report.build_report([self.old, self.old], self.new)
        write(self.manifest, dict(track_b=[dict(id=sample(1)["stem"], gt_svg=sample(1)["gt_svg"])]))
        proc = self.run_cli("--manifest", self.manifest)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("b02_test", proc.stderr)
        self.assertFalse(self.out.exists())
        self.manifest.write_text('{"track_b": [], "track_b": []}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSON 键重复"):
            report.build_report([self.old], self.new, self.manifest)

    def test_identical_holes_and_unmatched_batches_are_not_dropped(self):
        batch(self.new, [1])
        with self.assertRaisesRegex(ValueError, "b02_test"):
            report.build_report([self.old], self.new)
        batch(self.old, [1, 3])
        batch(self.new, [1, 3])
        with self.assertRaisesRegex(ValueError, "跳号"):
            report.build_report([self.old], self.new)

    def test_metrics_or_embedded_diagnostics_and_undefined_distance(self):
        def undefined(rows):
            rows[0]["diagnostics"].update(max_px=None, p95_px=None)
        batch(self.new, [1, 2], change=undefined)
        folder = self.new / "png_512"
        path = folder / "summary_png_512.json"
        data = report.read(path)
        for row in data["track_b"]:
            row.pop("diagnostics")
        write(path, data)
        (self.old / "png_512" / "roundtrip_metrics_png_512.json").unlink()
        pair = report.build_report([self.old], self.new)["groups"]["B 全部"]["合计"]
        self.assertIsNone(pair["candidate"]["max_px"])
        self.assertEqual(pair["candidate"]["coverage"]["max_px"], 5)
        self.assertEqual(pair["paired"]["max_px"], 5)

    def test_rejects_incomplete_or_conflicting_full_recheck_and_sidecar(self):
        batch(self.new, [1, 2], modern=True, full=True)
        path = self.new / "paint_8x.json"
        records = report.read(path)
        for reason, change in (
            ("缺少", lambda d: d["pages"]["png_512/svg"].pop("b01_test")),
            ("倍率", lambda d: d.update(scale=4)),
            ("合计", lambda d: d["totals"]["png_512/svg"].update(thin=5)),
            ("source_sha256", lambda d: d["pages"]["png_512/game_svg"]["b02_test"].update(source_sha256="d" * 64)),
            ("选择复核", lambda d: d["pages"]["png_512/svg"]["b01_test"].update(missing=0, lost=[])),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                write(path, records)
                bad = report.read(path)
                change(bad)
                write(path, bad)
                report.build_report([self.old], self.new)
        write(path, records)
        write(self.old / "png_512" / "roundtrip_metrics_png_512.json", {})
        with self.assertRaisesRegex(ValueError, "与 summary 不符"):
            report.build_report([self.old], self.new)


if __name__ == "__main__":
    unittest.main()
