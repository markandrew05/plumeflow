"""Builds the mini paper paper/Volcanic_Plume_Movement_Analysis_Paper.docx.

Format follows paper/Consolidated.docx (Bicol University CS): its title page,
BU College of Science header logo with "page | N", margins, Arial, double
spacing. The table of contents is finished: the paper is rendered with
LibreOffice, the page of every heading is read from the PDF, and the TOC is
written with those page numbers (still a Word TOC field, so Word can refresh it).

    python paper/build_paper.py

All numbers are read from the result files.
"""
import copy
import json
import os
import re
import shutil
import subprocess
import tempfile

import cv2
import matplotlib
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(ROOT, "paper", "Consolidated.docx")
OUT = os.path.join(ROOT, "paper", "Volcanic_Plume_Movement_Analysis_Paper.docx")
FIGDIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIGDIR, exist_ok=True)
plt.rcParams["font.family"] = "Arial"

TITLE = ("VOLCANIC PLUME MOVEMENT ANALYSIS: AN OPTICAL FLOW-BASED COMPUTER VISION SYSTEM "
         "FOR DETECTING, TRACKING, AND MEASURING THE ASH PLUMES OF MAYON VOLCANO")
RUNNING_HEAD = "Volcanic Plume Movement Analysis"

val = pd.read_csv(os.path.join(ROOT, "results_validation", "validation_summary.csv")).set_index("run")
A, B, C, D, E = (val.loc[k] for k in ["A_clean_full", "B_clean_no_texture_mask", "C_shaky_uncompensated",
                                       "D_shaky_ref_compensated", "E_onset_cloud_tracking"])
MS = json.load(open(os.path.join(ROOT, "results_mayon_2026-10-30", "experiment_summary.json")))
CP = MS["calibration_points"]
UC, LK, AM = MS["uncalibrated"], MS["lucas_kanade"], MS["auto_markers"]
CFG = json.load(open(os.path.join(ROOT, "configs", "mayon_2026-10-30.json")))


# ================================================================ figures ==
def _box(ax, x, y, w, h, text, fc, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=fc, ec="#2c3e50", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#2c3e50"))


def fig_pipeline(path):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
    steps = [(0.2, 5.2, "Read next frame pair\n(start, end, step)"), (2.7, 5.2, "Resize, grayscale,\nGaussian blur"),
             (5.2, 5.2, "Ash mask\n(colour model or heuristic)"), (7.7, 5.2, "Remove ignore regions"),
             (7.7, 3.7, "Farnebäck flow in a\npadded window around box"), (5.2, 3.7, "Ash AND moving\nfraction in box"),
             (2.7, 3.7, "Presence gate\n(hysteresis, adaptive)"),
             (0.2, 2.0, "No plume: statistics\n= NaN, box reset to vent;\ngo to next frame"),
             (2.7, 2.0, "Robust median over\nash, moving, textured pixels"), (5.2, 2.0, "Update tracked region\nand box; plume top"),
             (7.7, 2.0, "Calibrate, annotate,\nlog row; go to next frame"),
             (3.95, 0.35, "After last frame: smoothing, rise rate,\ngraphs, CSV, summary")]
    for x, y, t in steps:
        _box(ax, x, y, 2.1, 0.85 if y > 1 else 0.8, t, "#d5f5e3" if y < 1 else ("#fdebd0" if y < 3 else "#d6eaf8"), 8.5)
    for a, b in [((2.3, 5.62), (2.7, 5.62)), ((4.8, 5.62), (5.2, 5.62)), ((7.3, 5.62), (7.7, 5.62)),
                 ((8.75, 5.2), (8.75, 4.55)), ((7.7, 4.12), (7.3, 4.12)), ((5.2, 4.12), (4.8, 4.12)),
                 ((3.0, 3.7), (1.25, 2.85)), ((3.75, 3.7), (3.75, 2.85)), ((4.8, 2.42), (5.2, 2.42)),
                 ((7.3, 2.42), (7.7, 2.42)), ((8.75, 2.0), (6.05, 1.15))]:
        _arrow(ax, a, b)
    ax.text(1.65, 3.25, "absent", fontsize=8, color="#c0392b"); ax.text(3.85, 3.25, "present", fontsize=8, color="#117a65")
    ax.text(6.9, 1.35, "after the last frame", fontsize=8, color="#7f8c8d")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_frames(video, idx, labels, path, crop_h=None):
    cap = cv2.VideoCapture(video); ims = []
    for k, lab in zip(idx, labels):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k); _, f = cap.read()
        if crop_h: f = f[:crop_h]
        f = cv2.copyMakeBorder(f, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(f, lab, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        ims.append(f)
    cv2.imwrite(path, np.vstack([np.hstack(ims[i:i + 2]) for i in range(0, len(ims), 2)]))


F_PIPE = os.path.join(FIGDIR, "f_pipeline.png")
F_MAYON = os.path.join(FIGDIR, "f_mayon_frames.png")
F_OVER = os.path.join(ROOT, "results_mayon_2026-10-30", "experiment_overview.png")
fig_pipeline(F_PIPE)
fig_frames(os.path.join(ROOT, "results_mayon_2026-10-30", "annotated.mp4"), [27, 33, 120, 170],
           ["(a) 11:54:34, no plume in vent box", "(b) 11:54:42, plume detected", "(c) 11:56:39, column tracked",
            "(d) 11:57:47, drift toward WSW"], F_MAYON, crop_h=260)


# ================================================================ builder ==
def build(pages=None):
    """Build the document. `pages` maps heading text -> page number for the TOC."""
    doc = Document(TEMPLATE)
    body = doc.element.body
    children = list(body.iterchildren())
    sect_ps = [c for c in children if c.tag == qn("w:p") and list(c.iter(qn("w:sectPr")))]
    sp_body = copy.deepcopy(next(sect_ps[1].iter(qn("w:sectPr"))))   # Introduction section: logo header, page 1

    # header of the body: "page | N   Volcanic Plume Movement Analysis"
    rid = sp_body.find(qn("w:headerReference")).get(qn("r:id"))
    for t in doc.part.related_parts[rid].element.iter(qn("w:t")):
        if t.text and "Introduction" in t.text:
            t.text = RUNNING_HEAD
            # the template's header line is only ~1 inch wide; widen it and right-align
            hp = t.getparent()
            while hp.tag != qn("w:p"):
                hp = hp.getparent()
            ppr = hp.find(qn("w:pPr"))
            ind = ppr.find(qn("w:ind"))
            ind.set(qn("w:left"), "0")
            jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "right"); ppr.append(jc)

    # title page
    def set_text(el, text):
        p = Paragraph(el, doc); p.runs[0].text = text
        for r in p.runs[1:]:
            r.text = ""
    set_text(children[1], TITLE)
    set_text(children[8], "A Project Paper")
    set_text(children[18], "Requirements for the Course")
    set_text(children[19], "[COURSE CODE]: COMPUTER VISION")
    for i in (26, 27, 28):
        set_text(children[i], "[Surname, First Name M.]")

    # TOC anchor replaces the template's cached TOC
    toc_sdt = [c for c in children if c.tag == qn("w:sdt")][0]
    toc_anchor = OxmlElement("w:p")
    toc_sdt.addprevious(toc_anchor); body.remove(toc_sdt)

    # drop the template's chapters; the body becomes one section with sp_body
    children = list(body.iterchildren())
    start = children.index(sect_ps[0]) + 1
    for c in children[start:]:
        body.remove(c)
    body.append(sp_body)

    # ------------------------------------------------------------ kit --
    def font(run, bold=None, italic=None, size=None):
        run.font.name = "Arial"
        rpr = run._element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(a), "Arial")
        if bold is not None: run.bold = bold
        if italic is not None: run.italic = italic
        if size: run.font.size = Pt(size)

    def runs(p, text, bold=False, size=None):
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not part:
                continue
            if part.startswith("**"):
                font(p.add_run(part[2:-2]), bold=True, size=size)
            elif part.startswith("*"):
                font(p.add_run(part[1:-1]), bold=bold, italic=True, size=size)
            else:
                font(p.add_run(part), bold=bold, size=size)

    def fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first=0.5, left=0.0, ls=2.0):
        pf = p.paragraph_format
        p.alignment = align
        pf.first_line_indent = Inches(first) if first else None
        pf.left_indent = Inches(left) if left else None
        pf.line_spacing = ls
        pf.space_after = Pt(0); pf.space_before = Pt(0)

    def P(text, first=0.5):
        p = doc.add_paragraph(); fmt(p, first=first); runs(p, text)

    headings = []

    def H1(text, page_break=False):
        p = doc.add_paragraph(style="Heading 1"); font(p.add_run(text), bold=True)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.page_break_before = page_break
        p.paragraph_format.keep_with_next = True
        headings.append((1, text))

    def H2(text):
        p = doc.add_paragraph(style="Heading 2"); fmt(p, first=0); font(p.add_run(text), bold=True)
        p.paragraph_format.keep_with_next = True
        headings.append((2, text))

    def NUM(items):
        for i, t in enumerate(items, 1):
            p = doc.add_paragraph(); fmt(p, first=-0.25, left=0.75); runs(p, f"{i}.\t{t}")
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.75))

    def EQ(text, n):
        p = doc.add_paragraph(); fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first=0)
        font(p.add_run(text), italic=True); font(p.add_run(f"        ({n})"))

    counters = {"fig": 0, "tab": 0}

    def FIG(path, title, width=6.0):
        counters["fig"] += 1
        p = doc.add_paragraph(); fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, first=0, ls=1.0)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(path, width=Inches(width))
        c = doc.add_paragraph(); fmt(c, align=WD_ALIGN_PARAGRAPH.CENTER, first=0)
        runs(c, f"Figure {counters['fig']}. {title}")

    def TAB(headers, rows, title, widths):
        counters["tab"] += 1
        t = doc.add_table(rows=1, cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        b = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:space", "0"), ("w:color", "000000")):
                e.set(qn(k), v)
            b.append(e)
        t._tbl.tblPr.append(b)
        for i, h in enumerate(headers):
            pp = t.rows[0].cells[i].paragraphs[0]; fmt(pp, align=WD_ALIGN_PARAGRAPH.CENTER, first=0, ls=1.0)
            font(pp.add_run(h), bold=True, size=10)
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                pp = cells[i].paragraphs[0]
                fmt(pp, align=WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER, first=0, ls=1.0)
                runs(pp, str(v), size=10)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
        c = doc.add_paragraph(); fmt(c, align=WD_ALIGN_PARAGRAPH.CENTER, first=0)
        runs(c, f"Table {counters['tab']}. {title}")

    # ========================================================== CONTENT ==
    H1("ABSTRACT")
    P(f"Video of volcanic eruptions shows how an ash plume rises and drifts, but describing that movement by "
      f"eye is subjective. This study developed a computer vision system that detects a volcanic ash plume in "
      f"prerecorded video, decides automatically whether a plume is present, follows it with a tracking box "
      f"that starts at the vent, and measures its apparent drift and rise using Farnebäck dense optical flow. "
      f"On synthetic videos with known motion, the system recovered the plume direction within "
      f"{A.dir_MAE_deg:.1f}° and detected the eruption onset within {E.onset_detected_s - E.onset_true_s:.2f} s "
      f"with a precision of {E.presence_precision:.2f}. Applied to PHIVOLCS camera footage of the October 30, "
      f"2026 eruption of Mayon Volcano, it measured a sideways drift of about "
      f"{abs(MS['median_dx_m_s']):.0f} m/s toward the west-southwest, matching the reported direction, and a plume top that passed 3,000 m "
      f"above the vent and was still rising when it left the view. The system works in two modes: without "
      f"calibration it reports direction and relative motion only, and with a user-entered camera distance and "
      f"two marked landmarks it also reports heights and speeds in meters, which are approximate because they "
      f"depend on that distance.", first=0)
    p = doc.add_paragraph(); fmt(p, first=0)
    font(p.add_run("Keywords: "), bold=True, italic=True)
    font(p.add_run("optical flow, Farnebäck method, Lucas-Kanade, volcanic plume, object tracking, Mayon Volcano"), italic=True)

    H1("INTRODUCTION")
    P("Mayon Volcano in Albay is the most active volcano in the Philippines. The Philippine Institute of "
      "Volcanology and Seismology (PHIVOLCS) watches it through cameras at its Lignon Hill observatory, about "
      "12 kilometers south-southeast of the summit (PHIVOLCS, n.d.). On October 30, 2026, Mayon erupted at "
      "11:53 a.m.; the ash plume rose about three kilometers above the crater and was dispersed west-"
      "southwestward, and PHIVOLCS raised the volcano to Alert Level 3 (Licsi, 2026).")
    P("Footage of such eruptions is widely shared, but describing how a plume moves by watching the video is "
      "subjective and hard to repeat. Optical flow, which estimates how every pixel moves between frames, can "
      "turn that footage into numbers. A plain optical-flow measurement, however, keeps reporting motion even "
      "when no plume is present, and it confuses clouds, camera shake, and on-screen text with plume motion.")
    P("The general objective of this study is to develop and evaluate a computer vision system that detects, "
      "tracks, and measures the apparent movement of a volcanic ash plume in prerecorded video. Specifically, "
      "it aims:")
    NUM(["To detect ash and decide automatically whether a plume is present in each frame;",
         "To track the plume from the vent and measure the height of its top;",
         "To estimate the plume's drift and rise with Farnebäck dense optical flow (compared with Lucas-Kanade "
         "sparse flow), reporting direction alone or, when the camera distance is given, approximate real "
         "units; and",
         "To evaluate the system on synthetic videos with known motion and on PHIVOLCS footage of the "
         "October 30, 2026 Mayon eruption."])
    P("The study covers daytime footage from a fixed camera. Results are apparent motion (direction only) "
      "unless the user supplies the camera distance, and even then heights and speeds are estimates from a "
      "single camera. The system does not predict eruptions or replace official PHIVOLCS advisories.")

    H1("REVIEW OF RELATED LITERATURE")
    H2("Visual Monitoring of Volcanic Plumes")
    P("Plume height, drift, and rise depend on eruption conditions and the surrounding wind (Sparks et al., "
      "1997; Woods, 1988), and they are key inputs to ash-dispersion models (Mastin et al., 2009). Patrick "
      "(2007) measured the rise and spreading of about 150 plumes at Stromboli with a thermal camera, and "
      "Valade et al. (2014) built Plume Ascent Tracker, MATLAB software that separates a plume from its "
      "background with user-tuned filters and tracks its ascent. Both relied on thermal imagery and focused "
      "on the plume's outline and top.")
    H2("Optical Flow and Its Use on Plumes")
    P("Horn and Schunck (1981) and Lucas and Kanade (1981) laid the foundations of optical flow. Farnebäck "
      "(2003) approximated each pixel neighborhood with a polynomial to obtain a dense flow field, a method "
      "available in OpenCV (Bradski, 2000); benchmarks with known ground truth (Baker et al., 2011) and deep "
      "methods such as RAFT (Teed & Deng, 2020) followed. Peters et al. (2015) found that the Farnebäck method "
      "measures volcanic gas-plume speed in SO2-camera images better than cross-correlation, while Gliß et al. "
      "(2018) showed that optical flow fails in low-contrast parts of a plume and underestimates its speed.")
    H2("Detection, Tracking, and Camera Motion")
    P("Colour histograms can locate a target by back-projecting the likelihood that each pixel's colour "
      "belongs to it (Swain & Ballard, 1991), and phase correlation estimates the shift of a whole image, "
      "which can be used to remove camera shake (Kuglin & Hines, 1975).")
    H2("Synthesis and Research Gap")
    P("Existing plume tools depend on thermal or ultraviolet cameras, licensed software, or manual thresholds, "
      "and track either the plume boundary or its internal motion. No simple tool for ordinary video tells when "
      "a plume is absent, separates it from clouds, and combines internal motion with plume-top tracking. This "
      "study fills that gap and tests the result against an official PHIVOLCS report of a local eruption.")

    H1("METHODOLOGY")
    P("The system was built in Python with OpenCV and packaged as plumeflow, usable through a Google Colab "
      "notebook or the command line. Figure 1 shows the processing done for each analyzed pair of frames.")
    FIG(F_PIPE, "Processing Pipeline of the System", 5.1)
    H2("Data")
    P("Two kinds of video were used. Synthetic videos, generated by the researchers, show textured ash puffs "
      "rising from a vent with a programmed wind that reverses halfway; variants add two-pixel camera shake, a "
      "delayed eruption onset, and a white cloud beside the plume. Their true motion, onset, and plume top are "
      "known exactly. The real footage is the PHIVOLCS Lignon Hill camera segment of the October 30, 2026 "
      f"eruption from a news report (INQUIRER.net, 2026). Its on-screen timestamps showed "
      f"{CFG['calibration']['seconds_per_frame']} seconds of real time per frame, and because the camera faces "
      "north-northwest, movement to the left of the screen corresponds to the west-southwest.")
    H2("Ash Detection and Plume-Present Check")
    P("The detector learns Lab colour histograms of ash samples (H_ash) and of plume-free frames (H_bg) and "
      "gives each pixel colour c the probability")
    EQ("P(ash | c) = H_ash(c) / (H_ash(c) + H_bg(c))", 1)
    P(f"Pixels above {CFG['detection']['probability_threshold']} form the ash mask. In each frame, the share of "
      "the box that is both ash and moving decides whether a plume is present, using a hysteresis gate whose "
      "thresholds are raised above the false-alarm level measured on plume-free frames. When no plume is "
      "present, no measurements are recorded and the frame is labeled \"NO PLUME DETECTED\".", first=0)
    H2("Motion Estimation and Tracking")
    P("Farnebäck optical flow gives each pixel a horizontal displacement u and a vertical displacement v. "
      "Following Gliß et al. (2018), only ash pixels that move and have enough texture are summarized, using "
      "the median:")
    EQ("Δx = median(u),   Δy_up = −median(v),   θ = atan2(Δy_up, Δx)", 2)
    P("where θ = 90° means upward and 180° leftward. The tracker carries the plume region forward with the "
      "flow, lets it grow by at most three pixels per step so that it cannot absorb touching clouds, and always "
      "adds new ash leaving the vent. The highest row of the region is the plume top, flagged as a lower bound "
      "once it leaves the view. Camera shake, when present, is removed with phase correlation.", first=0)
    H2("Calibration: Two Modes")
    P("The system has two modes. Without calibration, it reports only the direction of motion, the share of "
      "the box that is ash, and whether a plume is present; no heights or speeds are given, because pixels "
      "alone cannot be converted to meters. With calibration, the user enters the distance D from the camera "
      "to the volcano and marks two points on the volcano's outline: the summit and the foot of a slope, whose "
      "elevations are known. A pinhole camera model then gives the scale. If the summit and foot are at "
      "elevations z_s and z_f, the camera is at elevation z_c, and they appear at image rows y_s and y_f, "
      "their angles above the horizon are")
    EQ("a_s = atan((z_s − z_c) / D),   a_f = atan((z_f − z_c) / D)", 3)
    P("and the camera's pixels per degree and the row of the horizon follow from the two rows:", first=0)
    EQ("k = (y_f − y_s) / (a_s − a_f),   y_horizon = y_s + a_s · k", 4)
    P(f"One pixel then spans D · tan(1° / k) meters at the volcano, about {MS['metres_per_pixel']:.1f} meters "
      f"for the Mayon clip, where D = 12 km, the summit (2,462 m) was marked at image row {CP['summit'][1]} and "
      f"the foot of the flank (149 m, taken as the camera's elevation) at row {CP['foot'][1]}. The two points are suggested automatically by tracing the volcano's "
      "outline against the sky (colour edges, followed column by column), and the user can drag them when the "
      "outline is hidden by cloud or trees. The distance is the largest source of error: heights and speeds "
      "scale directly with it, so a 20 percent error in D gives a 20 percent error in meters.")
    H2("Software and Evaluation")
    P("The analysis runs from a local web page built with the Python standard library and a vanilla "
      "JavaScript interface. The user picks a video, boxes the vent (or lets the system find it from moving "
      "ash), chooses Farnebäck, Lucas-Kanade, or both side by side, and receives an annotated video, summary "
      "values, charts over time, and CSV files. Lucas-Kanade follows sparse corner points and is faster, "
      "while Farnebäck measures every ash pixel; the Compare option runs both on the same footage. The "
      "synthetic videos were scored by direction error, speed ratio, presence precision and recall, onset "
      "time, and plume-top error. The Mayon results were compared with the PHIVOLCS report, and a cloud-only "
      "region was analyzed to check that the plume measurements were not simply the background wind.")

    H1("RESULTS AND DISCUSSION")
    H2("Synthetic Validation")
    TAB(["Test", "Direction error (°)", "Speed ratio", "Other results"],
        [["Clean video", f"{A.dir_MAE_deg:.1f}", f"{A.speed_ratio_median:.2f}", "-"],
         ["No texture filter", f"{B.dir_MAE_deg:.1f}", f"{B.speed_ratio_median:.2f}", "speed underestimated"],
         ["Camera shake", f"{C.dir_MAE_deg:.1f}", f"{C.speed_ratio_median:.2f}", "-"],
         ["Shake compensated", f"{D.dir_MAE_deg:.1f}", f"{D.speed_ratio_median:.2f}", "-"],
         ["Onset + cloud + tracking", f"{E.dir_median_AE_deg:.1f} (median)", f"{E.speed_ratio_median:.2f}",
          f"onset {E.onset_detected_s:.2f} s (true {E.onset_true_s:.2f} s); precision {E.presence_precision:.2f}, "
          f"recall {E.presence_recall:.2f}; top error {E.top_y_median_abs_err_px:.0f} px"]],
        "Results on Synthetic Videos", [1.6, 1.0, 0.8, 2.6])
    P(f"Table 1 shows that the system recovered the known direction within {A.dir_MAE_deg:.1f}° on clean "
      f"video. Without the texture filter the speed dropped to {B.speed_ratio_median:.2f} of the truth, "
      f"confirming the low-contrast bias reported by Gliß et al. (2018). Two pixels of camera shake raised the "
      f"error to {C.dir_MAE_deg:.1f}°, and compensation reduced it to {D.dir_MAE_deg:.1f}°. With the full "
      f"system, no plume was reported before the eruption, the onset was found "
      f"{E.onset_detected_s - E.onset_true_s:.2f} s late, the plume top was tracked within "
      f"{E.top_y_median_abs_err_px:.0f} pixels, and the box never absorbed the neighboring cloud.")
    H2("Mayon Eruption of October 30, 2026")
    FIG(F_MAYON, "Annotated Output on the PHIVOLCS Lignon Hill Camera Footage", 6.0)
    TAB(["Measure", "PHIVOLCS report", "System result"],
        [["Onset", "11:53 a.m.", f"plume first detected {MS['first_plume_clock']}"],
         ["Drift direction", "west-southwest",
          f"sideways drift to the left of the screen (west-southwest); overall heading {MS['mean_direction_deg']:.0f}° "
          f"(up and left, 90° = up, 180° = left)"],
         ["Plume height", "about 3,000 m above the crater",
          f"passed 3,000 m at {MS['top_passed_3000m_clock']}; still rising at {MS['plume_top_left_frame_clock']} "
          f"when it left the view (about {MS['max_plume_top_m_above_vent']:,.0f} m, approximate)"],
         ["Sideways drift speed", "-", f"about {abs(MS['median_dx_m_s']):.1f} m/s"],
         ["Upward flow speed", "-", f"about {MS['median_up_m_s']:.1f} m/s"],
         ["Plume-top rise rate", "-", f"about {MS['median_top_rise_m_s']:.0f} m/s"]],
        "Comparison with the PHIVOLCS Report (Calibrated Mode, Farnebäck)", [1.4, 1.7, 2.9])
    auto_h = MS['max_plume_top_m_above_vent'] * AM['metres_per_pixel'] / MS['metres_per_pixel']
    P(f"The footage was analyzed with the settings of the web application: a camera distance of 12 km and the "
      f"summit and foot marked as described in the methodology, which gave {MS['metres_per_pixel']:.1f} meters "
      f"per pixel. As shown in Figures 2 and 3 and Table 2, the system reported no plume until the column cleared "
      f"the cloud bank, then followed it as it rose and bent to the left. The plume drifted sideways toward the "
      f"west-southwest at about {abs(MS['median_dx_m_s']):.1f} m/s, matching PHIVOLCS, while it rose, so its "
      f"overall heading was {MS['mean_direction_deg']:.0f}°, between straight up and pure sideways drift. "
      f"The upward flow speed of about {MS['median_up_m_s']:.0f} m/s agrees with the plume-top rise of about "
      f"{MS['median_top_rise_m_s']:.0f} m/s, so the two measures support each other. The plume top passed 3,000 "
      f"meters above the vent, and the highest value, about {MS['max_plume_top_m_above_vent']:,.0f} meters, "
      f"is above the reported 3,000 meters. Two reasons are likely: the plume kept rising after the moment "
      f"PHIVOLCS reported, and a single camera at an estimated distance carries an uncertainty of roughly 10 to "
      f"15 percent or more. A cloud-only region drifted left as well ({MS['cloud_only_direction_deg']:.0f}°, "
      f"almost purely sideways), showing that one regional wind carried both; the plume, however, also rose.")
    P(f"Three further runs on the same footage show what the settings change. Without calibration, the "
      f"system gave a heading of {UC['mean_direction_deg']:.0f}° and no heights or speeds, so the direction "
      f"does not depend on the camera distance. Lucas-Kanade sparse flow gave {LK['mean_direction_deg']:.0f}° "
      f"and a sideways drift of {abs(LK['median_dx_m_s']):.1f} m/s, close to the Farnebäck result, and ran "
      f"about {LK['processing_steps_per_s'] / MS['processing_steps_per_s']:.1f} times faster. Finally, the "
      f"automatic marker finder judged this scene low confidence (the outline is partly hidden by cloud and "
      f"trees), and its guessed foot would have given {AM['metres_per_pixel']:.0f} meters per pixel and a "
      f"height near {auto_h:,.0f} meters. The height is therefore only as good as the two marked points and "
      f"the distance, and it is best read as the right order of magnitude rather than a precise measurement.")
    FIG(F_OVER, "Direction, Speed, and Plume-Top Height of the Mayon Plume", 6.0)
    P("The main limitations are that colour cannot always separate ash from shaded clouds, so the box widened "
      "onto clouds after the plume left the view; that ash appearing at the vent makes single-frame directions "
      "noisy; that the calibration rests on an estimated camera distance and on two marked points, so heights "
      "and speeds in meters are approximate (the distances used for the other volcanoes, such as Kanlaon and "
      "Taal, are rough estimates until the camera positions are confirmed); and that only one eruption has an "
      "official reference to compare against.")

    H1("CONCLUSION AND RECOMMENDATIONS")
    P("The study showed that dense optical flow, combined with ash detection, a plume-present check, and "
      "vent-seeded tracking, can turn ordinary eruption footage into reliable measurements of plume direction, "
      "drift, and rise. The system matched the known motion of synthetic plumes and agreed with the PHIVOLCS "
      "report of the October 30, 2026 Mayon eruption on drift direction, and it placed the plume height in "
      "the right range. Direction is reliable without any calibration; heights and speeds in meters are "
      "approximate and depend on the camera distance supplied.")
    P("Future work should use learning-based plume segmentation to separate ash from clouds, compare the "
      "Farnebäck method with deep optical flow such as RAFT, obtain exact camera positions from PHIVOLCS so "
      "the distance no longer has to be estimated, and evaluate more eruptions with several human annotators.")

    H1("REFERENCES", page_break=True)
    for r in [
        "Baker, S., Scharstein, D., Lewis, J. P., Roth, S., Black, M. J., & Szeliski, R. (2011). A database and evaluation methodology for optical flow. *International Journal of Computer Vision, 92*(1), 1–31. https://doi.org/10.1007/s11263-010-0390-2",
        "Bradski, G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools, 25*(11), 120–125.",
        "Farnebäck, G. (2003). Two-frame motion estimation based on polynomial expansion. In J. Bigun & T. Gustavsson (Eds.), *Image Analysis: SCIA 2003* (Lecture Notes in Computer Science, Vol. 2749, pp. 363–370). Springer. https://doi.org/10.1007/3-540-45103-X_50",
        "Gliß, J., Stebel, K., Kylling, A., & Sudbø, A. (2018). Improved optical flow velocity analysis in SO2 camera images of volcanic plumes – implications for emission-rate retrievals investigated at Mt Etna, Italy and Guallatiri, Chile. *Atmospheric Measurement Techniques, 11*(2), 781–801. https://doi.org/10.5194/amt-11-781-2018",
        "Horn, B. K. P., & Schunck, B. G. (1981). Determining optical flow. *Artificial Intelligence, 17*(1–3), 185–203. https://doi.org/10.1016/0004-3702(81)90024-2",
        "INQUIRER.net. (2026, October 30). *Mayon Volcano erupts; alert level raised to 3* [Video]. YouTube. https://www.youtube.com/watch?v=hVBZxOmicto",
        "Kuglin, C. D., & Hines, D. C. (1975). The phase correlation image alignment method. In *Proceedings of the IEEE International Conference on Cybernetics and Society* (pp. 163–165). IEEE.",
        "Licsi, A. (2026, October 30). Mayon Volcano erupts; PHIVOLCS raises Alert Level 3. *PhilSTAR L!fe*. https://philstarlife.com/news-and-views/662611-mayon-volcano-erupts-phivolcs-raises-alert-level-3",
        "Lucas, B. D., & Kanade, T. (1981). An iterative image registration technique with an application to stereo vision. In *Proceedings of the 7th International Joint Conference on Artificial Intelligence* (Vol. 2, pp. 674–679).",
        "Mastin, L. G., Guffanti, M., Servranckx, R., Webley, P., Barsotti, S., Dean, K., Durant, A., Ewert, J. W., Neri, A., Rose, W. I., Schneider, D., Siebert, L., Stunder, B., Swanson, G., Tupper, A., Volentik, A., & Waythomas, C. F. (2009). A multidisciplinary effort to assign realistic source parameters to models of volcanic ash-cloud transport and dispersion during eruptions. *Journal of Volcanology and Geothermal Research, 186*(1–2), 10–21. https://doi.org/10.1016/j.jvolgeores.2009.01.008",
        "Patrick, M. R. (2007). Dynamics of Strombolian ash plumes from thermal video: Motion, morphology, and air entrainment. *Journal of Geophysical Research: Solid Earth, 112*(B6), B06202. https://doi.org/10.1029/2006JB004387",
        "Peters, N., Hoffmann, A., Barnie, T., Herzog, M., & Oppenheimer, C. (2015). Use of motion estimation algorithms for improved flux measurements using SO2 cameras. *Journal of Volcanology and Geothermal Research, 300*, 58–69. https://doi.org/10.1016/j.jvolgeores.2014.08.031",
        "Philippine Institute of Volcanology and Seismology. (n.d.). *Mayon Volcano fact sheet*. Retrieved November 15, 2026, from https://www.oocities.org/yosemite/3712/gmayonfacts.html",
        "Sparks, R. S. J., Bursik, M. I., Carey, S. N., Gilbert, J. S., Glaze, L. S., Sigurdsson, H., & Woods, A. W. (1997). *Volcanic plumes*. John Wiley & Sons.",
        "Swain, M. J., & Ballard, D. H. (1991). Color indexing. *International Journal of Computer Vision, 7*(1), 11–32. https://doi.org/10.1007/BF00130487",
        "Teed, Z., & Deng, J. (2020). RAFT: Recurrent all-pairs field transforms for optical flow. In *Computer Vision – ECCV 2020* (Lecture Notes in Computer Science, Vol. 12347, pp. 402–419). Springer. https://doi.org/10.1007/978-3-030-58536-5_24",
        "Valade, S. A., Harris, A. J. L., & Cerminara, M. (2014). Plume Ascent Tracker: Interactive Matlab software for analysis of ascending plumes in image data. *Computers & Geosciences, 66*, 132–144. https://doi.org/10.1016/j.cageo.2013.12.015",
        "Woods, A. W. (1988). The fluid dynamics and thermodynamics of eruption columns. *Bulletin of Volcanology, 50*(3), 169–193. https://doi.org/10.1007/BF01079681",
    ]:
        p = doc.add_paragraph(); fmt(p, first=-0.5, left=0.5); runs(p, r)

    # ================================================== table of contents ==
    # A Word TOC field whose cached result is the finished list (dot leaders + page numbers).
    def field_run(kind, instr=None):
        r = OxmlElement("w:r")
        if kind == "instr":
            t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = instr; r.append(t)
        else:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r.append(fc)
        return r

    toc_ps = []
    for i, (level, text) in enumerate(headings):
        el = OxmlElement("w:p"); toc_anchor.addprevious(el); p = Paragraph(el, doc)
        fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, first=0, left=0.0 if level == 1 else 0.4, ls=1.5)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(6.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        if i == 0:
            for k, ins in (("begin", None), ("instr", ' TOC \\o "1-2" \\h \\z \\u '), ("separate", None)):
                p._p.append(field_run(k, ins))
        small = {"of", "and", "the", "in", "on", "for", "to", "a"}
        label = " ".join(w.lower() if (j and w.lower() in small) else w.capitalize()
                         for j, w in enumerate(text.lower().split())) if level == 1 else text
        font(p.add_run(label), bold=(level == 1))
        font(p.add_run("\t" + str((pages or {}).get(text, "0"))), bold=(level == 1))
        toc_ps.append(p)
    toc_ps[-1]._p.append(field_run("end"))
    body.remove(toc_anchor)

    doc.save(OUT)
    return headings


# ============================================================ pagination ==
def find_soffice():
    for c in ("soffice", "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if shutil.which(c) or os.path.exists(c):
            return shutil.which(c) or c
    return None


def heading_pages(headings):
    """Render with LibreOffice and return ({heading: printed page number}, total pdf pages)."""
    from pypdf import PdfReader
    tmp = tempfile.mkdtemp()
    subprocess.run([find_soffice(), "--headless", "--convert-to", "pdf", "--outdir", tmp, OUT],
                   check=True, capture_output=True, timeout=300)
    pdf = os.path.join(tmp, os.path.basename(OUT).replace(".docx", ".pdf"))
    texts = [re.sub(r"\s+", " ", (pg.extract_text() or "")) for pg in PdfReader(pdf).pages]
    first_body = next(i for i, t in enumerate(texts) if "ABSTRACT" in t and "Keywords" in t)
    pages, start = {}, first_body
    for _, h in headings:
        for i in range(start, len(texts)):
            if h in texts[i]:
                pages[h] = i - first_body + 1
                start = i
                break
    shutil.copy(pdf, OUT.replace(".docx", ".pdf"))
    return pages, len(texts)


if __name__ == "__main__":
    heads = build()
    if find_soffice():
        pages, n = heading_pages(heads)
        build(pages)
        pages2, n = heading_pages(heads)     # confirm the finished TOC did not shift anything
        if pages2 != pages:
            build(pages2)
            pages2, n = heading_pages(heads)
        print("TOC pages:", pages2)
        print("PDF pages:", n, "->", OUT.replace(".docx", ".pdf"))
    else:
        print("LibreOffice not found: TOC page numbers are placeholders (0).")
    print("wrote", OUT)
