// Builds PreLab_Proposal_BreathComm.docx (run from the scratch folder that has `docx` installed:
//   node build_docx.js <proposal_dir>)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, LevelFormat, Footer, PageNumber, PageBreak,
  TabStopType,
} = require("docx");

const DIR = process.argv[2];
const FIG = (f) => path.join(DIR, "figures", f);
const W = 10080; // content width (DXA), US Letter with 0.75" margins
const FONT = "Calibri";
const ACCENT = "1F4E79";

// ------------------------------------------------------------------ helpers
// inline markup: **bold**  and  __italic__
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|__[^_]+__)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const s = m[0];
    if (s.startsWith("**")) out.push(new TextRun({ text: s.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: s.slice(2, -2), italics: true, ...base }));
    last = m.index + s.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text, opts.run || {}), spacing: { after: 120, line: 276 }, ...opts.para });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(t), spacing: { after: 60, line: 264 } });
const N = (t) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(t), spacing: { after: 60, line: 264 } });
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

// colour-keyed paragraph: segs = [[key, text], ...]
const FILL = {
  hook: "FFF2CC", known: "DDEBF7", unknown: "FCE4D6", need: "E2EFDA",
  goal: "FFF2CC", rationale: "DDEBF7", objective: "FCE4D6", hypothesis: "E2EFDA",
  title: "FFF2CC", strategy: "DDEBF7", outcome: "E2EFDA",
};
function keyed(segs) {
  const children = [];
  segs.forEach(([k, t], i) => {
    const r = runs(t + (i < segs.length - 1 ? " " : ""), { shading: { type: ShadingType.CLEAR, fill: FILL[k], color: "auto" } });
    children.push(...r);
  });
  return new Paragraph({ children, spacing: { after: 140, line: 288 } });
}
function colorKey(items) {
  const children = [new TextRun({ text: "Color key:  ", bold: true, size: 18 })];
  items.forEach(([k, label]) => {
    children.push(new TextRun({ text: ` ${label} `, size: 18, shading: { type: ShadingType.CLEAR, fill: FILL[k], color: "auto" } }));
    children.push(new TextRun({ text: "   ", size: 18 }));
  });
  return new Paragraph({ children, spacing: { after: 160 } });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(widths, rows, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0 && opts.header !== false,
      children: r.map((cell, ci) => {
        const isHead = ri === 0 && opts.header !== false;
        const fill = isHead ? "D9E2F3" : (opts.firstColFill && ci === 0 ? "F2F2F2" : "FFFFFF");
        const paras = (Array.isArray(cell) ? cell : [cell]).map((t) =>
          new Paragraph({ children: runs(String(t), { bold: isHead || undefined, size: opts.size || 19 }), spacing: { after: 40 } }));
        return new TableCell({
          borders, width: { size: widths[ci], type: WidthType.DXA },
          shading: { fill, type: ShadingType.CLEAR, color: "auto" },
          margins: { top: 60, bottom: 60, left: 100, right: 100 },
          children: paras,
        });
      }),
    })),
  });
}
function callout(lines, fill = "EEF3FA") {
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: [W],
    rows: [new TableRow({ children: [new TableCell({
      borders: { top: { style: BorderStyle.SINGLE, size: 12, color: ACCENT }, bottom: border, left: border, right: border },
      width: { size: W, type: WidthType.DXA }, shading: { fill, type: ShadingType.CLEAR, color: "auto" },
      margins: { top: 120, bottom: 120, left: 180, right: 180 },
      children: lines.map((t) => new Paragraph({ children: runs(t, { size: 20 }), spacing: { after: 80, line: 264 } })),
    })] })],
  });
}
function pngSize(file) {
  const b = fs.readFileSync(file);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}
function figure(file, widthIn, caption) {
  const [w, h] = pngSize(file);
  const px = widthIn * 96;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: Math.round(px), height: Math.round(px * h / w) },
        altText: { title: path.basename(file), description: caption.slice(0, 200), name: path.basename(file) } })] }),
    new Paragraph({ children: runs(caption, { size: 18 }), spacing: { after: 200, line: 252 } }),
  ];
}
const spacer = () => new Paragraph({ children: [], spacing: { after: 80 } });

// ------------------------------------------------------------------ content
const C = [];

// ---- title block
C.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 60 },
  children: [new TextRun({ text: "PRE-LAB PROPOSAL  |  EMG MODULE", size: 20, color: "7F7F7F", bold: true })] }));
C.push(new Paragraph({ spacing: { after: 120 }, children: [new TextRun({
  text: "Breath-Coded Communication: Decoding Voluntary Breathing Commands from Surface EMG and ECG",
  size: 40, bold: true, color: ACCENT })] }));
C.push(P("A feasibility study in healthy adults toward an airflow-free communication interface for stroke survivors with severe speech impairment", { run: { italics: true, size: 24, color: "404040" } }));
C.push(P("**Team:** [Name 1], [Name 2], [Name 3], [Name 4]     **Course / section:** [BMED xxxx]     **Date:** October 2026", { run: { size: 20 } }));
C.push(spacer());

C.push(callout([
  "**Proposal at a glance**",
  "**Problem.** Stroke survivors with anarthria, severe dysarthria or locked-in syndrome may be unable to speak, write or point. Breathing is often still under voluntary control, but current breath-based interfaces need an airflow sensor at the nose or mouth.",
  "**Objective.** In 15 healthy adults, measure how well chest-surface EMG and ECG (no airflow sensor) recover the depth and duration of voluntary breaths, and how many distinct three-breath commands they can classify on held-out trials. A spirometer serves as the independent reference.",
  "**Central hypothesis.** Combining parasternal-intercostal EMG with ECG-derived respiratory features will track instructed breath depth and duration (r ≥ 0.6 vs. spirometry) and will classify at least six commands with ≥ 80% held-out accuracy, outperforming either signal alone.",
  "**Aim 1:** signal-vs-spirometer agreement for single breaths.   **Aim 2:** number of reliably decodable commands (vocabulary size).",
  "**Platform (already built).** Arduino Uno acquisition (spirometer + AD8232 ECG + MyoWare EMG at 1 kHz) and our BreathComm app, which displays a scrolling target (gray) over the live breath (green) and records every trial with event markers.",
  "**Preliminary data.** On an open dataset (8 adults, spirometer + chest EMG recorded together; ECG derived from the same electrode), ECG + EMG reconstructed the spirometer volume waveform at r = 0.64 \u00b1 0.17, better than EMG alone (0.53) or ECG alone (0.42); the combination was better in 8 of 8 subjects (p = 0.008).",
]));
C.push(spacer());

C.push(H2("How this document maps to the grading rubric"));
C.push(table([3900, 3780, 2400], [
  ["Rubric criterion", "Where it is addressed", "Suggested slide(s)"],
  ["BME relevance & physiological justification (2 pts)", "§1.1–1.4: clinical need, mechanisms, effect of stroke, preliminary data", "2 (Knowledge Gap)"],
  ["Clear, addressable overall objective (1)", "§2: long-term goal, measurable objective", "3 (Proposed Solution)"],
  ["≥ 2 correctly structured specific aims (1)", "§3: Aim 1, Aim 2 (+ exploratory 2b)", "4 (Specific Aims)"],
  ["Testable hypotheses with IV & DV (1)", "§2 central hypothesis; §3 sub-hypotheses; Table 2 (variables)", "3, 4, 6, 8"],
  ["Experimental design: hardware, software, mechanisms (1.5)", "§4.2–4.6, Figs M1, M3, M4", "5, 7 (Methods: setup)"],
  ["Timing/order, statistics, power analysis (1)", "§4.5 protocol & Fig M2; §4.7 statistics; §4.8 power", "6–8"],
  ["Mock-up figure per aim with statistics (1.5)", "§5: Fig 1 (Aim 1), Fig 2 (Aim 2)", "9–10 (Expected Results)"],
  ["Figures labeled with units (1)", "All axes carry variable + unit; stats on panels and in captions", "9–10"],
  ["Organization, participation, rehearsal, timing", "§7: slide outline, speaker split, timing, likely questions", "all"],
], { firstColFill: true }));

// ================================================================ 1 BACKGROUND
C.push(H1("1. Background"));
C.push(H2("1.1 Specific-aims narrative: the gap"));
C.push(keyed([
  ["hook", "More than 795,000 people in the United States have a stroke every year [1], and about 87% of these are ischemic [2]. After ischemic stroke, roughly one in four survivors has dysarthria and about one in six has aphasia [3]. The most severely affected, with anarthria or locked-in syndrome, cannot say “yes”, “no” or “I am in pain”, and often cannot reliably point or blink either."],
  ["known", "Breathing remains a candidate output channel because it is under dual control: an automatic brainstem rhythm and a separate voluntary cortical drive. Voluntary modulation of breathing can carry messages: a nasal-pressure “sniff controller” allowed a patient with post-stroke locked-in syndrome to write text [4]. Inspiratory muscle activity can be recorded non-invasively with surface EMG over the parasternal intercostals [5], and breathing also leaves a signature on the ECG. Respiratory sinus arrhythmia (RSA) speeds the heart during inspiration [6], and chest and heart-axis motion modulates QRS amplitude, which is the basis of ECG-derived respiration [7, 8]."],
  ["unknown", "Existing breath interfaces depend on airflow sensors (nasal cannula, mouthpiece) that need a seal or a clear nasal airway, which facial weakness makes difficult. ECG-derived respiration has been validated mainly for respiratory __rate__, not for breath-by-breath __depth__ and __duration__ of deliberately shaped breaths. It is therefore unknown whether chest-surface EMG and ECG, from electrodes already used for bedside monitoring, carry enough information to decode voluntary breathing commands, and how many distinct commands they can support."],
  ["need", "A validated, airflow-free method that turns voluntary breathing patterns into discrete commands is needed. The logical next step is to establish, in healthy adults with a spirometer as ground truth, how accurately EMG and ECG recover breath depth and duration and how large a command vocabulary they support. This is the evidence required before any patient study."],
]));
C.push(colorKey([["hook", "Hook"], ["known", "What is known"], ["unknown", "What is unknown"], ["need", "Critical need"]]));

C.push(H2("1.2 Clinical need and BME relevance"));
C.push(B("**Target users.** Stroke survivors with intact comprehension who cannot speak or write: anarthria or severe dysarthria, and locked-in syndrome after ventral-pontine stroke. Patients with receptive (Wernicke-type) aphasia are not target users, because selecting a word requires understanding it."));
C.push(B("**Gap in current assistive communication.** Eye-gaze boards and switch scanners need reliable eye or limb movement. EEG brain–computer interfaces need long setup and expert support. The sniff controller [4] needs a nasal cannula and soft-palate control."));
C.push(B("**Engineering opportunity.** ECG electrodes are already on almost every acute-stroke patient for cardiac monitoring. A low-cost, airflow-free decoder that adds one EMG channel to existing chest electrodes could become a bedside communication aid with no mouthpiece or cannula."));
C.push(B("**What BME contributes.** Analog front ends (instrumentation amplifiers, filtering), embedded acquisition (Arduino, timer-driven sampling), real-time visual biofeedback, signal processing (ECG-derived respiration, EMG envelopes, artifact removal) and pattern classification, validated against a reference instrument."));

C.push(H2("1.3 Physiological justification"));
C.push(table([2300, 7780], [
  ["Mechanism", "Physiology and why it matters for this experiment"],
  ["Voluntary vs. automatic breathing", "Automatic rhythm is generated in the medulla (pre-Bötzinger complex) and modulated by the pons. Voluntary breathing comes from motor cortex via corticospinal/corticobulbar fibres to phrenic (C3–C5) and intercostal motoneurons, bypassing the brainstem generator. **A breathing-command interface relies on the voluntary pathway.**"],
  ["Inspiratory muscles → EMG", "The diaphragm and the parasternal intercostals are the primary inspiratory muscles. Parasternal intercostal activity is obligatory and graded with inspiratory effort, and accessory muscles (sternocleidomastoid, scalenes) join at large volumes. Surface EMG amplitude reflects motor-unit recruitment and firing rate, so **the EMG burst area should scale with breath depth and the burst duration should match inspiratory time (Tᵢ)**."],
  ["Heart–lung coupling → ECG (neural)", "Inspiration briefly inhibits cardiac vagal outflow, so heart rate rises during inspiration and falls during expiration (RSA). RSA amplitude increases with tidal volume and with slower breathing [6], so **ΔHR within a breath carries depth and duration information**. The response lags breathing by about 1–2 s, which our feature windows account for."],
  ["Heart–lung coupling → ECG (mechanical)", "Lung inflation changes thoracic impedance and rotates the heart’s electrical axis, which modulates R-wave amplitude and QRS area, and electrode motion adds baseline wander [7, 8]. **R-amplitude modulation tracks lung volume almost instantaneously**, complementing the lagged RSA."],
  ["Why combine EMG and ECG", "EMG measures neural __drive__ (timing, effort) and ECG reflects the volume and autonomic __consequences__ of the breath, so their information is complementary. The ECG R-peaks also serve as the reference for removing cardiac artifact from the chest EMG."],
  ["How stroke can affect this", "Hemispheric stroke can reduce voluntary (cortical) drive to the contralateral hemidiaphragm while automatic breathing is preserved [9]. Respiratory-muscle weakness and reduced volitional breathing control are therefore possible. **Implications:** (i) this first study uses healthy adults to set the achievable decoding ceiling; (ii) future patient studies will screen voluntary breathing with the same calibration screen, place EMG on the non-paretic side (or bilaterally), and scale targets to each patient’s own calibrated baseline, as the app already does."],
]));

// ================================================================ 2 SOLUTION
C.push(H2("1.4 Preliminary data: rebuilding the spirometer trace from ECG + EMG"));
C.push(P("To test our core assumption before collecting our own data, we analyzed the only open dataset we found with a spirometer and respiratory-muscle EMG recorded at the same time [18]: 8 healthy adults (23\u201330 y), airflow from a flow-head spirometer and diaphragm surface EMG (lowest right intercostal space), both sampled at 2 kHz, during alternating deep and normal breaths (about 6.4 min per person). The dataset has no separate ECG lead, but the heart\u2019s QRS complexes are clearly visible in the EMG channel, so we derived the ECG from the same electrode (5\u201340 Hz band; R-peaks \u2192 heart rate and R-wave amplitude) and took the EMG envelope from the 30\u2013450 Hz band with the QRS complexes blanked out. This is the processing planned in \u00a74.6."));
C.push(P("**Analysis.** A ridge regression (linear regression with a penalty against overfitting) mapped 3 s of feature history to spirometer volume. It was trained and tested within each person using blocked 5-fold cross-validation, so every prediction was made on a stretch of data the model had not seen. As a control, the same pipeline was rerun with the features shifted out of sync with the breathing, which should give no relationship (chance level)."));
C.push(P("**Table 1.** Reconstruction of spirometer volume on held-out data (mean \u00b1 SD, 8 subjects).", { run: { size: 19 } }));
C.push(table([2100, 2000, 1700, 2000, 2280], [
  ["Signals used", "Waveform r", "Chance r", "Error (NRMSE)", "Deep vs. normal AUC"],
  ["ECG only", "0.42 \u00b1 0.19", "\u22120.02", "29%", "0.77"],
  ["EMG only", "0.53 \u00b1 0.28", "\u22120.04", "26%", "0.85"],
  ["**ECG + EMG**", "**0.64 \u00b1 0.17**", "0.01", "**24%**", "**0.84**"],
]));
C.push(P("NRMSE = root-mean-square error divided by each person\u2019s 5th\u201395th-percentile volume range. AUC = probability that a randomly chosen deep breath is reconstructed larger than a randomly chosen normal breath (0.5 = chance, 1 = perfect).", { run: { size: 18, italics: true } }));
C.push(...figure(FIG("FigP1_feasibility.png"), 6.3, "**Figure P1 (real data).** Spirometer volume (black) and its reconstruction from ECG + EMG on held-out data for the best (A) and the median (B) of 8 subjects. **(C)** Waveform correlation per subject and feature set; lines connect subjects, \u00d7 = chance (time-shifted features), squares = mean \u00b1 SD; Wilcoxon signed-rank, n = 8. **(D)** Reconstructed vs. spirometer tidal volume per breath (each scaled to the subject\u2019s mean), deep vs. normal breaths. Data: Biagetti et al. (2019), CC BY 4.0."));
C.push(H3("What the preliminary data mean for this proposal"));
C.push(B("**Supports the central hypothesis.** Combining ECG with EMG improved reconstruction in all 8 subjects (p = 0.008 vs. EMG alone; p = 0.023 vs. ECG alone), and all three feature sets were well above chance."));
C.push(B("**Timing is recovered better than size.** Per-breath tidal volume agreed only moderately (r = 0.45 \u00b1 0.27), below our H1a target of 0.6. Our design addresses the likely causes: a dedicated ECG lead instead of one derived from the EMG, the parasternal EMG site, and depth levels widened to 0.6/1.0/1.5 \u00d7 baseline. The H1a threshold remains ambitious and will be revisited after the first three pilot participants."));
C.push(B("**Limitations:** only 8 subjects; deep/normal breaths rather than three-breath commands; diaphragm rather than parasternal site; the spirometer channel is coarsely quantized and two subjects show implausible absolute volumes, so errors are normalized per person; the offline model also used 0.5 s of future samples, whereas a real-time decoder would use past data only."));

C.push(H1("2. Proposed solution"));
C.push(keyed([
  ["goal", "**Long-term goal:** a wearable, airflow-free interface that lets stroke survivors with severe speech impairment communicate basic needs (YES, NO, HELP, PAIN, …) by producing short voluntary breathing patterns, decoded from chest-surface EMG and ECG."],
  ["rationale", "**Rationale:** breathing is often the last voluntary motor output that remains, and its signature is present in both inspiratory-muscle EMG and the ECG [4–8]. Encoding commands as three breaths, each varying in depth and duration, gives a large pattern space (9³ = 729 possible patterns) from which a small, maximally distinct vocabulary can be chosen. Completing this work will tell us which signal features carry depth vs. timing, how many commands are realistic, and what accuracy and information transfer rate to expect. These are the design specifications for a patient-ready device."],
  ["objective", "**Objective (specific and measurable):** in 15 healthy adults performing spirometer-guided breathing commands, quantify (a) agreement between EMG/ECG-derived breath depth and duration and spirometry, and (b) the largest number of three-breath commands classifiable from EMG + ECG alone with ≥ 80% accuracy on held-out trials."],
  ["hypothesis", "**Central hypothesis:** the instructed breathing pattern (independent variable) determines EMG and ECG respiratory features strongly enough that combined EMG + ECG features will (i) estimate tidal volume with a repeated-measures correlation r ≥ 0.6 and inspiratory time within ±0.5 s (95% limits of agreement), and (ii) classify ≥ 6 commands with ≥ 80% held-out accuracy, outperforming EMG alone and ECG alone (dependent variables: agreement statistics, classification accuracy, information transfer rate)."],
]));
C.push(colorKey([["goal", "Long-term goal (what)"], ["rationale", "Rationale (why)"], ["objective", "Objective (how)"], ["hypothesis", "Hypothesis (how)"]]));

C.push(H2("Variables (applies to both aims)"));
C.push(P("**Table 2.** Independent, dependent and controlled variables.", { run: { size: 19 } }));
C.push(table([2350, 3550, 1500, 2680], [
  ["Variable", "Levels / definition", "Type", "Used in"],
  ["**IV:** Instructed breath depth", "Shallow / Normal / Deep = 0.6 / 1.0 / 1.5 × participant’s baseline tidal volume", "Within-subject", "Aim 1"],
  ["**IV:** Instructed breath duration", "Short / Normal / Long = 0.6 / 1.0 / 1.35 × baseline Tᵢ and Tₑ", "Within-subject", "Aim 1"],
  ["**IV:** Command identity", "8 three-breath patterns (Fig M3), randomly mapped to 8 words per participant", "Within-subject", "Aim 2"],
  ["**IV:** Vocabulary size", "2, 3, 4, 6, 8 commands", "Analysis factor", "Aim 2"],
  ["**IV:** Feature set", "ECG only, EMG only, ECG + EMG", "Analysis factor", "Aims 1, 2"],
  ["**IV (exploratory):** Visual feedback", "Green spirometer trace shown vs. hidden", "Within-subject", "Aim 2b"],
  ["**DV:** Depth agreement", "Repeated-measures correlation rᵣₘ of EMG/ECG feature vs. spirometer Vₜ (L)", "Continuous", "Aim 1"],
  ["**DV:** Duration agreement", "Bland–Altman bias and 95% limits of agreement for Tᵢ (s)", "Continuous", "Aim 1"],
  ["**DV:** Classification accuracy", "% correct on held-out trials (and balanced accuracy, Cohen’s κ)", "Continuous (per participant)", "Aims 1, 2"],
  ["**DV:** Information transfer rate", "Wolpaw ITR, bits/min [14]", "Continuous", "Aim 2"],
  ["**Controlled**", "Seated upright posture; landmark-based electrode sites; skin prep; nose clip and same mouthpiece; no caffeine 2 h before; randomized trial order; counterbalanced word–pattern mapping; rest breaks", "—", "Both"],
], { firstColFill: true }));

C.push(pageBreak());

// ================================================================ 3 AIMS
C.push(H1("3. Specific aims"));
C.push(keyed([
  ["title", "**Aim 1. Quantify how accurately chest-surface EMG and ECG features track the depth and duration of voluntary breaths.**"],
  ["strategy", "Fifteen healthy adults trace on-screen three-breath targets while spirometer, parasternal-intercostal EMG and ECG are recorded simultaneously. Each breath has an instructed depth (shallow/normal/deep) and duration (short/normal/long), giving about 240 labeled breaths per participant (≈ 3,600 total). Per breath, we compare EMG features (inspiratory RMS integral, burst duration) and ECG features (ΔHR, R-amplitude modulation) with the spirometer’s tidal volume and inspiratory time, and we classify instructed depth from each feature set."],
  ["outcome", "**H1a:** EMG inspiratory integral correlates with spirometer Vₜ (rᵣₘ ≥ 0.6). **H1b:** EMG burst duration agrees with spirometer Tᵢ (|bias| < 0.1 s; 95% limits of agreement within ±0.5 s). **H1c:** ECG + EMG classifies three depth levels more accurately than either alone. **Pay-off:** tells us which signal carries depth and which carries timing, and how many depth levels can be used in a command code (the “how many levels” question)."],
]));
C.push(keyed([
  ["title", "**Aim 2. Determine how many distinct three-breath commands can be decoded from EMG and ECG on held-out trials.**"],
  ["strategy", "The same participants perform 8 commands × 10 repetitions in a randomized order (80 trials). Classifiers use only EMG and ECG features (the spirometer is excluded) and are trained within each participant with leave-one-repetition-out cross-validation, so every test trial is unseen. We then evaluate the 2-, 3-, 4-, 6- and 8-command subsets to build an accuracy-vs.-vocabulary curve."],
  ["outcome", "**H2a:** 8-command accuracy exceeds chance (12.5%). **H2b:** ECG + EMG > EMG alone > ECG alone. **H2c:** the largest vocabulary with mean held-out accuracy ≥ 80% contains at least 4 commands (we expect 6). **Pay-off:** a realistic vocabulary size and information transfer rate for a patient interface, comparable with other assistive-communication benchmarks."],
]));
C.push(keyed([
  ["title", "**Exploratory Aim 2b. Test whether decoding survives without visual spirometer feedback.**"],
  ["strategy", "After the main blocks, participants perform 3 repetitions of each command with the green trace hidden (target only). Classifiers trained on feedback trials are tested on these no-feedback trials."],
  ["outcome", "A small drop in accuracy (paired comparison) would show that commands can be produced from memory, which matters because patients would use the system without a spirometer."],
]));
C.push(colorKey([["title", "Aim title"], ["strategy", "Experimental strategy"], ["outcome", "Hypothesis / outcome / impact"]]));
C.push(callout([
  "**Why the aims are independent.** Aim 1 is a per-breath __agreement__ analysis against spirometry; Aim 2 is a per-trial __classification__ analysis that never uses spirometer data. If absolute volume estimation in Aim 1 is poor, patterns can still be classified in Aim 2 (classification needs separability, not calibration). If 8-way classification in Aim 2 is weak, Aim 1 still yields valid agreement statistics and the vocabulary curve still identifies a smaller usable set. Both aims use one recording session, so they add no extra participant burden.",
]));

// ================================================================ 4 METHODS
C.push(H1("4. Methods"));
C.push(H2("4.1 Participants"));
C.push(B("**N = 15** healthy adults (18–40 y) completing the study; **recruit 18** to allow about 15% data loss (see §4.8 power analysis)."));
C.push(B("**Exclusion:** known arrhythmia or pacemaker; respiratory disease (asthma on medication, COPD); neuromuscular disease; medications affecting heart rate (e.g., β-blockers); pregnancy; allergy to electrode gel; history of fainting with deep breathing."));
C.push(B("Written informed consent under an IRB-approved protocol. Participants are coded P001…P018; no identifiers are stored in data files."));

C.push(H2("4.2 Hardware"));
C.push(...figure(FIG("FigM1_system.png"), 6.6, "**Figure M1.** Acquisition chain. Three analog sensors feed the Arduino Uno ADC; timer-driven samples stream over USB to the BreathComm app, which presents the target, gives live feedback and writes trial files with event markers. The laptop runs on battery during recording."));
C.push(table([1900, 2700, 5480], [
  ["Component", "Model / part", "Role and key specifications"],
  ["Microcontroller", "Arduino Uno R3 (ATmega328P)", "10-bit ADC (4.9 mV/LSB, 0–5 V) on A0–A2; **Timer1 interrupt samples all channels at 1 kHz** (drift-free); USB serial at 500 kbaud sends `time_ms, spiro, ecg, emg`. Firmware written (breathcomm_uno.ino)."],
  ["Spirometer (reference + feedback)", "Pneumotachograph flow tube with mesh resistor + NXP MPXV7002DP differential-pressure sensor (±2 kPa)", "Analog ΔP ∝ flow → A0; integrated to volume in software. Disposable mouthpiece, viral/bacterial filter, nose clip. Calibrated with a 3-L syringe [16] if available; otherwise volumes are expressed relative to each participant’s baseline."],
  ["ECG", "AD8232 single-lead heart-monitor board (SparkFun)", "Instrumentation amplifier with on-board analog band-pass (about 0.5–40 Hz); output → A1; lead-off detection LO+/LO− → D10/D11 (sent as “nan”). Electrodes: RA right infraclavicular, LA left infraclavicular, RL right lower rib cage."],
  ["EMG", "MyoWare 2.0 Muscle Sensor (raw output)", "Placed over the **right 2nd intercostal space, ~3 cm lateral to the sternum** (parasternal intercostal [5]); 2 cm inter-electrode distance along the intercostal space; reference on the clavicle. Raw output → A2 for software RMS."],
  ["Electrodes", "Disposable Ag/AgCl foam gel electrodes", "Skin prep: shave if needed, alcohol wipe, light abrasion (SENIAM practice [10])."],
  ["Safety isolation", "Laptop on battery; optional USB isolator", "No mains-connected path to the participant; all sensor supplies ≤ 5 V."],
]));

C.push(H2("4.3 Software: the BreathComm application (built by our team)"));
C.push(P("We built a Python/PyQt5 desktop application specifically for this protocol. A hardware-abstraction layer reads the Arduino stream on its own thread, and a ring buffer keeps the raw data separate from the 60-frames-per-second display, so the sampling rate never depends on the screen."));
C.push(B("**Calibration mode:** 60 s of quiet breathing; automatic breath detection gives baseline rate, tidal volume, breath duration, Tᵢ and Tₑ. All targets are then scaled to this participant (shallow/normal/deep = 0.6/1.0/1.5 × baseline)."));
C.push(B("**Training mode:** any command can be practiced with a repeating target; not recorded."));
C.push(B("**Experiment mode:** generates the randomized sequence (no command twice in a row; block-randomized; seed stored), shows a 3-2-1-GO countdown, scrolls the gray target right-to-left past a NOW cursor and overlays the participant’s live green trace on the same axes at its __true__ magnitude (never auto-scaled). An optional match indicator and the green trace itself can each be switched off (Aim 2b)."));
C.push(B("**Recording:** per-sample CSV per trial (participant, trial, command, template, repetition, timestamp, target value, spirometer, ECG, EMG); per-trial metadata (timing, template parameters, word–pattern mapping, sampling rate); event markers TRIAL_START, COUNTDOWN_START, TARGET_START, BREATH_1/2/3_START, TARGET_END, TRIAL_END on the same time base as the samples; and a continuous raw stream."));
C.push(B("**Analysis:** Python (NumPy, SciPy, scikit-learn, statsmodels, pingouin)."));
C.push(...figure(FIG("FigM4_app_trial.png"), 6.2, "**Figure M4.** BreathComm experiment screen during a trial (simulated data source shown). The gray line is the target pattern for the cued word; the green line is the participant’s measured breath; the NOW cursor marks the present, and the gray curve to its right is still to come. Right panel: trial counter and status; bottom: the other commands, dimmed."));

C.push(H2("4.4 Breathing command set"));
C.push(P("Each command is three breaths. Each breath has a depth (shallow/normal/deep), a duration (short/normal/long), a shape (smooth, sharp, slow ramp, or end-inspiratory hold) and a pause, and each complete command lasts at most 12 s. Eight of the app’s 12 library patterns are used, chosen to differ in depth sequence and timing. The word-to-pattern mapping is randomized per participant, so any difference between commands reflects the pattern rather than the word. We widen the depth levels from the app’s default (0.7/1.0/1.3) to **0.6/1.0/1.5** because breath-to-breath variability would make 0.3-step levels overlap. This is a single setting in the app."));
C.push(...figure(FIG("FigM3_commands.png"), 6.6, "**Figure M3.** The eight target patterns (example mapping), generated by the app’s template engine. Amplitude is in multiples of the participant’s calibrated baseline tidal volume; durations scale with baseline Tᵢ/Tₑ."));

C.push(H2("4.5 Experiment timing and order"));
C.push(...figure(FIG("FigM2_timeline.png"), 6.6, "**Figure M2.** Session timeline (≈ 90 min per participant)."));
C.push(table([600, 2600, 1100, 5780], [
  ["#", "Step", "Time", "Details"],
  ["1", "Consent & screening", "10 min", "Exclusion checklist; explain hyperventilation symptoms and stop rule."],
  ["2", "Skin prep & sensor placement", "15 min", "ECG (RA, LA, RL); EMG at right 2nd intercostal space; signal check in the app (all channels “Connected”, ~1,000 Hz)."],
  ["3", "Calibration", "3 min", "Seated, nose clip, mouthpiece; 60 s quiet breathing → baseline Vₜ, Tᵢ, Tₑ; ZERO SPIROMETER first."],
  ["4", "Training", "12 min", "Each of 8 commands practiced with feedback until traced twice acceptably (≈ 1.5 min each)."],
  ["5", "Experimental blocks 1–4", "4 × 7 min", "80 trials total (8 commands × 10 reps), 20 per block. Each trial: 3 s countdown → ≤ 12 s target → 1 s post-roll → 3 s rest (≈ 19 s). Order randomized, no immediate repeats."],
  ["6", "Rest between blocks", "3 × 2 min", "Mouthpiece out; symptom check (dizziness, tingling). Stop if symptoms persist."],
  ["7", "No-feedback block (Aim 2b)", "8 min", "24 trials (8 × 3) with the green trace hidden; gray target only."],
  ["8", "Debrief", "3 min", "Electrodes removed; perceived difficulty rating per command (1–5)."],
]));
C.push(P("**Why this order:** calibration must come first because every target is scaled to it. Training before recording reduces learning effects inside the dataset. Randomized, block-balanced order spreads fatigue and learning evenly across commands. The no-feedback block comes last so it cannot contaminate the main dataset; its possible confound with fatigue is acknowledged in §4.10."));

C.push(H2("4.6 Signal processing and features"));
C.push(table([1500, 3600, 4980], [
  ["Signal", "Filtering (zero-phase Butterworth)", "Derived measures / features per breath"],
  ["Spirometer (reference)", "Low-pass 10 Hz (4th order); flow integrated to volume with drift correction", "Breath segmentation (flow zero-crossings, 0.05 L/s threshold); **tidal volume Vₜ (L), Tᵢ, Tₑ (s)**. Used only as ground truth, never as a classifier input."],
  ["EMG", "Band-pass 20–400 Hz (4th order); 60 Hz notch + harmonics; **ECG-artifact removal by QRS gating** (R-peak ± 60 ms, using the ECG channel); 100 ms moving RMS", "Peak RMS (µV), **inspiratory integral (µV·s)**, **burst duration (s)** (onset/offset at resting mean + 3 SD), rise time; normalized to calibration-period values"],
  ["ECG", "Band-pass 0.5–40 Hz; R-peaks by Pan–Tompkins [11]; RR, R-amplitude and QRS-area series resampled at 4 Hz", "**ΔHR within breath (bpm)** with a 2 s lagged window (RSA); **R-amplitude modulation (%)**; baseline-wander amplitude (0.05–1 Hz)"],
  ["Per-trial (Aim 2)", "Breaths segmented from EMG bursts (spirometer-free)", "3 breaths × ~8 features (≈ 24 features) plus 2 Hz-resampled EMG-RMS and HR envelopes. Classifiers: shrinkage LDA (primary; suited to few trials per class) and RBF-SVM (secondary); scaling fitted on training folds only"],
]));

C.push(H2("4.7 Statistical analysis"));
C.push(P("Significance level α = 0.05 (two-sided). Holm correction is applied within each family of pairwise comparisons. Normality of paired differences is checked with Shapiro–Wilk; if violated, the non-parametric alternative in brackets is used. Each test is explained in plain terms below."));
C.push(table([1100, 2900, 3280, 2800], [
  ["Hyp.", "Test", "What it answers (plain language)", "Success criterion"],
  ["H1a", "Repeated-measures correlation rᵣₘ [12] (EMG integral vs. Vₜ); secondary: linear mixed model feature ~ depth × duration + (1 | participant)", "Within a person, do bigger breaths produce bigger EMG bursts? rᵣₘ uses every breath but does not pretend that 240 breaths from one person are 240 independent people.", "rᵣₘ ≥ 0.6, p < 0.05"],
  ["H1b", "Bland–Altman analysis for repeated measures [13] (EMG burst duration vs. spirometer Tᵢ)", "On average, how far off is the EMG timing (bias), and within what range do 95% of breaths fall (limits of agreement)?", "|bias| < 0.1 s; LoA within ±0.5 s"],
  ["H1c", "Repeated-measures ANOVA on per-participant 3-class depth accuracy (factor: feature set) + paired t post hoc [Friedman + Wilcoxon]", "Does adding ECG to EMG (and vice versa) improve recognition of shallow/normal/deep?", "ECG+EMG > each single set, p < 0.05 (Holm)"],
  ["H2a", "Per participant: label-permutation test (1,000 shuffles); group: one-sample t vs. 12.5%", "Is the classifier really better than guessing among 8 commands?", "p < 0.05"],
  ["H2b", "Repeated-measures ANOVA (feature set) on 8-class accuracy + paired t post hoc [Friedman + Wilcoxon]", "Is the combination better than the best single signal?", "ECG+EMG > EMG > ECG"],
  ["H2c", "Accuracy-vs.-vocabulary curve: mean and 95% CI at K = 2, 3, 4, 6, 8 (subsets chosen inside training folds)", "How many commands can we offer before accuracy drops below a usable level?", "Largest K with mean ≥ 80% (expect K ≥ 4)"],
  ["2b", "Paired t: accuracy with vs. without feedback [Wilcoxon]", "Do commands still decode when the participant cannot see their own trace?", "Report drop and 95% CI"],
  ["All", "Confusion matrix, Cohen’s κ, Wolpaw ITR (bits/min) [14]", "Which commands get confused, and how much information per minute does the interface convey?", "Descriptive"],
]));
C.push(P("**Leakage control:** cross-validation folds hold out one repetition of every command (10 folds). Feature scaling, feature selection and vocabulary-subset selection are fit on training folds only. Spirometer data never enter the classifier."));

C.push(H2("4.8 Power analysis"));
C.push(P("Power was computed for paired/one-sample t-tests (α = 0.05, two-sided, target power 0.80; statsmodels, equivalent to G*Power [15]). Effect sizes are our planning assumptions, informed by the expected separation of the signals; they will be updated after the first 3 pilot participants."));
C.push(table([3300, 2600, 1300, 1440, 1440], [
  ["Test", "Assumed effect", "dz", "n for 80% power", "Power at N = 15"],
  ["**H2b** ECG+EMG vs. EMG (8-class accuracy)", "+8 points, SD of difference 10", "0.80", "**14.3 → 15**", "0.82"],
  ["H1c ECG+EMG vs. ECG (depth accuracy)", "+15 points, SD of difference 15", "1.00", "9.9 → 10", "0.95"],
  ["H2a 8-class accuracy vs. chance", "55% vs. 12.5%, SD 20", "2.1", "4.0 → 5", "> 0.99"],
  ["H1a mean Fisher-z of r vs. 0", "r = 0.6, SD(z) = 0.35", "2.0", "4.3 → 5", "> 0.99"],
]));
C.push(P("**Conclusion:** the most demanding planned test (H2b) sets the sample size at **N = 15 completers**; we will recruit **18**. Within each participant, 80 trials give 98% power to detect a true 30% accuracy against 12.5% chance (binomial test; ≥ 16/80 correct, i.e., 20%, is significant)."));

C.push(H2("4.9 Safety and risk management"));
C.push(B("**Electrical:** battery-powered laptop, optional USB isolator, ≤ 5 V sensor supplies, electrodes only on intact skin."));
C.push(B("**Hyperventilation (hypocapnia):** repeated deep breaths can cause dizziness or tingling. Mitigation: seated posture, 3 s rest after every trial, 2 min breaks, symptom checks, and stop at the participant’s request or with persistent symptoms."));
C.push(B("**Hygiene:** single-use mouthpieces and filters; flow tube disinfected between participants."));

C.push(H2("4.10 Anticipated problems and alternatives"));
C.push(table([3300, 6780], [
  ["Risk", "Mitigation / alternative"],
  ["Cardiac artifact dominates chest EMG", "QRS gating using our ECG channel; if insufficient, template subtraction, or move EMG to the costal diaphragm site (7th–8th intercostal space, anterior axillary line)"],
  ["RSA lags breathing and blurs breath boundaries", "Lagged ECG windows; rely on R-amplitude modulation (instantaneous) for timing"],
  ["Depth levels too close to separate", "Vocabulary curve (H2c) identifies the separable subset; depth levels can be widened in the app"],
  ["Fatigue / learning effects", "Training block, randomized and block-balanced order, rests; repetition number included as covariate"],
  ["No-feedback block confounded with fatigue", "Interpreted as exploratory; a future study counterbalances feedback order"],
  ["Spirometer drift", "Zero offset at each connection; drift-corrected integration (app auto-zero)"],
]));

C.push(pageBreak());

// ================================================================ 5 FIGURES
C.push(H1("5. Summative figures (mock-ups)"));
C.push(P("The figures below show how results will be presented in the final report. **All values are simulated placeholders** chosen to be physiologically plausible; no experimental data exist yet. Each figure is labeled with variables, units, sample sizes and the statistics that will be reported."));
C.push(H2("Figure 1 — Aim 1: agreement of EMG/ECG with spirometry"));
C.push(...figure(FIG("Fig1_Aim1_mockup.png"), 6.7,
  "**Figure 1 (mock-up).** **(A)** Example trial for ‘YES’ (shallow–deep–shallow): spirometer volume (L; dashed = target), parasternal EMG RMS (µV) and instantaneous heart rate (bpm); gray bands mark inspiration (B1–B3). **(B)** EMG inspiratory integral (µV·s) vs. spirometer tidal volume Vₜ (L), colored by instructed depth; lines show the per-participant fits of the repeated-measures correlation (rᵣₘ with 95% CI; N = 15, 3,600 breaths; 6 participants shown). **(C)** Bland–Altman plot of EMG-derived vs. spirometer inspiratory time Tᵢ (s): bias and 95% limits of agreement. **(D)** Per-participant accuracy (%) for classifying shallow/normal/deep breaths with ECG, EMG or combined features (boxes: median and IQR; lines connect participants; dotted line = 33.3% chance); repeated-measures ANOVA with Holm-corrected paired t post hoc tests."));
C.push(pageBreak());
C.push(H2("Figure 2 — Aim 2: decodable command vocabulary"));
C.push(...figure(FIG("Fig2_Aim2_mockup.png"), 6.7,
  "**Figure 2 (mock-up).** **(A)** Confusion matrix (% of target trials) for 8-command classification with ECG + EMG features on held-out trials, pooled over N = 15; overall accuracy (mean ± SD) and Cohen’s κ reported. **(B)** Classification accuracy (%, mean ± SD across participants) vs. vocabulary size for each feature set; dotted curve = chance (1/N); dashed line = 80% reliability criterion; the largest vocabulary meeting it is marked (H2c). **(C)** Per-participant 8-command accuracy (%) for each feature set (lines connect participants; squares = mean ± SD); one-sample t vs. 12.5% chance (H2a) and Holm-corrected paired t (H2b). **(D)** Wolpaw information transfer rate (bits/min) vs. vocabulary size, assuming 19 s per command."));

C.push(pageBreak());

// ================================================================ 6 CHANGES
C.push(H1("6. How the project changed from our first notes (and why)"));
C.push(table([2900, 3600, 3580], [
  ["Earlier version", "Revised plan", "Reason"],
  ["V1 objective as a broad question (“Can we…provide stroke patients with a reliable interface?”)", "Measurable feasibility objective in healthy adults with numeric criteria", "The rubric requires a specific, measurable objective; patients come after feasibility is shown"],
  ["“Measure breath depth and duration reliably”", "Aim 1 with a spirometer as independent reference; rᵣₘ, Bland–Altman, depth accuracy", "“Reliably” becomes testable agreement statistics"],
  ["“How many discrete levels can we distinguish?”", "Split in two: depth levels (H1c) and command vocabulary size (H2c accuracy-vs.-vocabulary curve)", "Gives a concrete, reportable number of usable levels and commands"],
  ["EMG + ECG “combination”", "Feature set (ECG / EMG / combined) is an explicit IV", "Makes the benefit of combining signals a testable hypothesis (H1c, H2b)"],
  ["Open question: IV and DV?", "Table 2 lists all IVs, DVs and controlled variables", "Rubric criterion on hypotheses with IV/DV"],
  ["Open question: does stroke affect this?", "§1.3 addresses voluntary vs. automatic pathways and hemidiaphragm paresis; patient-study adaptations listed", "Physiological justification and honest scope"],
  ["No supporting data yet", "Feasibility analysis on an open spirometer + EMG dataset (\u00a71.4)", "Real-data evidence that ECG + EMG beats either alone; shows breath size is harder than timing"],
  ["Spirometer-like data only", "Built a dedicated acquisition app and Arduino firmware; exploratory no-feedback block", "Patients will not use a spirometer; tests whether decoding survives without it"],
]));

// ================================================================ 7 PRESENTATION
C.push(H1("7. Presentation plan"));
C.push(P("The course requires an **11-slide format** (Title, Knowledge Gap, Proposed Solution, Specific Aims, two Methods slides per aim, one Expected Results slide per aim, Works Cited). Slides carry figures and key points; the full script is in each slide’s speaker notes. The deck is PreLab_Proposal_BreathComm.pptx. Times below assume about 12 minutes; adjust to the assigned limit."));
C.push(table([700, 2700, 3880, 1200, 1600], [
  ["Slide", "Required slide", "Our content", "Time", "Speaker"],
  ["1", "Title", "Title, team name, members; breath-wave motif", "0:20", "A"],
  ["2", "Knowledge Gap", "Hook statistics; known / unknown / critical need", "1:45", "A"],
  ["3", "Proposed Solution", "Pipeline; long-term goal, rationale, objective; central hypothesis (IV/DV)", "1:30", "B"],
  ["4", "Specific Aims", "Aim 1 and Aim 2 as title / approach / implication; sub-hypotheses; independence", "1:30", "B"],
  ["5", "Methods: Aim 1 setup", "Hardware diagram, BreathComm app, subjects, conditions, controls, variables", "1:30", "C"],
  ["6", "Methods: Aim 1 analysis", "Signal processing, H1a–c tests, power (Cohen’s dz = 1.0)", "1:15", "D"],
  ["7", "Methods: Aim 2 setup", "Command set, trial structure, randomized order, session timeline", "1:15", "C"],
  ["8", "Methods: Aim 2 analysis", "Classifier pipeline, H2a–c tests, power that sets N = 15", "1:15", "D"],
  ["9", "Expected Results: Aim 1", "Fig 1 mock-up + key statistics", "1:00", "D"],
  ["10", "Expected Results: Aim 2", "Fig 2 mock-up + key statistics; closing", "1:00", "D"],
  ["11", "Works Cited", "APA references (shown, not discussed)", "—", "—"],
]));
C.push(H3("Likely questions and short answers"));
const QA = [
  ["Why not just use the spirometer?", "A mouthpiece or cannula needs lip seal or nasal control, which facial weakness often prevents; ECG electrodes are already on stroke patients. The spirometer is our ground truth, not the product."],
  ["Why healthy participants?", "To measure the best achievable decoding before involving a vulnerable population; patient studies need this effect-size information."],
  ["Isn't the ECG just contaminating your EMG?", "Yes, it does contaminate it; we use the ECG R-peaks to gate it out, so the ECG serves twice: as a feature source and as an artifact reference."],
  ["Will patients be able to do this?", "Only those with preserved voluntary breathing; stroke can weaken it [9]. The calibration screen doubles as a screening test, and targets scale to each person’s baseline."],
  ["Why three breaths per command?", "One breath allows only ~9 depth×duration combinations, which are hard to separate; three breaths create many distinct patterns while staying under 12 s."],
  ["How do you avoid overfitting with 10 trials per class?", "Leave-one-repetition-out cross-validation, shrinkage LDA, and all preprocessing fit on training folds only."],
];
QA.forEach(([q, a]) => C.push(B(`**${q}** ${a}`)));

// ================================================================ REFERENCES
C.push(H1("References"));
[
  "Centers for Disease Control and Prevention. Stroke facts. cdc.gov/stroke.",
  "American Stroke Association. Ischemic stroke (clots). https://www.stroke.org/en/about-stroke/types-of-stroke/ischemic-stroke-clots",
  "Stipancic KL, Borders JC, Brates D, Thibeault SL. Prospective investigation of incidence and co-occurrence of dysphagia, dysarthria, and aphasia following ischemic stroke. Am J Speech Lang Pathol. 2019;28(1):188–194. doi:10.1044/2018_AJSLP-18-0136",
  "Plotkin A, Sela L, Weissbrod A, et al. Sniffing enables communication and environmental control for the severely disabled. Proc Natl Acad Sci USA. 2010;107(32):14413–14418. doi:10.1073/pnas.1006746107",
  "Maarsingh EJW, van Eykern LA, Sprikkelman AB, Hoekstra MO, van Aalderen WMC. Respiratory muscle activity measured with a noninvasive EMG technique: technical aspects and reproducibility. J Appl Physiol. 2000;88(6):1955–1961.",
  "Hirsch JA, Bishop B. Respiratory sinus arrhythmia in humans: how breathing pattern modulates heart rate. Am J Physiol. 1981;241(4):H620–H629.",
  "Moody GB, Mark RG, Zoccola A, Mantero S. Derivation of respiratory signals from multi-lead ECGs. Computers in Cardiology. 1985;12:113–116.",
  "Charlton PH, Bonnici T, Tarassenko L, et al. An assessment of algorithms to estimate respiratory rate from the electrocardiogram and photoplethysmogram. Physiol Meas. 2016;37(4):610–626.",
  "Similowski T, Catala M, Rancurel G, Derenne JP. Impairment of central motor conduction to the diaphragm in stroke. Am J Respir Crit Care Med. 1996;154(2):436–441.",
  "Hermens HJ, Freriks B, Disselhorst-Klug C, Rau G. Development of recommendations for SEMG sensors and sensor placement procedures. J Electromyogr Kinesiol. 2000;10(5):361–374.",
  "Pan J, Tompkins WJ. A real-time QRS detection algorithm. IEEE Trans Biomed Eng. 1985;32(3):230–236.",
  "Bakdash JZ, Marusich LR. Repeated measures correlation. Front Psychol. 2017;8:456.",
  "Bland JM, Altman DG. Agreement between methods of measurement with multiple observations per individual. J Biopharm Stat. 2007;17(4):571–582.",
  "Wolpaw JR, Birbaumer N, McFarland DJ, Pfurtscheller G, Vaughan TM. Brain–computer interfaces for communication and control. Clin Neurophysiol. 2002;113(6):767–791.",
  "Faul F, Erdfelder E, Lang AG, Buchner A. G*Power 3: a flexible statistical power analysis program. Behav Res Methods. 2007;39(2):175–191.",
  "Miller MR, Hankinson J, Brusasco V, et al. Standardisation of spirometry. Eur Respir J. 2005;26(2):319–338.",
  "Datasheets: Analog Devices AD8232; NXP MPXV7002; MyoWare 2.0 Muscle Sensor (Advancer Technologies/SparkFun).",
  "Biagetti G, Carnielli VP, Crippa P, Falaschetti L, Scacchia V, Scalise L, Turchetti C. Dataset from spirometer and sEMG wireless sensor for diaphragmatic respiratory activity monitoring. Data Brief. 2019;25:104217. doi:10.1016/j.dib.2019.104217",
].forEach((r) => C.push(new Paragraph({ numbering: { reference: "refs", level: 0 }, children: runs(r, { size: 19 }), spacing: { after: 60 } })));

// ------------------------------------------------------------------ document
const doc = new Document({
  creator: "BreathComm team",
  title: "Pre-Lab Proposal: Breath-Coded Communication",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, color: ACCENT, font: FONT }, paragraph: { spacing: { before: 300, after: 140 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, color: "2E75B6", font: FONT }, paragraph: { spacing: { before: 220, after: 100 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, color: "404040", font: FONT }, paragraph: { spacing: { before: 160, after: 80 }, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [
        { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
        { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1000, hanging: 270 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
      { reference: "refs", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "[%1]", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 560 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } },
    footers: { default: new Footer({ children: [new Paragraph({
      tabStops: [{ type: TabStopType.RIGHT, position: W }],
      children: [new TextRun({ text: "Pre-Lab Proposal — Breath-Coded Communication", size: 16, color: "7F7F7F" }),
        new TextRun({ text: "\tPage ", size: 16, color: "7F7F7F" }),
        new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "7F7F7F" })] })] }) },
    children: C,
  }],
});

const out = path.join(DIR, "PreLab_Proposal_BreathComm.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
