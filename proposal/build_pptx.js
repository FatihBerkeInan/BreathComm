// Builds PreLab_Proposal_BreathComm.pptx following the course's required 11-slide format:
// Title, Knowledge Gap, Proposed Solution, Specific Aims, Methods x4 (setup + analysis per aim),
// Expected Results x2 (one per aim), Works Cited. Full script lives in the speaker notes.
//   node build_pptx.js <proposal_dir> <pptx_skill_dir>
const path = require("path");
const pptxgen = require("pptxgenjs");
const DIR = process.argv[2];
const { applyTheme } = require(path.join(process.argv[3], "scripts", "apply_theme.js"));
const FIG = (f) => path.join(DIR, "figures", f);
const OUT = path.join(DIR, "PreLab_Proposal_BreathComm.pptx");

const THEME = {
  name: "BreathComm GT",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2430", lt1: "FFFFFF", dk2: "003057", lt2: "F2F4F7",
    accent1: "B3A369", accent2: "EAAA00", accent3: "2E9E5B", accent4: "D55E00",
    accent5: "0072B2", accent6: "8E44AD", hlink: "0072B2", folHlink: "8E44AD",
  },
};
const HEX = THEME.colors;
const MUTED = "6B7684";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Pre-Lab Proposal: Breath-Coded Communication";
pres.author = "BreathComm team";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk2 },
  objects: [],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.55, w: 12.1, h: 0.75,
        fontSize: 30, bold: true, color: C.text2, valign: "top", align: "left", margin: 0 }, text: "" } },
    { text: { text: "BMED 3110 Pre-Lab Proposal  |  Breath-Coded Communication",
        options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: MUTED, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
});

// ------------------------------------------------------------------ helpers
const shadow = () => ({ type: "outer", color: "000000", opacity: 0.13, blur: 6, offset: 2, angle: 90 });
let objN = 0;
const nm = (s) => `${s}_${++objN}`;

function kicker(slide, text) {
  slide.addText(text, { x: 0.6, y: 0.22, w: 12.1, h: 0.3, fontSize: 12, bold: true, charSpacing: 2,
    color: C.accent1, margin: 0, isTextBox: true, objectName: nm("kicker") });
}
function title(slide, text) { slide.addText(text, { placeholder: "title" }); }

// tinted card with a solid label chip
function card(slide, { x, y, w, h, label, color, body, size = 14, bodyY = 0.55 }) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
    fill: { color, transparency: 90 }, line: { color, width: 0.75, transparency: 55 }, objectName: nm("card") });
  if (label) {
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.18, y: y + 0.16, w: Math.min(w - 0.36, 0.25 + label.length * 0.105), h: 0.3,
      rectRadius: 0.05, fill: { color }, line: { color }, objectName: nm("chip") });
    slide.addText(label, { x: x + 0.18, y: y + 0.16, w: Math.min(w - 0.36, 0.25 + label.length * 0.105), h: 0.3,
      fontSize: 11, bold: true, color: C.background1, align: "center", valign: "middle", charSpacing: 1, margin: 0,
      isTextBox: true, objectName: nm("chiptext") });
  }
  slide.addText(body, { x: x + 0.18, y: y + bodyY, w: w - 0.36, h: h - bodyY - 0.12, fontSize: size,
    color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 4, isTextBox: true, objectName: nm("cardbody") });
}
const T = (text, o = {}) => ({ text, options: o });
const br = (text, o = {}) => ({ text, options: { ...o, breakLine: true } });
const bul = (text, o = {}) => ({ text, options: { bullet: { indent: 14 }, breakLine: true, ...o } });

function image(slide, file, x, y, w, pxW, pxH, name) {
  slide.addImage({ path: FIG(file), x, y, w, h: w * pxH / pxW, objectName: name, altText: name });
  return y + w * pxH / pxW;
}
function arrow(slide, x, y, w) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color: C.text2, width: 2, endArrowType: "triangle" }, objectName: nm("arrow") });
}
function statTile(slide, x, y, w, h, value, label, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 },
    line: { color: C.background2 }, objectName: nm("tile") });
  slide.addText(value, { x: x + 0.2, y: y + 0.1, w: w - 0.4, h: h * 0.55, fontSize: 30, bold: true, color,
    valign: "bottom", margin: 0, isTextBox: true, objectName: nm("tileval") });
  slide.addText(label, { x: x + 0.2, y: y + 0.12 + h * 0.55, w: w - 0.4, h: h * 0.4 - 0.15, fontSize: 12,
    color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: nm("tilelab") });
}
const TBL_BORDER = { type: "solid", pt: 0.75, color: "C9D0D8" };
function hypTable(slide, rows, x, y, w, colW) {
  const head = rows[0].map((t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } }));
  const body = rows.slice(1).map((r, i) => r.map((t, j) => ({ text: t, options: {
    bold: j === 0, fill: { color: i % 2 ? "FFFFFF" : "F2F4F7" } } })));
  slide.addTable([head, ...body], { x, y, w, colW, fontSize: 13, color: HEX.dk1, border: TBL_BORDER,
    margin: [0.06, 0.08, 0.06, 0.08], valign: "middle", objectName: nm("table") });
}
function mockTag(slide, x, y) {
  slide.addText("MOCK-UP: simulated values, not data", { x, y, w: 3.6, h: 0.28, fontSize: 11, italic: true,
    color: C.accent4, margin: 0, isTextBox: true, objectName: nm("mock") });
}

// ================================================================== 1 TITLE
pres.addSection({ title: "Title" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Title" });
s.addText("BMED 3110  |  PRE-LAB PROPOSAL", { x: 0.8, y: 1.0, w: 8, h: 0.4, fontSize: 14, bold: true, charSpacing: 3,
  color: C.accent2, margin: 0, isTextBox: true, objectName: "kicker" });
s.addText("Breath-Coded Communication", { x: 0.8, y: 1.5, w: 11.5, h: 1.1, fontSize: 48, bold: true,
  color: C.background1, margin: 0, isTextBox: true, objectName: "title" });
s.addText("Decoding voluntary breathing commands from surface EMG and ECG, toward a communication interface for stroke survivors",
  { x: 0.8, y: 2.65, w: 9.6, h: 0.9, fontSize: 20, color: "D6DEE8", margin: 0, isTextBox: true, objectName: "subtitle" });
s.addText("[Team Name]", { x: 0.8, y: 4.15, w: 6, h: 0.5, fontSize: 24, bold: true, color: C.accent2, margin: 0,
  isTextBox: true, objectName: "teamName" });
s.addText("[Member 1]  ·  [Member 2]  ·  [Member 3]  ·  [Member 4]", { x: 0.8, y: 4.7, w: 8, h: 0.4,
  fontSize: 18, color: C.background1, margin: 0, isTextBox: true, objectName: "teamMembers" });
image(s, "motif_dark.png", 6.4, 5.35, 6.4, 1600, 440, "breathMotif");
s.addText([T("gray", { color: "C9D1DB", bold: true }), T(" = target breath   "), T("green", { color: "2ECC71", bold: true }),
  T(" = measured breath")], { x: 0.8, y: 6.55, w: 5, h: 0.35, fontSize: 12, color: "D6DEE8", margin: 0, isTextBox: true, objectName: "legend" });
s.addNotes(`[Speaker A] Good morning. We are [Team Name], and our proposal is Breath-Coded Communication: using signals from electrodes on the chest, surface EMG of the breathing muscles and the ECG, to decode deliberate breathing patterns as words.

The picture at the bottom is the idea in one line: the gray curve is a breathing pattern we ask someone to produce, and the green curve is the breath they actually take. If we can recognize which pattern a person is producing without a mouthpiece or nasal tube, breathing becomes a way to say YES, NO, HELP or PAIN for patients who have lost speech after a stroke.

Over the next slides we will cover the knowledge gap, our proposed solution and two specific aims, then the methods and expected results for each aim.`);

// ================================================================== 2 KNOWLEDGE GAP
pres.addSection({ title: "Background" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Background" });
kicker(s, "KNOWLEDGE GAP");
title(s, "Stroke Can Take the Voice but Spare the Breath");
// hook: stat column
s.addText("HOOK", { x: 0.6, y: 1.5, w: 3.9, h: 0.3, fontSize: 12, bold: true, charSpacing: 2, color: C.accent1, margin: 0, isTextBox: true, objectName: "hookLabel" });
const stats = [
  ["795,000", "strokes per year in the U.S.; 87% are ischemic"],
  ["26%", "of ischemic-stroke survivors develop dysarthria"],
  ["16%", "develop aphasia; the most severe cannot speak, write or point"],
];
stats.forEach(([v, l], i) => {
  const y = 1.9 + i * 1.6;
  s.addText(v, { x: 0.6, y, w: 3.9, h: 0.75, fontSize: 44, bold: true, color: C.text2, margin: 0, valign: "bottom", isTextBox: true, objectName: nm("stat") });
  s.addText(l, { x: 0.6, y: y + 0.78, w: 3.9, h: 0.65, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: nm("statlab") });
});
s.addText("CDC; American Stroke Association; Stipancic et al., 2019", { x: 0.6, y: 6.6, w: 3.9, h: 0.3, fontSize: 10,
  italic: true, color: MUTED, margin: 0, isTextBox: true, objectName: "hookCite" });
// known / unknown / need
card(s, { x: 4.9, y: 1.5, w: 7.8, h: 1.65, label: "KNOWN", color: C.accent5, body: [
  bul("Voluntary breathing can carry messages: a sniff controller let a locked-in stroke patient write text (Plotkin et al., 2010)"),
  bul("Breathing appears in inspiratory-muscle EMG (Maarsingh et al., 2000) and in the ECG via heart-rate and QRS-amplitude changes (Hirsch & Bishop, 1981; Moody et al., 1985)", { breakLine: false }),
] });
card(s, { x: 4.9, y: 3.35, w: 7.8, h: 1.65, label: "UNKNOWN", color: C.accent4, body: [
  bul("Breath interfaces need an airflow sensor (cannula or mouthpiece), which is hard to use with facial weakness"),
  bul("ECG-derived respiration is validated for breathing rate, not for the depth and duration of deliberate breaths (Charlton et al., 2016)", { breakLine: false }),
] });
card(s, { x: 4.9, y: 5.2, w: 7.8, h: 1.55, label: "CRITICAL NEED", color: C.accent3, body: [
  T("An airflow-free way to decode voluntary breathing commands. First step: measure, against spirometry in healthy adults, how accurately chest EMG + ECG recover breaths and how many commands they support."),
] });
s.addNotes(`[Speaker A] HOOK. More than 795,000 Americans have a stroke every year, and about 87 percent are ischemic. In a prospective ischemic-stroke cohort, about a quarter developed dysarthria and 16 percent aphasia. The most severely affected, with anarthria or locked-in syndrome, may be unable to say yes, no, or "I am in pain", and often cannot point or blink reliably either.

KNOWN. Breathing is under two controls: an automatic rhythm generated in the brainstem and a separate voluntary drive from motor cortex. That voluntary channel can carry information: Plotkin and colleagues built a "sniff controller" that let a patient with post-stroke locked-in syndrome write messages. Breathing also leaves measurable traces on the body surface. The parasternal intercostal muscles fire with every inspiration and can be recorded with surface EMG, and the ECG changes with breathing in two ways: respiratory sinus arrhythmia (heart rate rises during inspiration because vagal outflow is briefly inhibited) and changes in R-wave amplitude as the lungs inflate and the heart's electrical axis shifts.

UNKNOWN. Current breath interfaces depend on airflow sensors that need a lip seal or a clear nasal airway, which facial weakness makes difficult. ECG-derived respiration has mostly been validated for respiratory RATE, not for the depth and duration of deliberately shaped breaths. We do not know whether chest EMG plus ECG carry enough information to decode breathing commands, or how many commands they could support.

CRITICAL NEED. ECG electrodes are already on almost every acute-stroke patient. An airflow-free decoder that adds one EMG channel would turn existing bedside electrodes into a communication aid. Before testing patients, we first need to establish, in healthy adults with a spirometer as ground truth, how accurately these signals recover breaths and how large a vocabulary they support.

BME relevance: this combines analog front ends, embedded acquisition, real-time biofeedback, signal processing and pattern classification, validated against a reference instrument. Note on stroke physiology: hemispheric stroke can weaken voluntary drive to the opposite hemidiaphragm while automatic breathing is preserved (Similowski et al., 1996), so future patients will need screening; that is why we start with healthy participants to set the achievable ceiling.`);

// ================================================================== 3 PROPOSED SOLUTION
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Background" });
kicker(s, "PROPOSED SOLUTION");
title(s, "Decode Breathing Commands Without an Airflow Sensor");
// pipeline
const pipe = [
  ["Chest electrodes", "ECG (3 leads) + parasternal EMG", C.accent5],
  ["Breath features", "EMG burst area & duration, ΔHR, R-amplitude", C.accent6],
  ["Classifier", "trained per user on 3-breath patterns", C.accent4],
  ["Command", "YES · NO · HELP · PAIN …", C.accent3],
];
pipe.forEach(([h, t, col], i) => {
  const x = 0.6 + i * 3.13;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.45, w: 2.65, h: 0.9, rectRadius: 0.08, fill: { color: col, transparency: 88 },
    line: { color: col, width: 1 }, objectName: nm("pipe") });
  s.addText([br(h, { bold: true, fontSize: 15, color: C.text2 }), T(t, { fontSize: 12 })], { x: x + 0.12, y: 1.47, w: 2.41, h: 0.86,
    align: "center", valign: "middle", color: C.text1, margin: 0, isTextBox: true, objectName: nm("pipetext") });
  if (i < 3) arrow(s, x + 2.7, 1.9, 0.38);
});
card(s, { x: 0.6, y: 2.55, w: 3.9, h: 2.15, label: "LONG-TERM GOAL", color: C.accent1, body: [
  T("A wearable, airflow-free interface that lets stroke survivors who cannot speak communicate basic needs by breathing short patterns."),
] });
card(s, { x: 4.72, y: 2.55, w: 3.9, h: 2.15, label: "RATIONALE", color: C.accent5, body: [
  bul("Often the last voluntary output left"),
  bul("EMG = drive; ECG = volume effects"),
  bul("3 breaths × 9 types → 729 patterns", { breakLine: false }),
] });
card(s, { x: 8.84, y: 2.55, w: 3.86, h: 2.15, label: "OBJECTIVE", color: C.accent4, body: [
  T("15 healthy adults trace breath patterns while we record spirometer, EMG and ECG; measure agreement and how many commands EMG + ECG classify."),
] });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.88, w: 12.1, h: 0.62, rectRadius: 0.08, fill: { color: C.accent1, transparency: 80 },
  line: { color: C.accent1, width: 0.75 }, objectName: "prelimStrip" });
s.addText([T("PRELIMINARY DATA   ", { bold: true, color: C.text2, fontSize: 12, charSpacing: 2 }),
  T("Open dataset, 8 adults: spirometer volume rebuilt from ECG + EMG at r = 0.64 vs. 0.53 (EMG) and 0.42 (ECG); combined better in 8/8 (p = .008)")],
  { x: 0.8, y: 4.88, w: 11.7, h: 0.62, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "prelimText" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.68, w: 12.1, h: 1.17, rectRadius: 0.08, fill: { color: C.text2 },
  line: { color: C.text2 }, objectName: "hypBanner" });
s.addText([T("CENTRAL HYPOTHESIS   ", { bold: true, color: C.accent2, fontSize: 12, charSpacing: 2 }),
  T("The instructed breath pattern (IV) drives EMG/ECG features enough that ECG + EMG will track depth (r ≥ 0.6) and timing (±0.5 s) and classify ≥ 6 commands at ≥ 80% held-out accuracy, better than either signal alone (DVs: agreement, accuracy, bits/min).",
    { color: C.background1 })], { x: 0.85, y: 5.71, w: 11.6, h: 1.11, fontSize: 15, valign: "middle", margin: 0, isTextBox: true, objectName: "hypText" });
s.addNotes(`[Speaker B] Our long-term goal is a wearable, airflow-free interface: a stroke survivor who cannot speak produces a short breathing pattern, chest electrodes pick it up, and the system outputs a word such as YES, NO, HELP or PAIN.

RATIONALE. Why this goal? Breathing is often the last voluntary motor output that remains. Its signature appears in two complementary places: the EMG of the inspiratory muscles measures the neural DRIVE (when and how hard the person breathes), and the ECG reflects the CONSEQUENCES of the breath (heart-rate rise and R-wave amplitude change with lung volume). The ECG R-peaks also let us remove the cardiac artifact that contaminates chest EMG. We encode each command as three breaths, each varying in depth and duration, which gives 9 cubed = 729 possible patterns; we only need a handful that are maximally distinct. This project does not solve the whole gap; it establishes the measurement and decoding performance that a patient device would need.

OBJECTIVE. How we will do it: in 15 healthy adults, we will record a spirometer as the reference together with parasternal EMG and ECG while participants trace on-screen breathing targets. We assess (a) how well EMG and ECG features agree with spirometer tidal volume and inspiratory time, and (b) how many distinct three-breath commands can be classified from EMG and ECG alone on held-out trials.

CENTRAL HYPOTHESIS. The independent variable is the instructed breathing pattern (and, in the analysis, which signals we use: ECG, EMG or both). The dependent variables are agreement statistics, classification accuracy and information transfer rate. We hypothesize that combined ECG + EMG features will track tidal volume with a repeated-measures correlation of at least 0.6, track inspiratory time within plus or minus 0.5 seconds, and classify at least six commands with at least 80 percent held-out accuracy, outperforming either signal alone.

PRELIMINARY DATA. Before collecting our own data we tested this idea on the only open dataset we found with a spirometer and respiratory-muscle EMG recorded together (Biagetti et al., 2019): 8 healthy adults doing deep and normal breaths. The heartbeat is clearly visible inside that EMG signal, so we extracted an ECG from the same electrode. Training a model separately for each person and always testing it on data it had not seen, we rebuilt the spirometer volume waveform with a correlation of 0.64 using ECG plus EMG, compared with 0.53 for EMG alone and 0.42 for ECG alone. Combining the two helped in all 8 people (p = 0.008), and a time-shifted control stayed at chance. Breath timing was reconstructed better than breath size, which is why Aim 1 measures depth agreement directly, and why we use a dedicated ECG lead and the parasternal site.`);

// ================================================================== 4 SPECIFIC AIMS
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Background" });
kicker(s, "SPECIFIC AIMS");
title(s, "Two Independent Aims: Measure, Then Decode");
const aims = [
  { n: "1", col: C.accent5, title: "Quantify how accurately EMG and ECG track breath depth and duration",
    appr: "15 adults trace 3-breath targets (3 depths × 3 durations), about 240 breaths each. EMG burst area and duration and ECG ΔHR and R-amplitude are compared with spirometer Vₜ and Tᵢ.",
    impl: "Shows which signal carries depth and which carries timing, and how many depth levels are usable.",
    hyp: "H1a EMG area tracks Vₜ (r ≥ 0.6)  ·  H1b timing within ±0.5 s  ·  H1c ECG+EMG > either alone" },
  { n: "2", col: C.accent6, title: "Determine how many 3-breath commands EMG + ECG can decode",
    appr: "8 commands × 10 repetitions in randomized order. Classifiers use EMG + ECG only; leave-one-repetition-out cross-validation; accuracy vs. vocabulary size (2–8).",
    impl: "A realistic vocabulary size and information-transfer rate for a patient device.",
    hyp: "H2a above 12.5% chance  ·  H2b ECG+EMG > EMG > ECG  ·  H2c ≥ 4 commands at ≥ 80%" },
];
aims.forEach((a, i) => {
  const x = 0.6 + i * 6.2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 5.9, h: 4.35, rectRadius: 0.08, fill: { color: C.background1 },
    line: { color: "D5DBE2", width: 0.75 }, shadow: shadow(), objectName: nm("aimCard") });
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.72, w: 0.7, h: 0.7, fill: { color: a.col }, line: { color: a.col }, objectName: nm("aimBadge") });
  s.addText(a.n, { x: x + 0.25, y: 1.72, w: 0.7, h: 0.7, fontSize: 26, bold: true, color: C.background1, align: "center",
    valign: "middle", margin: 0, isTextBox: true, objectName: nm("aimNum") });
  s.addText(`Aim ${a.n}. ${a.title}`, { x: x + 1.15, y: 1.65, w: 4.5, h: 0.95, fontSize: 17, bold: true, color: C.text2,
    valign: "middle", margin: 0, isTextBox: true, objectName: nm("aimTitle") });
  s.addText([br("APPROACH", { bold: true, fontSize: 11, color: a.col, charSpacing: 2 }), br(a.appr, { fontSize: 14 }),
    br(" ", { fontSize: 6 }), br("IMPLICATION", { bold: true, fontSize: 11, color: a.col, charSpacing: 2 }), br(a.impl, { fontSize: 14 }),
    br(" ", { fontSize: 6 }), br("SUB-HYPOTHESES", { bold: true, fontSize: 11, color: a.col, charSpacing: 2 }), T(a.hyp, { fontSize: 14 })],
    { x: x + 0.3, y: 2.8, w: 5.3, h: 2.9, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: nm("aimBody") });
});
s.addText([T("Independent:  ", { bold: true, color: C.text2 }),
  T("Aim 1 is a per-breath agreement analysis against the spirometer; Aim 2 is a per-trial classification that never uses the spirometer. Either can succeed if the other does not.   "),
  T("Exploratory 2b: ", { bold: true, color: C.text2 }), T("decoding with the feedback trace hidden.")],
  { x: 0.6, y: 6.05, w: 12.1, h: 0.8, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "independence" });
s.addNotes(`[Speaker B] We have two independent specific aims, each written as title, approach and implication.

AIM 1: Quantify how accurately chest-surface EMG and ECG track the depth and duration of voluntary breaths. Approach: 15 healthy adults trace on-screen three-breath targets while we record spirometer, parasternal EMG and ECG at the same time. Every breath has an instructed depth (shallow, normal or deep) and duration (short, normal or long), which gives about 240 labeled breaths per person and 3,600 in total. For each breath we compare EMG features (inspiratory RMS area and burst duration) and ECG features (heart-rate change and R-amplitude modulation) with the spirometer's tidal volume and inspiratory time. Implication: this tells us which signal carries depth and which carries timing, and therefore how many depth levels a command code can use. That answers our original question of how many discrete levels we can distinguish.

AIM 2: Determine how many distinct three-breath commands can be decoded from EMG and ECG. Approach: the same participants perform eight commands, ten times each, in randomized order. The classifier sees only EMG and ECG; the spirometer is excluded. We train within each participant using leave-one-repetition-out cross-validation, so every test trial is unseen, and evaluate subsets of 2 to 8 commands to build an accuracy-versus-vocabulary curve. Implication: a realistic vocabulary size and information transfer rate for a patient device.

Independence: Aim 1 is an agreement analysis against the spirometer; Aim 2 is a classification analysis that never uses spirometer data. If absolute volume estimation in Aim 1 is poor, patterns can still be separable in Aim 2; if eight-way classification is weak, Aim 1 still yields valid agreement statistics and the vocabulary curve still finds a smaller usable set. Both aims come from one recording session. An exploratory Aim 2b tests whether commands still decode when participants cannot see their own green trace, which matters because patients will not have a spirometer.`);

// ================================================================== 5 METHODS AIM 1 SETUP
pres.addSection({ title: "Methods" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methods" });
kicker(s, "METHODS  ·  AIM 1  ·  EXPERIMENTAL SETUP");
title(s, "Aim 1 Setup: Sensors, Software and Participants");
image(s, "FigM1_system.png", 0.6, 1.45, 7.3, 1734, 729, "systemDiagram");
card(s, { x: 0.6, y: 4.7, w: 2.35, h: 2.15, label: "SUBJECTS", color: C.accent5, size: 15, body: [
  T("N = 15 healthy adults (recruit 18), 18–40 y; no cardiac, respiratory or neuromuscular disease")] });
card(s, { x: 3.075, y: 4.7, w: 2.35, h: 2.15, label: "CONDITIONS", color: C.accent4, size: 15, body: [
  T("3 depths (0.6 / 1.0 / 1.5× baseline Vₜ) × 3 durations; ~240 breaths per person")] });
card(s, { x: 5.55, y: 4.7, w: 2.35, h: 2.15, label: "CONTROLS", color: C.accent3, size: 15, body: [
  T("Seated upright, nose clip, landmark electrode sites, skin prep, no caffeine 2 h, randomized order")] });
const yApp = image(s, "FigM4_app_trial.png", 8.25, 1.45, 4.45, 1561, 900, "appScreenshot");
s.addText("Our BreathComm app: gray = target, green = live spirometer, NOW cursor; 1 kHz Arduino stream; event-marked CSV per trial",
  { x: 8.25, y: yApp + 0.06, w: 4.45, h: 0.55, fontSize: 11, italic: true, color: MUTED, margin: 0, isTextBox: true, objectName: "appCaption" });
card(s, { x: 8.25, y: 4.7, w: 4.45, h: 2.15, label: "VARIABLES", color: C.accent6, size: 15, body: [
  T("IV: ", { bold: true }), br("instructed depth (3) · duration (3) · feature set (ECG / EMG / both)"),
  T("DV: ", { bold: true }), T("rᵣₘ vs. spirometer Vₜ · Tᵢ bias & limits of agreement · depth-classification accuracy")] });
s.addNotes(`[Speaker C] Experimental setup for Aim 1.

HARDWARE. Three analog sensors feed an Arduino Uno. (1) The reference is a pneumotachograph: a flow tube with a mesh resistor and an NXP MPXV7002DP differential-pressure sensor, plus a disposable mouthpiece, filter and nose clip; the pressure drop is proportional to flow, which we integrate to volume. (2) ECG: an AD8232 single-lead front end with an on-board band-pass of about 0.5 to 40 Hz, electrodes below the right and left clavicles and a reference on the right lower rib cage; lead-off detection is wired to digital pins. (3) EMG: a MyoWare 2.0 sensor over the right second intercostal space, about 3 cm lateral to the sternum, over the parasternal intercostal muscle (Maarsingh et al., 2000), using the raw output. The Arduino samples all channels at 1 kHz with a hardware-timer interrupt so timing does not drift, and streams over USB. For electrical safety the laptop runs on battery during recording.

SOFTWARE. We built our own application, BreathComm, in Python. It calibrates each participant's resting breathing for 60 seconds, then scales every target to that person's baseline. During trials it scrolls the gray target from right to left past a NOW cursor and overlays the participant's real spirometer trace in green at its true magnitude, never auto-scaled. It writes one CSV per trial with every sample, plus event markers (trial start, target start, breath 1, 2, 3 start, target end) on the same time base as the data.

SUBJECTS AND CONDITIONS. 15 healthy adults aged 18 to 40 complete the study; we recruit 18 to allow for data loss. Exclusions: arrhythmia or pacemaker, respiratory disease, neuromuscular disease, heart-rate-altering medication, pregnancy, electrode-gel allergy. Within each three-breath trial, every breath has one of three depths (0.6, 1.0 or 1.5 times baseline tidal volume) and one of three durations (0.6, 1.0 or 1.35 times baseline inspiratory and expiratory time), giving about 240 labeled breaths per participant.

VARIABLES AND CONTROLS. Independent variables: instructed depth and duration (within-subject) and, in the analysis, the feature set. Dependent variables: repeated-measures correlation with spirometer tidal volume, Bland-Altman bias and limits of agreement for inspiratory time, and depth-classification accuracy. Controls: seated upright posture, landmark-based electrode placement, standard skin preparation, nose clip, no caffeine for two hours, and randomized trial order.`);

// ================================================================== 6 METHODS AIM 1 ANALYSIS
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methods" });
kicker(s, "METHODS  ·  AIM 1  ·  ANALYTICAL METHODS");
title(s, "Aim 1 Analysis: Agreement with Spirometry");
s.addText("SIGNAL PROCESSING (zero-phase Butterworth)", { x: 0.6, y: 1.5, w: 5.4, h: 0.3, fontSize: 12, bold: true, charSpacing: 1,
  color: C.accent1, margin: 0, isTextBox: true, objectName: "procLabel" });
const proc = [
  ["Spirometer", C.accent3, "Low-pass 10 Hz; flow → volume", "Vₜ (L), Tᵢ, Tₑ (s): reference only"],
  ["EMG", C.accent5, "20–400 Hz, 60 Hz notch, QRS gating from ECG, 100 ms RMS", "burst area (µV·s), burst duration (s)"],
  ["ECG", C.accent4, "0.5–40 Hz; Pan–Tompkins R-peaks", "ΔHR (bpm, 2 s lag), R-amplitude change (%)"],
];
proc.forEach(([name, col, f, out], i) => {
  const y = 1.9 + i * 1.32;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 5.4, h: 1.15, rectRadius: 0.08, fill: { color: col, transparency: 90 },
    line: { color: col, width: 0.75, transparency: 50 }, objectName: nm("procRow") });
  s.addText(name, { x: 0.75, y, w: 1.3, h: 1.15, fontSize: 15, bold: true, color: col, valign: "middle", margin: 0, isTextBox: true, objectName: nm("procName") });
  s.addText([br(f, { fontSize: 13 }), T("→ " + out, { fontSize: 13, bold: true, color: C.text2 })],
    { x: 2.05, y: y + 0.05, w: 3.85, h: 1.05, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: nm("procText") });
});
hypTable(s, [
  ["Hypothesis", "Test", "Criterion"],
  ["H1a  EMG area tracks Vₜ", "Repeated-measures correlation (Bakdash & Marusich, 2017)", "rᵣₘ ≥ 0.6, p < .05"],
  ["H1b  EMG timing matches Tᵢ", "Bland–Altman, repeated measures (Bland & Altman, 2007)", "|bias| < 0.1 s; LoA within ±0.5 s"],
  ["H1c  Combined beats single", "3-class depth accuracy; RM-ANOVA + Holm paired t", "ECG+EMG > EMG, > ECG"],
], 6.35, 1.5, 6.35, [1.95, 2.55, 1.85]);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.35, y: 4.2, w: 6.35, h: 1.5, rectRadius: 0.08, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "powerBox" });
s.addText([br("POWER ANALYSIS (a priori, α = .05, two-sided, 1−β = .80)", { bold: true, fontSize: 12, color: C.accent2, charSpacing: 1 }),
  T("H1c: +15 points accuracy, SD 15 → d", { fontSize: 15 }), T("z", { fontSize: 15, subscript: true }), br(" = 1.0 → n = 10", { fontSize: 15 }),
  T("At N = 15 the power is 0.95; H1a needs only n = 5", { fontSize: 15 })],
  { x: 6.6, y: 4.25, w: 5.9, h: 1.4, color: C.background1, valign: "middle", margin: 0, isTextBox: true, objectName: "powerText" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 6.05, w: 12.1, h: 0.8, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "statsConventions" });
s.addText([T("Conventions:  ", { bold: true, color: C.text2 }), T("α = .05 two-sided  ·  Holm correction within each family  ·  Shapiro–Wilk on paired differences → Friedman / Wilcoxon if non-normal  ·  analysis in Python (SciPy, statsmodels, pingouin)")],
  { x: 0.85, y: 6.05, w: 11.6, h: 0.8, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "statsConventionsText" });
s.addNotes(`[Speaker D] Analytical methods for Aim 1.

PROCESSING. All filters are zero-phase Butterworth. The spirometer flow is low-pass filtered at 10 Hz and integrated to volume; each breath is segmented at flow zero-crossings to give tidal volume, inspiratory time and expiratory time. The spirometer is used only as the reference. The EMG is band-pass filtered from 20 to 400 Hz with a 60 Hz notch. Chest EMG is heavily contaminated by the heartbeat, so we use the R-peaks from our own ECG channel to blank 60 ms around each QRS complex before computing a 100 ms moving RMS envelope. From it we take the inspiratory burst area and burst duration. The ECG is band-passed from 0.5 to 40 Hz, and R-peaks are detected with the Pan-Tompkins algorithm; per breath we compute the heart-rate rise, with a 2-second lag window because respiratory sinus arrhythmia lags the breath, and the R-amplitude modulation, which follows lung volume almost instantly.

HYPOTHESES AND TESTS.
H1a: EMG burst area tracks spirometer tidal volume. Test: repeated-measures correlation, which uses every breath but accounts for the fact that 240 breaths from one person are not 240 independent people. Success: r of at least 0.6.
H1b: EMG burst duration matches spirometer inspiratory time. Test: Bland-Altman analysis for repeated measures, which reports the average error (bias) and the range containing 95 percent of breaths (limits of agreement). Success: bias under 0.1 s and limits within plus or minus 0.5 s.
H1c: combined features classify shallow, normal and deep breaths better than either alone. Test: per-participant three-class accuracy compared across feature sets with repeated-measures ANOVA and Holm-corrected paired t-tests; if normality fails we use Friedman and Wilcoxon tests. Alpha is 0.05, two-sided.

POWER. We assumed combined features improve depth accuracy by 15 percentage points with a standard deviation of the difference of 15, so Cohen's d_z = 1.0. For 80 percent power at alpha 0.05 that needs 10 participants; with our N of 15 the power is 0.95. The correlation hypothesis needs only about 5. Our overall sample size is set by Aim 2, shown in two slides.`);

// ================================================================== 7 METHODS AIM 2 SETUP
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methods" });
kicker(s, "METHODS  ·  AIM 2  ·  EXPERIMENTAL SETUP");
title(s, "Aim 2 Setup: Eight Breath Commands, Randomized");
image(s, "FigM3_commands.png", 0.6, 1.4, 7.4, 2160, 876, "commandSet");
s.addText("Session timeline (≈ 90 min per participant)", { x: 0.6, y: 4.5, w: 7.4, h: 0.3, fontSize: 12, bold: true, charSpacing: 1,
  color: C.accent1, margin: 0, isTextBox: true, objectName: "timelineLabel" });
image(s, "FigM2_timeline.png", 0.6, 4.8, 6.0, 1766, 612, "timeline");
card(s, { x: 8.3, y: 1.4, w: 4.4, h: 1.6, label: "ONE TRIAL ≈ 19 s", color: C.accent3, size: 15, body: [
  T("3-2-1 countdown → ≤ 12 s three-breath target → 1 s post-roll → 3 s rest")] });
card(s, { x: 8.3, y: 3.15, w: 4.4, h: 2.05, label: "ORDER", color: C.accent4, size: 15, body: [
  bul("8 commands × 10 reps = 80 trials, 4 blocks of 20"),
  bul("Block-randomized, no back-to-back repeats"),
  bul("Word↔pattern mapping randomized per person", { breakLine: false })] });
card(s, { x: 8.3, y: 5.35, w: 4.4, h: 1.5, label: "VARIABLES", color: C.accent6, size: 15, body: [
  T("IV: ", { bold: true }), br("command · vocabulary size · feature set"),
  T("DV: ", { bold: true }), T("held-out accuracy, κ, bits/min")] });
s.addNotes(`[Speaker C] Experimental setup for Aim 2. The hardware and software are the same as in Aim 1; what changes is the task.

COMMAND SET. Each command is three breaths. Each breath has a depth, a duration, a shape (smooth, sharp, slow ramp, or a breath-hold plateau) and a pause, and the whole command lasts at most 12 seconds. These eight patterns come straight from our app's template generator and are scaled to each participant's calibrated baseline. We widened the depth levels to 0.6, 1.0 and 1.5 times baseline, because natural breath-to-breath variability would blur smaller steps. The mapping between words and patterns is randomized for every participant, so a difference between YES and NO reflects the breathing pattern, not the meaning of the word.

TRIAL AND ORDER. One trial is about 19 seconds: a 3-2-1-GO countdown, the target of up to 12 seconds, 1 second of extra recording, and 3 seconds of rest. Each participant performs 8 commands times 10 repetitions = 80 trials, in four blocks of 20. The app generates a block-randomized order with no command repeated back-to-back, and stores the random seed.

TIMELINE (about 90 minutes). Consent and screening, 10 minutes; skin preparation and sensor placement, 15; signal check, 3; calibration (60 s of quiet breathing), 3; training on all eight commands with feedback, 12; four recording blocks of about 7 minutes with 2-minute rests between them, in which we check for dizziness or tingling from hyperventilation and stop if symptoms persist; then an 8-minute exploratory block of 24 trials with the green trace hidden (Aim 2b); and a 3-minute debrief. Calibration comes first because every target is scaled to it; training comes before recording to keep learning effects out of the dataset; and the no-feedback block comes last so it cannot contaminate the main data. Its possible confound with fatigue is acknowledged.

VARIABLES. Independent: command identity (8 levels), vocabulary size in the analysis (2, 3, 4, 6, 8) and feature set. Dependent: held-out classification accuracy, Cohen's kappa, and information transfer rate in bits per minute.`);

// ================================================================== 8 METHODS AIM 2 ANALYSIS
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methods" });
kicker(s, "METHODS  ·  AIM 2  ·  ANALYTICAL METHODS");
title(s, "Aim 2 Analysis: Classifying Unseen Trials");
const flow = [
  ["Features", "3 breaths × ~8 EMG/ECG features + envelopes; no spirometer data", C.accent5],
  ["Classifier", "Shrinkage LDA (primary), RBF-SVM (secondary), trained per participant", C.accent6],
  ["Validation", "Leave-one-repetition-out (10 folds); scaling and selection inside folds", C.accent4],
  ["Outputs", "Accuracy, balanced accuracy, κ, confusion matrix, Wolpaw ITR (bits/min)", C.accent3],
];
flow.forEach(([h, t, col], i) => {
  const y = 1.5 + i * 1.33;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 5.4, h: 1.05, rectRadius: 0.08, fill: { color: col, transparency: 90 },
    line: { color: col, width: 0.75, transparency: 50 }, objectName: nm("flowBox") });
  s.addText([br(h, { bold: true, fontSize: 15, color: col }), T(t, { fontSize: 13 })], { x: 0.8, y, w: 5.05, h: 1.05,
    color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: nm("flowText") });
  if (i < 3) s.addShape(pres.shapes.LINE, { x: 3.3, y: y + 1.07, w: 0, h: 0.24, line: { color: C.text2, width: 2, endArrowType: "triangle" }, objectName: nm("flowArrow") });
});
hypTable(s, [
  ["Hypothesis", "Test", "Criterion"],
  ["H2a  Above chance", "Per person: permutation test; group: one-sample t vs. 12.5%", "p < .05"],
  ["H2b  ECG+EMG > EMG > ECG", "RM-ANOVA + Holm paired t", "p < .05"],
  ["H2c  Vocabulary size", "Mean accuracy (95% CI) at 2, 3, 4, 6, 8 commands", "largest set ≥ 80%"],
  ["2b  No feedback", "Paired t, feedback vs. hidden", "report drop"],
], 6.35, 1.5, 6.35, [2.05, 2.75, 1.55]);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.35, y: 4.15, w: 6.35, h: 2.69, rectRadius: 0.08, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "powerBox2" });
s.addText([br("POWER ANALYSIS: SETS THE SAMPLE SIZE", { bold: true, fontSize: 12, color: C.accent2, charSpacing: 1 }),
  T("H2b: +8 points, SD 10 → d", { fontSize: 16 }), T("z", { fontSize: 16, subscript: true }), br(" = 0.8 → n = 14.3", { fontSize: 16 }),
  br("N = 15 completers (power 0.82); recruit 18", { fontSize: 16, bold: true }),
  T("Per person: 80 trials give 98% power vs. 12.5% chance", { fontSize: 16 })],
  { x: 6.6, y: 4.25, w: 5.9, h: 2.49, color: C.background1, valign: "middle", margin: 0, isTextBox: true, objectName: "powerText2" });
s.addNotes(`[Speaker D] Analytical methods for Aim 2.

PIPELINE. For each trial we segment the three breaths from the EMG bursts, not from the spirometer, and extract about eight EMG and ECG features per breath, plus downsampled EMG and heart-rate envelopes. Spirometer data never enter the classifier, because a patient device will not have one. The primary classifier is shrinkage linear discriminant analysis, which works well with few trials per class; an RBF support vector machine is a secondary comparison. Classifiers are trained within each participant. Validation is leave-one-repetition-out: each of ten folds holds out one repetition of every command, and feature scaling, feature selection and vocabulary-subset selection are fitted on the training folds only, so no information leaks from test trials. We report accuracy, balanced accuracy, Cohen's kappa, the confusion matrix, and the Wolpaw information transfer rate in bits per minute.

HYPOTHESES.
H2a: eight-command accuracy is above chance (12.5 percent). Per participant we use a label-permutation test with 1,000 shuffles; across participants, a one-sample t-test against 12.5 percent.
H2b: combined ECG + EMG beats EMG alone, which beats ECG alone: repeated-measures ANOVA with Holm-corrected paired t-tests (Friedman and Wilcoxon if normality fails).
H2c: we compute mean accuracy with 95 percent confidence intervals for vocabularies of 2, 3, 4, 6 and 8 commands; the largest vocabulary averaging at least 80 percent is our "reliable vocabulary". We expect at least four, and predict six.
Exploratory 2b: a paired t-test of accuracy with and without visual feedback.

POWER. This is the analysis that sets the sample size. We assumed combined features improve eight-class accuracy over EMG alone by 8 percentage points with a standard deviation of 10, so d_z = 0.8. For 80 percent power at alpha 0.05, two-sided, that needs 14.3 participants, so N = 15 completers gives a power of 0.82, and we recruit 18 to allow for data loss. Within each participant, 80 trials give 98 percent power to detect a true accuracy of 30 percent against 12.5 percent chance (binomial test; 16 of 80 correct is already significant). Calculations were done in statsmodels, equivalent to G*Power (Faul et al., 2007).`);

// ================================================================== 9 RESULTS AIM 1
pres.addSection({ title: "Expected results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Expected results" });
kicker(s, "EXPECTED RESULTS  ·  AIM 1");
title(s, "Expected: EMG Tracks Depth and Timing; ECG Adds to It");
image(s, "Fig1_Aim1_mockup.png", 0.6, 1.4, 6.55, 2117, 1797, "figure1");
s.addText([T("Figure 1. ", { bold: true }), T("Agreement of EMG/ECG with spirometry (N = 15, 3,600 breaths). (A) Example trial: volume, EMG RMS, heart rate. (B) EMG area vs. Vₜ, repeated-measures correlation. (C) Bland–Altman of Tᵢ. (D) Depth accuracy by feature set; RM-ANOVA + Holm paired t; dotted = chance.")],
  { x: 7.45, y: 1.4, w: 5.25, h: 1.95, fontSize: 12, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "fig1Caption" });
statTile(s, 7.45, 3.1, 2.55, 1.6, "rᵣₘ = 0.74", "EMG area vs. Vₜ, p < .001", C.accent5);
statTile(s, 10.15, 3.1, 2.55, 1.6, "−0.07 s", "Tᵢ bias; LoA −0.46 to +0.31 s", C.accent3);
statTile(s, 7.45, 4.9, 5.25, 1.6, "79% vs. 49%", "3-level depth accuracy, ECG+EMG vs. ECG (chance 33%), p < .001", C.accent6);
mockTag(s, 7.45, 6.6);
s.addNotes(`[Speaker D] This is a mock-up of Figure 1 for Aim 1. The values are simulated, chosen to be physiologically plausible, and are not data.

Panel A shows what one trial will look like: the command "YES", shallow-deep-shallow. On top is spirometer volume in liters with the target dashed, then the EMG RMS envelope in microvolts, then instantaneous heart rate in beats per minute. Gray bands mark the three inspirations. The EMG bursts scale with breath size and the heart rate rises with the deep breath, with a lag.

Panel B is the key Aim 1 result: EMG inspiratory area in microvolt-seconds against spirometer tidal volume in liters, colored by instructed depth, with one line per participant from the repeated-measures correlation. We expect r_rm around 0.74 with a 95 percent confidence interval of 0.71 to 0.77, which would support H1a.

Panel C is a Bland-Altman plot of inspiratory time: the x-axis is the mean of the two methods and the y-axis is EMG minus spirometer, in seconds. We expect a bias near minus 0.07 seconds, with 95 percent limits of agreement from about minus 0.46 to plus 0.31 seconds, within our plus or minus 0.5 second criterion for H1b.

Panel D shows per-participant accuracy for classifying shallow, normal and deep breaths with ECG, EMG or both. We expect about 49 percent for ECG alone, 71 for EMG and 79 for the combination, against 33 percent chance. A repeated-measures ANOVA and Holm-corrected paired t-tests would test H1c. In the final report every panel keeps these labeled axes with units, and the statistics appear on the figure and in the caption.`);

// ================================================================== 10 RESULTS AIM 2
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Expected results" });
kicker(s, "EXPECTED RESULTS  ·  AIM 2");
title(s, "Expected: About Six Commands Decodable at 80% or Better");
image(s, "Fig2_Aim2_mockup.png", 0.6, 1.4, 6.5, 2081, 1795, "figure2");
s.addText([T("Figure 2. ", { bold: true }), T("Command decoding on held-out trials (N = 15). (A) 8-command confusion matrix, ECG+EMG. (B) Accuracy vs. vocabulary size; dashed = 80% criterion. (C) Per-participant 8-command accuracy; one-sample t vs. chance, Holm paired t. (D) Information transfer rate, 19 s per trial.")],
  { x: 7.45, y: 1.4, w: 5.25, h: 1.95, fontSize: 12, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "fig2Caption" });
statTile(s, 7.45, 3.1, 2.55, 1.6, "74%", "8-command accuracy, κ = 0.70 (chance 12.5%)", C.accent6);
statTile(s, 10.15, 3.1, 2.55, 1.6, "6", "largest vocabulary at ≥ 80% accuracy", C.accent3);
statTile(s, 7.45, 4.9, 5.25, 1.6, "≈ 4.6 bits/min", "information transfer rate at 6 commands (ECG+EMG)", C.accent5);
mockTag(s, 7.45, 6.6);
s.addNotes(`[Speaker D] Figure 2 is the mock-up for Aim 2, again with simulated values.

Panel A is the confusion matrix for eight commands using combined ECG + EMG on held-out trials, pooled across 15 participants; each cell is the percent of trials of the target command, shown on the rows, that were predicted as the command on the columns. Most errors fall between patterns that share a deep breath in the same position. We expect overall accuracy around 74 percent with a Cohen's kappa of 0.70, well above the 12.5 percent chance level, supporting H2a.

Panel B is our answer to "how many commands": accuracy against vocabulary size for each feature set, with the dotted chance curve and the dashed 80 percent criterion. We expect the combined features to stay at or above 80 percent up to six commands, which would support H2c.

Panel C shows each participant's eight-command accuracy for ECG, EMG and both, with lines connecting the same person. We expect about 31, 62 and 74 percent, with the combination significantly higher than EMG alone (Holm-corrected paired t), which supports H2b.

Panel D converts accuracy into an information transfer rate using the Wolpaw formula and 19 seconds per command. We expect about 4.6 bits per minute at six commands, which lets us compare the interface with other assistive-communication systems.

In summary: if these results hold, a chest-worn ECG plus a single EMG channel could give a stroke survivor about six reliable commands, enough for YES, NO, HELP, PAIN, WATER and STOP, without any airflow sensor. Thank you; we welcome your questions.`);

// ================================================================== 11 WORKS CITED
pres.addSection({ title: "References" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "References" });
kicker(s, "WORKS CITED");
title(s, "Works Cited");
const refs = [
  [["American Stroke Association. (n.d.). "], ["Ischemic stroke (clots)", 1], [". https://www.stroke.org/en/about-stroke/types-of-stroke/ischemic-stroke-clots"]],
  [["Bakdash, J. Z., & Marusich, L. R. (2017). Repeated measures correlation. "], ["Frontiers in Psychology, 8", 1], [", 456."]],
  [["Biagetti, G., Carnielli, V. P., Crippa, P., Falaschetti, L., Scacchia, V., Scalise, L., & Turchetti, C. (2019). Dataset from spirometer and sEMG wireless sensor for diaphragmatic respiratory activity monitoring. "], ["Data in Brief, 25", 1], [", 104217."]],
  [["Bland, J. M., & Altman, D. G. (2007). Agreement between methods of measurement with multiple observations per individual. "], ["Journal of Biopharmaceutical Statistics, 17", 1], ["(4), 571–582."]],
  [["Centers for Disease Control and Prevention. (n.d.). "], ["Stroke facts", 1], [". https://www.cdc.gov/stroke/"]],
  [["Charlton, P. H., Bonnici, T., Tarassenko, L., et al. (2016). An assessment of algorithms to estimate respiratory rate from the electrocardiogram and photoplethysmogram. "], ["Physiological Measurement, 37", 1], ["(4), 610–626."]],
  [["Faul, F., Erdfelder, E., Lang, A.-G., & Buchner, A. (2007). G*Power 3: A flexible statistical power analysis program. "], ["Behavior Research Methods, 39", 1], ["(2), 175–191."]],
  [["Hermens, H. J., Freriks, B., Disselhorst-Klug, C., & Rau, G. (2000). Development of recommendations for SEMG sensors and sensor placement procedures. "], ["Journal of Electromyography and Kinesiology, 10", 1], ["(5), 361–374."]],
  [["Hirsch, J. A., & Bishop, B. (1981). Respiratory sinus arrhythmia in humans: How breathing pattern modulates heart rate. "], ["American Journal of Physiology, 241", 1], ["(4), H620–H629."]],
  [["Maarsingh, E. J. W., van Eykern, L. A., Sprikkelman, A. B., Hoekstra, M. O., & van Aalderen, W. M. C. (2000). Respiratory muscle activity measured with a noninvasive EMG technique. "], ["Journal of Applied Physiology, 88", 1], ["(6), 1955–1961."]],
  [["Moody, G. B., Mark, R. G., Zoccola, A., & Mantero, S. (1985). Derivation of respiratory signals from multi-lead ECGs. "], ["Computers in Cardiology, 12", 1], [", 113–116."]],
  [["Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm. "], ["IEEE Transactions on Biomedical Engineering, 32", 1], ["(3), 230–236."]],
  [["Plotkin, A., Sela, L., Weissbrod, A., Kahana, R., Haviv, L., Yeshurun, Y., Soroker, N., & Sobel, N. (2010). Sniffing enables communication and environmental control for the severely disabled. "], ["Proceedings of the National Academy of Sciences, 107", 1], ["(32), 14413–14418."]],
  [["Similowski, T., Catala, M., Rancurel, G., & Derenne, J. P. (1996). Impairment of central motor conduction to the diaphragm in stroke. "], ["American Journal of Respiratory and Critical Care Medicine, 154", 1], ["(2), 436–441."]],
  [["Stipancic, K. L., Borders, J. C., Brates, D., & Thibeault, S. L. (2019). Prospective investigation of incidence and co-occurrence of dysphagia, dysarthria, and aphasia following ischemic stroke. "], ["American Journal of Speech-Language Pathology, 28", 1], ["(1), 188–194."]],
  [["Wolpaw, J. R., Birbaumer, N., McFarland, D. J., Pfurtscheller, G., & Vaughan, T. M. (2002). Brain–computer interfaces for communication and control. "], ["Clinical Neurophysiology, 113", 1], ["(6), 767–791."]],
];
function refRuns(list) {
  const out = [];
  list.forEach((parts, i) => parts.forEach(([t, it], j) => out.push({ text: t, options: {
    italic: !!it, breakLine: j === parts.length - 1 && i < list.length - 1, paraSpaceAfter: 5, indentLevel: 0 } })));
  return out;
}
s.addText(refRuns(refs.slice(0, 9)), { x: 0.6, y: 1.45, w: 5.95, h: 5.45, fontSize: 12, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "refsLeft" });
s.addText(refRuns(refs.slice(9)), { x: 6.75, y: 1.45, w: 5.95, h: 5.45, fontSize: 12, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "refsRight" });
s.addNotes("Works cited, in APA format. Displayed but not discussed.");

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
});
