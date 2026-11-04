// Step 7 (soglia): la presentazione di 12-15 minuti in PowerPoint, con le note del relatore.
//
// Tutti i numeri vengono da ~/tesi_h1_work/results/soglia/slide/slide_dati.json (scripts/soglia_slide_dati.py), che
// per ognuno indica il file di origine (results/soglia/tracciabilita.md). Qui non si scrive nessun numero di
// risultato a mano: solo testo, parametri dei criteri e impaginazione.
// Uso: NODE_PATH=/opt/homebrew/lib/node_modules node scripts/soglia_slide.js
const fs = require("fs");
const path = require("path");
const os = require("os");
const pptxgen = require("pptxgenjs");

const SKILL = process.env.PPTX_SKILL;
const RES = process.env.TESI_RESULTS || path.join(os.homedir(), "tesi_h1_work/results");
const DIR = path.join(RES, "soglia/slide");
const DATI = JSON.parse(fs.readFileSync(path.join(DIR, "slide_dati.json"), "utf8"));
const V = DATI.valori;
const OUT = path.join(DIR, "presentazione_H1.pptx");

// Valore formattato: T("r1") = "51,4 / 52,0 / 54,4"; T("r1", 0) = "51,4"
function T(k, i) {
  if (!(k in V)) throw new Error("manca il valore " + k);
  const t = V[k].t;
  if (i === undefined) return Array.isArray(t) ? t.join(" / ") : t;
  return t[i];
}
const N = (k) => V[k].v;
const CIT = Object.fromEntries(DATI.citazioni.map((c) => [c.key, c]));
const Q = (k) => `“${CIT[k].testo}”`;
const QA = (k) => `${CIT[k].autore}${CIT[k].dove ? ", " + CIT[k].dove : ""}`;

// ------------------------------------------------------------------------------------------
// Tema
// ------------------------------------------------------------------------------------------
const THEME = {
  name: "Tesi H1",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C1C1C", lt1: "FFFFFF", dk2: "15323A", lt2: "EEF3F3",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "6250D6", accent5: "7A7975", accent6: "E34948",
    hlink: "2A78D6", folHlink: "6250D6",
  },
};
const K = THEME.colors;
const INK2 = "52514E", GRID = "E4E3DF", NEUTRO = "7A7975", CHIARO = "D5E3E5";
const SESS = ["15323A", "2F7A86", "7FB6BD"];        // S1, S2, S5: una tinta, dal più scuro
const MET = { PCA: "2A78D6", FA: "EB6834", GPFA: "1BAF7A", Isomap: "EDA100", UMAP: "E87BA4", CEBRA: "008300",
  LFADS: "6250D6", ridge: "E34948", rif: NEUTRO };    // palette.py: un colore fisso per metodo

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                          // 13,33 × 7,5 pollici
pres.author = "Valerio Berardocco";
pres.title = "Neural manifolds for brain computer interface applications";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };

const TITOLO = { x: 0.6, y: 0.32, w: 12.1, h: 1.1 };
pres.defineSlideMaster({
  title: "APERTURA", background: { color: K.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.9, w: 11.7, h: 2.2, fontSize: 40, bold: true,
      color: "FFFFFF", valign: "bottom", align: "left", fontFace: "Cambria" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.4, w: 11.7, h: 1.8, fontSize: 20,
      color: CHIARO, valign: "top", align: "left", fontFace: "Calibri" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENUTO", background: { color: "FFFFFF" },
  objects: [{ placeholder: { options: { name: "title", type: "title", ...TITOLO, fontSize: 26, bold: true,
    color: K.dk2, valign: "top", align: "left", fontFace: "Cambria" }, text: "" } }],
  slideNumber: { x: 12.35, y: 7.02, w: 0.6, h: 0.3, fontSize: 11, color: NEUTRO, fontFace: "Calibri" },
});
pres.defineSlideMaster({
  title: "SCURO", background: { color: K.dk2 },
  objects: [{ placeholder: { options: { name: "title", type: "title", ...TITOLO, fontSize: 26, bold: true,
    color: "FFFFFF", valign: "top", align: "left", fontFace: "Cambria" }, text: "" } }],
  slideNumber: { x: 12.35, y: 7.02, w: 0.6, h: 0.3, fontSize: 11, color: CHIARO, fontFace: "Calibri" },
});

// ------------------------------------------------------------------------------------------
// Pezzi riusati
// ------------------------------------------------------------------------------------------
let nOggetti = 0;
const nome = (p) => `${p}_${++nOggetti}`;

function nuova(master, sezione, titolo, note) {
  const s = pres.addSlide({ masterName: master, sectionTitle: sezione });
  s.addText(titolo, { placeholder: "title" });
  s.addNotes(note);
  return s;
}

function testo(s, t, o) {
  s.addText(t, { fontSize: 16, color: K.dk1, margin: 0, valign: "top", isTextBox: true, objectName: nome("testo"), ...o });
}

function stat(s, x, y, w, numero, etichetta, o = {}) {
  s.addText(numero, { x, y, w, h: 0.75, fontSize: o.size || 36, bold: true, color: o.color || K.accent2, margin: 0,
    valign: "bottom", isTextBox: true, objectName: nome("numero") });
  s.addText(etichetta, { x, y: y + 0.8, w, h: o.h || 0.75, fontSize: 14, color: o.labelColor || INK2, margin: 0,
    valign: "top", isTextBox: true, objectName: nome("etichetta") });
}

function scheda(s, x, y, w, h, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: o.fill || K.lt2 }, line: { color: o.fill || K.lt2 },
    rectRadius: 0.08, objectName: nome("scheda") });
}

function citazione(s, k, x, y, w, h = 0.75, o = {}) {
  s.addText([
    { text: Q(k), options: { italic: true, color: o.color || K.dk2, breakLine: true } },
    { text: QA(k), options: { fontSize: 11, color: o.autore || NEUTRO } },
  ], { x, y, w, h, fontSize: 13, margin: 0, valign: "top", isTextBox: true, objectName: nome("citazione") });
}

function cerchio(s, x, y, d, t, o = {}) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: o.fill || K.accent2 }, line: { color: o.fill || K.accent2 },
    objectName: nome("cerchio") });
  s.addText(t, { x, y, w: d, h: d, fontSize: o.size || 18, bold: true, color: "FFFFFF", align: "center", valign: "middle",
    margin: 0, isTextBox: true, objectName: nome("cerchio_testo") });
}

// Opzioni volutamente semplici: PowerPoint ha "riparato" una prima versione con carattere +mn-lt (scritto anche in
// <a:cs>), scala logaritmica, tratteggi, barre impilate e un colore per barra.
const ASSI = {
  catAxisLabelFontFace: "Calibri", valAxisLabelFontFace: "Calibri", catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  catAxisLabelColor: INK2, valAxisLabelColor: INK2, valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
  legendFontFace: "Calibri", legendFontSize: 12, dataLabelFontFace: "Calibri", dataLabelFontSize: 11,
  dataLabelColor: K.dk1, catAxisTitleFontFace: "Calibri", valAxisTitleFontFace: "Calibri", catAxisTitleFontSize: 12,
  valAxisTitleFontSize: 12, catAxisTitleColor: INK2, valAxisTitleColor: INK2,
};
const assi = (o) => ({ ...JSON.parse(JSON.stringify(ASSI)), ...o });   // copia nuova a ogni grafico

function tabella(s, righe, o) {
  const intest = righe[0].map((c) => ({ text: c, options: { bold: true, color: "FFFFFF", fill: { color: K.dk2 }, valign: "middle" } }));
  const corpo = righe.slice(1).map((r, i) => r.map((c) => (typeof c === "object" && c !== null && "text" in c ? c :
    { text: String(c), options: { fill: { color: i % 2 ? "FFFFFF" : "F6F8F8" } } })));
  s.addTable([intest, ...corpo], { fontFace: "Calibri", fontSize: o.fontSize || 13, color: K.dk1, valign: "middle",
    border: { type: "solid", pt: 0.5, color: "D9D8D3" }, margin: [0.04, 0.08, 0.04, 0.08], autoPage: false, ...o });
}
const evid = (t) => ({ text: t, options: { bold: true, color: K.dk2, fill: { color: "FCE6DA" } } });

// ------------------------------------------------------------------------------------------
// Note: il parlato si stima a 130 parole al minuto (scripts/soglia_slide_controlli.py)
// ------------------------------------------------------------------------------------------
const NOTE = (parlato, numeri, fonti) =>
  `PARLATO\n${parlato}\n\nNUMERI\n${numeri}${fonti ? `\n\nFONTI\n${fonti}` : ""}`;

// ==========================================================================================
// 1 · Titolo
// ==========================================================================================
pres.addSection({ title: "Apertura" });
{
  const s = pres.addSlide({ masterName: "APERTURA", sectionTitle: "Apertura" });
  s.addText("Neural manifolds for brain computer interface applications", { placeholder: "title" });
  s.addText([
    { text: "Valerio Berardocco", options: { bold: true, color: "FFFFFF", breakLine: true } },
    { text: "Università degli Studi Roma Tre · Relatore: Prof. Simone Ranaldi", options: { breakLine: true } },
    { text: "10 novembre 2026" },
  ], { placeholder: "body" });
  s.addNotes(NOTE(
    "Buongiorno. Presento il lavoro di tesi sui neural manifolds per le interfacce cervello-computer, sul dataset " +
    "FALCON H1. Il relatore è il professor Simone Ranaldi.",
    "Nessun numero."));
}

// ==========================================================================================
// 2 · Le domande
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Apertura", "Tre domande: il manifold c'è, come si confronta, quale metodo regge", NOTE(
    "Il lavoro risponde a tre domande. La prima: in questi dati c'è un manifold, cioè una struttura condivisa a bassa " +
    "dimensionalità che vada oltre il caso? La seconda: se c'è, come si confronta con i valori pubblicati, a parità di " +
    "canali e di preprocessing? La terza: quale metodo descrive meglio i dati, e quale regge quando si passa da un " +
    "giorno all'altro. Le prime due risposte arrivano nelle slide da 5 a 8, la terza da 9 a 13; alla fine riprendo le " +
    "tre risposte insieme.",
    "Nessun numero di risultato."));
  const D = [
    ["1", "Il manifold c'è?", "Struttura condivisa sopra il caso, e in senso forte", "slide 5, 6, 8"],
    ["2", "Come si confronta con la letteratura?", "Stessi criteri, canali e preprocessing delle fonti", "slide 7"],
    ["3", "Quale metodo descrive meglio i dati e regge tra i giorni?", "Fasi, co-smoothing, decoder, cross-sessione", "slide 9-13"],
  ];
  D.forEach(([n, dom, come, dove], i) => {
    const x = 0.6 + i * 4.1;
    scheda(s, x, 1.75, 3.85, 4.6);
    cerchio(s, x + 0.3, 2.05, 0.7, n);
    testo(s, dom, { x: x + 0.3, y: 2.95, w: 3.3, h: 1.6, fontSize: 21, bold: true, color: K.dk2, fontFace: "Cambria" });
    testo(s, come, { x: x + 0.3, y: 4.6, w: 3.3, h: 1.0, fontSize: 15, color: INK2 });
    testo(s, dove, { x: x + 0.3, y: 5.7, w: 3.3, h: 0.4, fontSize: 14, bold: true, color: K.accent2 });
  });
}

// ==========================================================================================
// 3 · Dataset
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Apertura",
    `Un partecipante umano, un compito a ${T("dof")} gradi di libertà fatto di ${T("fasi")} fasi di movimento`, NOTE(
    `Il dataset è FALCON H1: un partecipante umano con ${T("array_n")} array Utah nell'area della mano della corteccia ` +
    `motoria. I file contengono ${T("unita")} multi-unit; il paper FALCON ne riporta ${T("unita_falcon")}, e uso quelli ` +
    `dei file. Il compito è un movimento tentato, in open-loop: il partecipante segue un braccio virtuale a ${T("dof")} ` +
    `gradi di libertà. Ogni trial dura circa ${T("durata_trial")} secondi ed è una sequenza fissa di ${T("fasi")} fasi ` +
    `di movimento, separate da fasi di presentazione. Le condizioni sono ${T("condizioni")}: le fasi per due versioni ` +
    `del compito, che si alternano tra trial pari e dispari. Le sessioni sono ${T("held_in")} held-in e ` +
    `${T("held_out")} held-out, da ${T("giorni_min")} a ${T("giorni_max")} giorni dopo l'ultima held-in. Nella figura, ` +
    `un trial: le fasi in alto, sotto l'attività dei ${T("canali", 0)} canali attivi, ordinati per l'istante del loro massimo.`,
    `${T("unita")} multi-unit (README.md); ${T("unita_falcon")} nel paper FALCON (prompt); ${T("fasi")} fasi e ` +
    `${T("condizioni")} condizioni (registro, step4_robustezza.md); ${T("held_in")} held-in, ${T("held_out")} held-out, ` +
    `${T("giorni_min")}-${T("giorni_max")} giorni (results/sessions.csv); ${T("trial_sessione")} trial per sessione; ` +
    `trial di ${T("durata_trial")} s in S1 (registro); canali attivi ${T("canali")} (S1/S2/S5).`));
  const st = [
    [T("unita"), `multi-unit da ${T("array_n")} array Utah, area della mano (FALCON: ${T("unita_falcon")})¹`],
    [`${T("fasi")} fasi`, `di movimento in ogni trial; ${T("condizioni")} condizioni con le due versioni del compito`],
    [`${T("held_in")} + ${T("held_out")}`, `sessioni held-in e held-out, a ${T("giorni_min")}-${T("giorni_max")} giorni`],
    [`${T("trial_sessione")} trial`, `per sessione, di circa ${T("durata_trial")} s; movimento tentato in open-loop`],
  ];
  st.forEach(([n, e], i) => stat(s, 0.6, 1.6 + i * 1.3, 4.5, n, e, { size: 30, h: 0.5 }));
  s.addImage({ path: path.join(DIR, "fig_s03_trial.png"), x: 5.45, y: 1.6, w: 7.3, h: 7.3 / 1.52, objectName: nome("figura") });
  testo(s, `¹ Il paper FALCON riporta ${T("unita_falcon")} canali; i file NWB ne hanno ${T("unita")}.`,
    { x: 0.6, y: 6.85, w: 8, h: 0.35, fontSize: 11, color: NEUTRO });
}

// ==========================================================================================
// 4 · Metodi e metriche
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Apertura", "Sette metodi, confrontati con le stesse metriche", NOTE(
    "Confronto sette metodi, in tre famiglie. I lineari: PCA, Factor Analysis e GPFA, che aggiunge un modello del " +
    "tempo. I geometrici: Isomap e UMAP, che cercano strutture non lineari nelle distanze tra i punti. I deep: CEBRA, " +
    "che impara un'immersione con l'apprendimento contrastivo, e LFADS, una rete ricorrente che modella la dinamica. " +
    "Tutti sono valutati con le stesse metriche: la dimensionalità, il riconoscimento delle fasi con un classificatore a " +
    "dieci vicini, il co-smoothing sui canali nascosti, l'R quadro di un decoder della velocità e gli angoli principali " +
    "tra i sottospazi di giorni diversi. I numeri vengono dalle repliche con i bin di FALCON, su tre sessioni: S1, S2 e S5.",
    "Nessun numero di risultato (sette metodi, tre famiglie)."));
  const fam = [
    ["Lineari", [["PCA", MET.PCA], ["Factor Analysis", MET.FA], ["GPFA, con il tempo", MET.GPFA]]],
    ["Geometrici", [["Isomap", MET.Isomap], ["UMAP", MET.UMAP]]],
    ["Deep", [["CEBRA", MET.CEBRA], ["LFADS", MET.LFADS]]],
  ];
  fam.forEach(([f, metodi], i) => {
    const x = 0.6 + i * 4.1;
    scheda(s, x, 1.65, 3.85, 3.25);
    testo(s, f, { x: x + 0.3, y: 1.85, w: 3.3, h: 0.5, fontSize: 22, bold: true, color: K.dk2, fontFace: "Cambria" });
    metodi.forEach(([m, col], j) => {
      s.addShape(pres.shapes.OVAL, { x: x + 0.32, y: 2.62 + j * 0.62, w: 0.24, h: 0.24, fill: { color: col }, line: { color: col },
        objectName: nome("punto") });
      testo(s, m, { x: x + 0.7, y: 2.52 + j * 0.62, w: 2.9, h: 0.45, fontSize: 18 });
    });
  });
  testo(s, "Le stesse metriche per tutti", { x: 0.6, y: 5.2, w: 12, h: 0.45, fontSize: 18, bold: true, color: K.dk2 });
  const metr = ["dimensionalità", "riconoscimento delle fasi", "co-smoothing", "R² del decoder", "angoli principali"];
  metr.forEach((m, i) => {
    const x = 0.6 + i * 2.45;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.8, w: 2.3, h: 0.7, fill: { color: "FFFFFF" }, line: { color: K.dk2, width: 1.25 },
      rectRadius: 0.1, objectName: nome("metrica") });
    s.addText(m, { x, y: 5.8, w: 2.3, h: 0.7, fontSize: 15, color: K.dk2, align: "center", valign: "middle", margin: 0,
      isTextBox: true, objectName: nome("metrica_testo") });
  });
}

// ==========================================================================================
// 5 · Il segnale c'è ma è distribuito
// ==========================================================================================
pres.addSection({ title: "Il manifold c'è?" });
{
  const s = nuova("CONTENUTO", "Il manifold c'è?",
    "Nel singolo trial domina il rumore privato: la struttura condivisa è a bassa dimensionalità", NOTE(
    `Il primo risultato è che nel singolo trial domina il rumore privato di ogni canale. La PCA sui dati smussati ha ` +
    `un participation ratio di ${T("pr")} su ${T("canali", 0)} canali. Ma se medio le ripetizioni allineate di ogni ` +
    `condizione, a parità di punti, il participation ratio scende da ${T("pr_allineate", 0)} a ${T("pr_allineate", 3)} ` +
    `con sette ripetizioni; con finestre prese a caso resta intorno a ${T("pr_casuali", 3)}. Gran parte dello spettro ` +
    `è quindi rumore, e la PCA non lo distingue dal segnale, come scriveva già Yu nel 2009. La Factor Analysis separa ` +
    `le due parti: la varianza condivisa ha ${T("dim95_fa", 0)} dimensioni per il 95 per cento, uguale nelle tre ` +
    `sessioni. La quota condivisa di un canale è piccola, ${T("quota_conteggi")} per cento sui conteggi a 20 ` +
    `millisecondi, e sale a ${T("quota_sigma50")} con lo smoothing: è rumore di Poisson dei bin brevi, non assenza di struttura.`,
    `PR ${T("pr")} (S1, registro soglia/controllo); PR con 1-2-4-7 ripetizioni: allineate ${T("pr_allineate")}, ` +
    `casuali ${T("pr_casuali")} (rep/19250108T110520/02_rep.out.ipynb); FA ${T("dim95_fa")} dimensioni per il 95% ` +
    `(rep/tabelle/confronto.csv); quota condivisa ${T("quota_conteggi")}% → ${T("quota_sigma50")}% con σ = 50 ms ` +
    `(notebooks/02_new.ipynb, bin legacy).`,
    `${QA("yu_rumore")}: ${Q("yu_rumore")}`));
  s.addChart(pres.charts.LINE, [
    { name: "finestre allineate alle fasi", labels: N("pr_rip").map(String), values: N("pr_allineate") },
    { name: "finestre casuali (controllo)", labels: N("pr_rip").map(String), values: N("pr_casuali") },
  ], assi({ x: 0.5, y: 1.6, w: 6.9, h: 4.6, chartColors: [K.dk2, "A8A7A2"], lineSize: 3, lineDataSymbol: "circle",
    lineDataSymbolSize: 9, showValue: true, dataLabelPosition: "t", dataLabelFormatCode: "0.0", valAxisMinVal: 0,
    valAxisMaxVal: 60, valAxisMajorUnit: 10, showLegend: true, legendPos: "b", showCatAxisTitle: true,
    catAxisTitle: "ripetizioni mediate per condizione", showValAxisTitle: true, valAxisTitle: "participation ratio (S1)",
    showTitle: false, objectName: nome("grafico") }));
  stat(s, 7.9, 1.6, 4.8, T("pr"), `participation ratio del singolo trial su ${T("canali", 0)} canali (S1)`);
  stat(s, 7.9, 3.0, 4.8, `${T("dim95_fa", 0)} dimensioni`, "FA: 95% della varianza condivisa, uguale in S1, S2 e S5");
  stat(s, 7.9, 4.4, 4.8, `${T("quota_conteggi")}% → ${T("quota_sigma50")}%`,
    "quota condivisa per canale, conteggi a 20 ms → σ = 50 ms (bin legacy)", { size: 30 });
  citazione(s, "yu_rumore", 7.9, 5.95, 4.8, 0.8);
}

// ==========================================================================================
// 6 · Test contro il caso
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Il manifold c'è?",
    "La struttura condivisa supera tutti i nulli: nel senso debole il manifold c'è", NOTE(
    `C'è un manifold, almeno nel senso debole? Lo verifico contro modelli nulli. Con la Parallel Analysis confronto ` +
    `ogni autovalore dei dati con il 95° percentile dello stesso autovalore in 200 surrogati, in cui ogni canale è ` +
    `spostato nel tempo in modo circolare: l'autocorrelazione resta, le correlazioni tra canali spariscono. Nel ` +
    `grafico, S1: i primi ${T("kpa_02", 0)} autovalori stanno sopra la soglia. Sono ${T("kpa_02")} componenti in S1, ` +
    `S2 e S5, tra il ${T("kpaN_02", 2)} e l'${T("kpaN_02", 0)} per cento dei canali; con la pipeline di Gallego ` +
    `${T("kpa_gal")}. Il nullo di Altan, che mescola i bin, sui dati smussati dà soglie troppo basse: per questo uso il ` +
    `circular shift. Gli angoli principali tra sessioni sono sotto il 5° percentile del caso in ${T("angoli_sotto")} ` +
    `casi su ${T("angoli_tot")}, con tre nulli diversi, e l'indice di allineamento della FA vale ${T("indice_stesso")} ` +
    `contro ${T("indice_caso_min")}-${T("indice_caso_max")} del caso. CEBRA e LFADS, sui gemelli senza struttura, ` +
    `restano al caso. Come avverte Perich, applicare un metodo non basta: serve il confronto con il caso.`,
    `k_PA (circular shift, pipeline del notebook 02) ${T("kpa_02")}, cioè ${T("kpaN_02")}% di N; pipeline di Gallego ` +
    `${T("kpa_gal")} (registro soglia/2_pa_*); grafico: results/soglia/step2_spettri.csv; angoli ${T("angoli_sotto")} su ` +
    `${T("angoli_tot")} (rep/tabelle/confronto.md); indice ${T("indice_stesso")} contro ${T("indice_caso_min")}-` +
    `${T("indice_caso_max")} (results/crosssession/stability/report.md); gemelli ${T("gemelli_min")}-${T("gemelli_max")}% ` +
    `(rep/tabelle/confronto.csv), caso ${T("caso")}%.`,
    `${QA("cy_angoli")}: ${Q("cy_angoli")}\n${QA("perich")}: ${Q("perich")}`));
  s.addChart(pres.charts.LINE, [
    { name: "autovalori dei dati", labels: N("pa_ranghi").map(String), values: N("pa_dati") },
    { name: "95° percentile, circular shift", labels: N("pa_ranghi").map(String), values: N("pa_soglia_shift") },
    { name: "95° percentile, shuffle di Altan", labels: N("pa_ranghi").map(String), values: N("pa_soglia_shuffle") },
  ], assi({ x: 0.5, y: 1.6, w: 6.9, h: 4.7, chartColors: [K.dk2, K.accent2, "A8A7A2"], lineSize: 3,
    lineDataSymbol: "none", valAxisMinVal: 0, valAxisLabelFormatCode: "0", showLegend: true, legendPos: "b",
    showCatAxisTitle: true, catAxisTitle: "rango dell'autovalore (S1, z-score, σ = 50 ms)", showValAxisTitle: true,
    valAxisTitle: "autovalore", objectName: nome("grafico") }));
  stat(s, 7.9, 1.55, 4.8, T("kpa_02"), `componenti sopra il nullo in S1, S2, S5 (${T("kpaN_02", 2)}-${T("kpaN_02", 0)}% dei canali)`, { h: 0.55 });
  stat(s, 7.9, 2.85, 4.8, `${T("angoli_sotto")} su ${T("angoli_tot")}`, "angoli principali tra sessioni sotto il 5° percentile di tre nulli", { h: 0.55 });
  stat(s, 7.9, 4.15, 4.8, `${T("indice_stesso")} vs ${T("indice_caso_min")}-${T("indice_caso_max")}`,
    "indice di allineamento FA, stessa sessione contro il caso", { size: 30, h: 0.55 });
  testo(s, `Sui gemelli senza struttura CEBRA e LFADS restano al caso (${T("gemelli_min")}-${T("gemelli_max")}%; caso ${T("caso")}%).`,
    { x: 7.9, y: 5.45, w: 4.8, h: 0.6, fontSize: 14, color: INK2 });
  citazione(s, "perich", 7.9, 6.15, 4.8, 0.8);
}

// ==========================================================================================
// 7 · Rispetto alla letteratura
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Il manifold c'è?",
    "Alla pari con la letteratura H1 sta nella parte alta, e la dimensionalità cresce con i canali", NOTE(
    `Seconda domanda: come si confronta con la letteratura? Ho rifatto tre confronti alla pari, con regole decise prima ` +
    `di vedere i risultati. Con la pipeline di Gallego 2018 e 66 canali, i primi 12 PC spiegano il ${T("r1")} per ` +
    `cento: sotto la soglia del ${T("gallego_soglia")}, quindi H1 ha bisogno di più dimensioni. Con quella di ` +
    `Silvernagel e 96 canali servono ${T("r2")} componenti per l'80 per cento: in linea con ${T("silv_min")}-` +
    `${T("silv_max")}, ma anche il nullo cade in quella fascia, quindi questo confronto da solo non prova struttura. ` +
    `Con la Factor Analysis di Oby e Degenhart siamo in linea con Oby e al bordo alto per Degenhart, in linea solo in ` +
    `S2; qui il numero dipende dalla scelta del numero di fattori. Dichiarato a posteriori: per il 60 per cento servono ` +
    `${T("n60")} PC, contro ${T("gallego_m")} di Gallego e ${T("silv_60", 0)} e ${T("silv_60", 1)} di Silvernagel. A ` +
    `destra, la curva di saturazione: la dimensionalità cresce in modo lineare con i canali e non satura, come in ` +
    `Silvernagel. Le due citazioni in basso ricordano che la soglia è una convenzione.`,
    `R1 ${T("r1")}% (nullo ${T("r1_nullo")}%); R2 ${T("r2")} (nullo ${T("r2_nullo")}); R3 Oby ${T("r3_oby")}, Degenhart ` +
    `${T("r3_deg")}; 1e ${T("n60")} (nullo ${T("n60_nullo")}); curva: results/soglia/step1d_estrazioni.csv; tutti dal ` +
    `registro (esperimento soglia, condizioni 1a_gallego, 1b_silvernagel, 1c_oby, 1c_degenhart, 1d_saturazione_*). ` +
    `Valori delle fonti: docs/soglia/prompt.md e docs/soglia/regole_decisione.md.`,
    `${QA("cy_soglia")}: ${Q("cy_soglia")}\n${QA("gallego_arb")}: ${Q("gallego_arb")}`));
  const R = [
    ["Fonte", "Criterio alla pari", "Fonte: valore", "H1: S1 / S2 / S5", "Nullo", "Verdetto"],
    ["Gallego 2018", "varianza dei primi 12 PC, 66 canali", `≥ ${T("gallego_soglia")}% (media ${T("gallego_media")}%)`, `${T("r1")}%`, `${T("r1_nullo")}%`, "sotto"],
    ["Silvernagel 2026", "componenti per l'80%, 96 canali", `${T("silv_min")}-${T("silv_max")}`, T("r2"), T("r2_nullo"), "in linea"],
    ["Oby 2019", "dimensioni FA per il 95% condiviso, 90 canali", `${T("oby_min")}-${T("oby_max")}`, T("r3_oby"), "—", "in linea"],
    ["Degenhart 2020", "come Oby, 75 canali", `${T("deg_min")}-${T("deg_max")}`, T("r3_deg"), "—", "solo S2 in linea"],
    [{ text: "a posteriori (1e)", options: { italic: true, fill: { color: "FFFFFF" } } },
      { text: "PC per il 60%, 66 canali", options: { italic: true, fill: { color: "FFFFFF" } } },
      { text: `${T("gallego_m")} (Gallego); ${T("silv_60", 0)} e ${T("silv_60", 1)} (Silv.)`, options: { italic: true, fill: { color: "FFFFFF" } } },
      { text: T("n60"), options: { italic: true, fill: { color: "FFFFFF" } } },
      { text: T("n60_nullo"), options: { italic: true, fill: { color: "FFFFFF" } } },
      { text: "—", options: { italic: true, fill: { color: "FFFFFF" } } }],
  ];
  tabella(s, R, { x: 0.5, y: 1.6, w: 7.6, colW: [1.25, 1.65, 1.3, 1.3, 1.1, 1.0], fontSize: 12, rowH: 0.62, objectName: nome("tabella") });
  s.addImage({ path: path.join(DIR, "fig_s07_saturazione.png"), x: 8.35, y: 1.5, w: 4.5, h: 4.5 / 1.256, objectName: nome("figura") });
  testo(s, "S1, 10 estrazioni per N: nessuna misura satura tra 20 e 160 canali (R6)",
    { x: 8.4, y: 5.15, w: 4.4, h: 0.5, fontSize: 12, color: INK2 });
  citazione(s, "cy_soglia", 0.5, 6.1, 3.7, 0.75);
  citazione(s, "gallego_arb", 4.4, 6.1, 4.2, 0.75);
}

// ==========================================================================================
// 8 · In senso forte
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Il manifold c'è?",
    "C'è struttura non lineare, ma modesta, e nessuna dimensione intrinseca netta", NOTE(
    `E in senso forte, cioè un manifold non lineare con una dimensione intrinseca piccola? Qui la risposta è solo ` +
    `parziale. Isomap ricostruisce le distanze un po' meglio della PCA, ${T("iso3")} punti con tre dimensioni, mentre ` +
    `su un gemello lineare e gaussiano perderebbe ${T("iso3_gem")} punti, in tutti e cinque i gemelli: c'è un po' di ` +
    `struttura non lineare. Ma nessuno stimatore trova una dimensione intrinseca netta: TwoNN va da ${T("twonn_min")} ` +
    `a ${T("twonn_max")} secondo il campionamento, quasi uguale sul gemello. È quello che Altan descrive per dati ` +
    `rumorosi sopra una ventina di dimensioni. Questi numeri vengono dal notebook 03, con i vecchi bin.`,
    `Isomap − PCA: ${T("iso3")} punti a d = 3; gemelli ${T("iso3_gem")} (media), il migliore ${T("iso3_gem_max")}; ` +
    `TwoNN ${T("twonn_min")}-${T("twonn_max")}, gemello ${T("twonn_gem_min")}-${T("twonn_gem_max")} ` +
    `(notebooks/03_geometric.ipynb, bin legacy).`,
    `${QA("altan")}: ${Q("altan")}`));
  s.addChart(pres.charts.LINE, [
    { name: "dati veri", labels: N("iso_d").map(String), values: N("iso_dati") },
    { name: "gemelli lineari e gaussiani (media dei 5)", labels: N("iso_d").map(String), values: N("iso_gemelli") },
  ], assi({ x: 0.5, y: 1.6, w: 6.9, h: 4.7, chartColors: [K.dk2, "A8A7A2"], lineSize: 3, lineDataSymbol: "circle",
    lineDataSymbolSize: 8, valAxisLabelFormatCode: "0", showLegend: true, legendPos: "b", showCatAxisTitle: true,
    catAxisTitle: "dimensioni della mappa", showValAxisTitle: true, valAxisTitle: "vantaggio di Isomap sulla PCA (punti)",
    objectName: nome("grafico") }));
  stat(s, 7.9, 1.6, 4.8, `${T("iso3")} contro ${T("iso3_gem")}`,
    "punti di Isomap sulla PCA a 3 dimensioni: dati veri contro gemelli (5 su 5 sotto zero)", { size: 32 });
  stat(s, 7.9, 3.15, 4.8, `${T("twonn_min")}-${T("twonn_max")}`,
    `dimensione intrinseca TwoNN secondo il campionamento; sul gemello ${T("twonn_gem_min")}-${T("twonn_gem_max")}`, { size: 32 });
  testo(s, "Notebook 03, bin legacy.", { x: 7.9, y: 4.75, w: 4.8, h: 0.4, fontSize: 12, color: NEUTRO });
  citazione(s, "altan", 7.9, 5.3, 4.8, 0.9);
}

// ==========================================================================================
// 9 · Riconoscimento delle fasi
// ==========================================================================================
pres.addSection({ title: "Metodi e giorni" });
{
  const s = nuova("CONTENUTO", "Metodi e giorni",
    "Modellare il tempo conta più della non linearità, e i neuroni aggiungono informazione all'orologio", NOTE(
    `Terza domanda: quale metodo descrive meglio i dati. Con lo stesso classificatore e gli stessi trial, la GPFA ` +
    `riconosce le fasi meglio degli altri metodi: ${T("fase_gpfa")} per cento in S1, S2 e S5. LFADS è vicina, i 25 PC ` +
    `smussati e CEBRA restano sotto, la Factor Analysis sui conteggi è molto più bassa: modellare il tempo conta più ` +
    `della non linearità, come in Yu 2009. Ma l'orologio, cioè il solo tempo dall'inizio del trial, pareggia o batte ` +
    `i latenti, perché le fasi arrivano sempre nello stesso ordine. Allora ho chiesto se i neuroni aggiungono ` +
    `informazione oltre il tempo. Orologio più GPFA arriva al ${T("fase_c")} per cento: ${T("fase_c_diff")} punti ` +
    `sopra l'orologio. Se scambio i latenti tra trial, il guadagno sparisce: p uguale a ${T("fase_c_p", 0)} in ogni sessione.`,
    `Fase riconosciuta (%), S1/S2/S5, caso ${T("caso")}%: GPFA ${T("fase_gpfa")}; LFADS ${T("fase_lfads")}; 25 PC ` +
    `${T("fase_pc25")}; CEBRA-Time 4D ${T("fase_cebra4")}; FA ${T("fase_fa")} (rep/tabelle/confronto.csv); orologio ` +
    `${T("fase_orologio")}; orologio + GPFA ${T("fase_c")}, differenza ${T("fase_c_diff")}, nullo ${T("fase_c_nullo")}, ` +
    `p ${T("fase_c_p")} (registro soglia/3_orologio).`,
    `${QA("yu_gpfa")}: ${Q("yu_gpfa")}`));
  const R = [
    ["Ingresso del classificatore", "S1", "S2", "S5"],
    ["GPFA, 25 latenti", ...V.fase_gpfa.t],
    ["LFADS, 25 fattori", ...V.fase_lfads.t],
    ["25 PC smussati", ...V.fase_pc25.t],
    ["CEBRA-Time, 4 dimensioni", ...V.fase_cebra4.t],
    ["FA, 25 fattori", ...V.fase_fa.t],
    ["orologio (tempo dal trial)", ...V.fase_orologio.t],
    [evid("orologio + GPFA (Step 3)"), ...V.fase_c.t.map(evid)],
  ];
  tabella(s, R, { x: 0.5, y: 1.65, w: 7.3, colW: [3.4, 1.3, 1.3, 1.3], fontSize: 15, rowH: 0.55, objectName: nome("tabella") });
  testo(s, `Fase riconosciuta (%), 10 vicini, accuratezza bilanciata; caso ${T("caso")}%. Bin di FALCON.`,
    { x: 0.5, y: 6.15, w: 7.3, h: 0.4, fontSize: 12, color: NEUTRO });
  scheda(s, 8.25, 1.65, 4.5, 2.75, { fill: "FCE6DA" });
  testo(s, "Orologio + GPFA contro solo orologio", { x: 8.5, y: 1.8, w: 4.0, h: 0.45, fontSize: 16, bold: true, color: K.dk2 });
  testo(s, T("fase_c_diff"), { x: 8.5, y: 2.3, w: 4.0, h: 0.8, fontSize: 34, bold: true, color: K.accent2 });
  testo(s, `punti in S1 / S2 / S5; scambiando i latenti tra trial il guadagno sparisce (p = ${T("fase_c_p", 0)} in ogni sessione)`,
    { x: 8.5, y: 3.15, w: 4.0, h: 1.1, fontSize: 14, color: INK2 });
  citazione(s, "yu_gpfa", 8.25, 4.8, 4.5, 0.8);
}

// ==========================================================================================
// 10 · Co-smoothing e quantità di dati
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Metodi e giorni",
    "La GPFA è alla pari dello smoothing, come in NLB; LFADS ha bisogno di più trial", NOTE(
    `Sul co-smoothing, cioè prevedere canali nascosti dagli altri, la GPFA è alla pari dello smoothing con un modello ` +
    `lineare generalizzato, come nel benchmark NLB 2021, dove anzi la GPFA sta un po' sotto su MC_Maze. LFADS, con 12 ` +
    `trial di training, resta sotto la GPFA. Con 28 trial, e con i vecchi bin, pareggia la GPFA sulla fase, ` +
    `${T("l28_fase_lfads")} contro ${T("l28_fase_gpfa")} per cento, e la supera sui nascosti, ${T("l28_bps_lfads")} ` +
    `contro ${T("l28_bps_gpfa")}; lo smoothing con il modello lineare però arriva a ${T("l28_bps_smooth")}. In ` +
    `letteratura LFADS vince con migliaia di trial. La versione con il controller vince sui nascosti, ` +
    `${T("ctrl_bps")}, ma seguendo un ritmo a ${T("ctrl_hz")} hertz comune alla popolazione, non il compito: sulla ` +
    `fase peggiora, ${T("ctrl_fase")} per cento.`,
    `Bit per spike sui 40 canali nascosti, trial nuovi, S1/S2/S5 (rep/tabelle/confronto.csv): smoothing + GLM ` +
    `${T("bps_smooth")}; FA ${T("bps_fa")}; GPFA ${T("bps_gpfa")}; LFADS ${T("bps_lfads")}. Con 28 trial (bin legacy, ` +
    `notebooks/04_deep.ipynb): fase LFADS ${T("l28_fase_lfads")}, GPFA ${T("l28_fase_gpfa")}; nascosti LFADS ` +
    `${T("l28_bps_lfads")}, GPFA ${T("l28_bps_gpfa")}, smoothing + GLM ${T("l28_bps_smooth")}. Controller: ` +
    `${T("ctrl_bps")} sui nascosti, ${T("ctrl_fase")}% sulla fase, picco a ${T("ctrl_hz")} Hz. NLB'21 MC_Maze: GPFA ` +
    `${T("nlb_maze", 0)}, smoothing ${T("nlb_maze", 1)}; MC_Maze-S ${T("nlb_maze_s", 0)} e ${T("nlb_maze_s", 1)}. ` +
    `Pandarinath 2018: R² ${T("pand18", 0)} contro ${T("pand18", 1)} (smoothing) e ${T("pand18", 2)} (GPFA).`));
  const lab = ["S1", "S2", "S5"];
  s.addChart(pres.charts.BAR, [
    { name: "smoothing + GLM", labels: lab, values: N("bps_smooth") },
    { name: "FA", labels: lab, values: N("bps_fa") },
    { name: "GPFA", labels: lab, values: N("bps_gpfa") },
    { name: "LFADS (5 semi)", labels: lab, values: N("bps_lfads") },
  ], assi({ x: 0.5, y: 1.6, w: 6.9, h: 4.7, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [MET.rif, MET.FA, MET.GPFA, MET.LFADS], valAxisLabelFormatCode: "0.00", valAxisMinVal: 0,
    showLegend: true, legendPos: "b", showValAxisTitle: true, valAxisTitle: "bit per spike sui 40 canali nascosti",
    objectName: nome("grafico") }));
  scheda(s, 7.9, 1.6, 4.85, 1.9);
  testo(s, "Con 28 trial (bin legacy)", { x: 8.15, y: 1.72, w: 4.4, h: 0.4, fontSize: 16, bold: true, color: K.dk2 });
  testo(s, `LFADS pareggia la GPFA sulla fase (${T("l28_fase_lfads")}% contro ${T("l28_fase_gpfa")}%) e la supera ` +
    `sui nascosti (${T("l28_bps_lfads")} contro ${T("l28_bps_gpfa")}); lo smoothing + GLM arriva a ${T("l28_bps_smooth")}.`,
    { x: 8.15, y: 2.15, w: 4.4, h: 1.3, fontSize: 14 });
  scheda(s, 7.9, 3.7, 4.85, 1.4);
  testo(s, "Il controller", { x: 8.15, y: 3.82, w: 4.4, h: 0.4, fontSize: 16, bold: true, color: K.dk2 });
  testo(s, `vince sui nascosti (${T("ctrl_bps")}) seguendo un ritmo a ~${T("ctrl_hz")} Hz, ma sulla fase scende al ${T("ctrl_fase")}%.`,
    { x: 8.15, y: 4.25, w: 4.4, h: 0.8, fontSize: 14 });
  testo(s, `Letteratura. NLB'21, MC_Maze: GPFA ${T("nlb_maze", 0)}, smoothing ${T("nlb_maze", 1)}. ` +
    `Pandarinath 2018, ~${T("pand18_trial")} trial: LFADS R² ${T("pand18", 0)} contro ${T("pand18", 1)} e ${T("pand18", 2)}.`,
    { x: 7.9, y: 5.35, w: 4.85, h: 0.9, fontSize: 13, color: INK2 });
}

// ==========================================================================================
// 11 · Il decoder
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Metodi e giorni",
    `Il ridge sui canali con ${T("dec_storia")} ms di storia fa ${T("dec_ridge")} su minival`, NOTE(
    `Il decoder della velocità. Un ridge sui canali con un secondo di storia fa ${T("dec_ridge")} su minival, con lo ` +
    `stesso evaluator di FALCON con cui il decoder di esempio fa ${T("dec_esempio")}: è l'unico confronto alla pari. Il ` +
    `Wiener filter held-in del paper, ${T("wf_heldin")}, usa un'altra divisione dei dati e ${T("falcon_storia")} ` +
    `millisecondi di storia, quindi lo cito solo come riferimento. Anche FALCON nota che su H1 la prestazione sale con ` +
    `la storia. Sui 15 latenti della Factor Analysis lo stesso decoder scende a ${T("dec_fa")}: l'informazione sulla ` +
    `velocità non sta nelle direzioni di massima varianza condivisa. Abdulla 2026 trova lo stesso: un sottospazio ` +
    `supervisionato con pochi punti percentuali di varianza decodifica meglio dei metodi comuni.`,
    `Minival, R² medio sui ${T("dof")} gradi di libertà: ridge sui canali ${T("dec_ridge")} e sui latenti FA ` +
    `${T("dec_fa")} (registro tabella_b, results/table_B.md); decoder di esempio ${T("dec_esempio")} ` +
    `(falcon-challenge/README.md e prova locale del 30/10, non nel registro); Wiener filter held-in ${T("wf_heldin")} ` +
    `con ${T("falcon_storia")} ms di storia (paper FALCON, Tabella 1, solo in nota).`,
    `${QA("falcon_storia")}: ${Q("falcon_storia")}\n${QA("abdulla_var")}: ${Q("abdulla_var")}`));
  s.addChart(pres.charts.BAR, [{ name: "R² su minival", labels: [
    "ridge sui 15 latenti FA", "decoder di esempio di FALCON", `ridge sui canali, ${T("dec_storia")} ms`],
    values: [N("dec_fa"), N("dec_esempio"), N("dec_ridge")] }],
  assi({ x: 0.5, y: 1.7, w: 7.2, h: 3.9, barDir: "bar", chartColors: [K.dk2], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 14, valAxisMinVal: 0, valAxisMaxVal: 0.5,
    valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 14, showLegend: false,
    showValAxisTitle: true, valAxisTitle: "R² medio su minival (stesso evaluator di FALCON)", objectName: nome("grafico") }));
  testo(s, `Il Wiener filter held-in del paper FALCON fa ${T("wf_heldin")}, ma con un'altra divisione dei dati e ` +
    `${T("falcon_storia")} ms di storia: non è alla pari.`, { x: 0.5, y: 5.85, w: 7.2, h: 0.7, fontSize: 13, color: INK2 });
  citazione(s, "falcon_storia", 8.2, 1.8, 4.5, 0.9);
  citazione(s, "abdulla_var", 8.2, 3.0, 4.5, 0.75);
  testo(s, "Le direzioni di massima varianza condivisa non sono quelle che portano la velocità.",
    { x: 8.2, y: 4.0, w: 4.5, h: 1.0, fontSize: 16, color: K.dk2, bold: true });
}

// ==========================================================================================
// 12 · Cross-sessione
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Metodi e giorni",
    `Tra i giorni conta ricentrare la media dei canali; l'allineamento con ${T("xs_shots")} trial non aggiunge niente`, NOTE(
    `Tra i giorni, sulle ${T("held_out")} sessioni held-out con ${T("xs_shots")} trial del giorno nuovo. Il passo che ` +
    `conta è ricentrare la media dei canali: il ridge sui canali passa da ${T("xs_ridge", 0)} a ${T("xs_ridge", 1)}, ` +
    `la GPFA da ${T("xs_gpfa", 0)} a ${T("xs_gpfa", 1)}. È lo stesso risultato di Jarosiewicz 2015 su partecipanti ` +
    `BrainGate: le derive del tasso di base pesano più di quelle della direzione preferita. Allineare i latenti con ` +
    `due trial non aggiunge niente, e per la GPFA peggiora: da ${T("xs_gpfa", 1)} a ${T("xs_gpfa", 2)}. Anche questo ha ` +
    `un precedente proprio su H1: nel paper FALCON NoMAD e CycleGAN, ${T("falcon_nomad")} e ${T("falcon_cyclegan")}, ` +
    `restano sotto il Wiener filter statico, ${T("falcon_wf_zs")}. E Degenhart 2020 stabilizza con ${T("deg_trial", 0)}-` +
    `${T("deg_trial", 1)} trial, non con due. I latenti di PCA, LFADS e GPFA reggono meglio della Factor Analysis.`,
    `Mediane di R² su ${T("held_out")} sessioni held-out (results/crosssession/table_conditions.csv): ridge sui canali ` +
    `${T("xs_ridge")}; PCA ${T("xs_pca")}; LFADS ${T("xs_lfads")}; GPFA ${T("xs_gpfa")}; FA ${T("xs_fa")} ` +
    `(zero_shot / recenter / align / fewshot). FALCON su H1: Wiener filter zero-shot ${T("falcon_wf_zs")}, NoMAD + WF ` +
    `${T("falcon_nomad")}, CycleGAN + WF ${T("falcon_cyclegan")}. Degenhart 2020: ${T("deg_trial", 0)}-${T("deg_trial", 1)} trial.`,
    `${QA("jarosiewicz")}: ${Q("jarosiewicz")}`));
  const nomi = DATI.xs_metodi, key = { "ridge sui canali": "xs_ridge", PCA: "xs_pca", LFADS: "xs_lfads", GPFA: "xs_gpfa", FA: "xs_fa" };
  const R = [["R² (mediana)", "zero-shot", "ricentratura", "allineamento", "few-shot"]];
  nomi.forEach((m, i) => {
    const v = V[key[m]];
    const best = Math.max(...v.v.filter((x) => x !== null));
    R.push([{ text: m, options: { align: "left", fill: { color: i % 2 ? "FFFFFF" : "F6F8F8" } } },
      ...v.t.map((t, j) => (v.v[j] === best ? evid(t) : t))]);
  });
  tabella(s, R, { x: 0.5, y: 1.65, w: 7.6, colW: [2.0, 1.3, 1.45, 1.55, 1.3], fontSize: 15, rowH: 0.62, align: "center",
    objectName: nome("tabella") });
  testo(s, `Mediane su ${T("held_out")} sessioni held-out; il valore più alto di ogni riga è evidenziato. ${T("xs_shots")} ` +
    `trial del giorno nuovo; "—" = condizione non prevista.`,
    { x: 0.5, y: 5.5, w: 7.6, h: 0.5, fontSize: 12, color: NEUTRO });
  scheda(s, 8.45, 1.65, 4.3, 2.1);
  testo(s, "FALCON, su H1", { x: 8.7, y: 1.78, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: K.dk2 });
  testo(s, `NoMAD ${T("falcon_nomad")} e CycleGAN ${T("falcon_cyclegan")} restano sotto il Wiener filter statico ` +
    `(${T("falcon_wf_zs")}). Degenhart 2020 stabilizza con ${T("deg_trial", 0)}-${T("deg_trial", 1)} trial.`,
    { x: 8.7, y: 2.2, w: 3.9, h: 1.5, fontSize: 14 });
  citazione(s, "jarosiewicz", 8.45, 4.1, 4.3, 0.9);
}

// ==========================================================================================
// 13 · Stabilità del sottospazio
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Metodi e giorni", "Il sottospazio deriva con i giorni ma resta sempre sopra il caso", NOTE(
    `Il sottospazio della Factor Analysis, stimato in blocchi di tre trial, deriva con i giorni: l'indice di ` +
    `allineamento cala con la distanza, con un test di Mantel rho uguale a ${T("mantel_rho")}. Vale ` +
    `${T("indice_giorni", 0)} nello stesso giorno, ${T("indice_giorni", 2)} a 6-10 giorni e ${T("indice_giorni", 3)} ` +
    `oltre i 30, ma resta sempre molto sopra il caso, che non supera ${T("indice_caso_max")}. Lo schema è quello di ` +
    `Degenhart 2020, ${T("deg_76")} contro ${T("deg_17")} per cento con un manifold casuale, anche se la misura è ` +
    `diversa. E Abdulla 2026 trova che la deriva sta nella mappa dai neuroni ai latenti.`,
    `Indice di allineamento FA (k = 15), mediane per distanza: ${T("indice_giorni")} a 0, 1-5, 6-10, 31-39 giorni; ` +
    `${T("indice_11_20", 0)}-${T("indice_11_20", 1)} tra 11 e 20 (results/conclusions_crosssession.md, par. 7); caso ` +
    `${T("indice_caso_min")}-${T("indice_caso_max")}; Mantel ρ ${T("mantel_rho")}, p ${T("mantel_p")} ` +
    `(results/crosssession/stability/report.md). Degenhart 2020: ${T("deg_76")}% contro ${T("deg_17")}%.`,
    `${QA("abdulla_drift")}: ${Q("abdulla_drift")}`));
  const gi = N("indice_giorni");
  s.addChart(pres.charts.BAR, [
    { name: "indice osservato", labels: ["stesso giorno", "1-5 giorni", "6-10 giorni", "31-39 giorni"], values: gi },
  ], assi({ x: 0.5, y: 1.6, w: 7.3, h: 4.3, barDir: "col", barGapWidthPct: 55, chartColors: [K.dk2], showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 14, valAxisMinVal: 0, valAxisMaxVal: 0.6,
    valAxisLabelFormatCode: "0.0", showLegend: false, showValAxisTitle: true, valAxisTitle: "indice di allineamento FA (k = 15)",
    objectName: nome("grafico") }));
  testo(s, `Il caso (95° percentile dei tre nulli) sta tra ${T("indice_caso_min")} e ${T("indice_caso_max")}.`,
    { x: 0.5, y: 6.0, w: 7.3, h: 0.4, fontSize: 13, color: INK2 });
  stat(s, 8.3, 1.6, 4.4, `ρ = ${T("mantel_rho")}`, `test di Mantel tra indice e giorni di distanza (p = ${T("mantel_p")})`);
  testo(s, `Tra 11 e 20 giorni l'indice resta tra ${T("indice_11_20", 0)} e ${T("indice_11_20", 1)}; il caso non supera ${T("indice_caso_max")}.`,
    { x: 8.3, y: 3.15, w: 4.4, h: 0.9, fontSize: 14, color: INK2 });
  testo(s, `Degenhart 2020: ${T("deg_76")}% contro ${T("deg_17")}% di un manifold casuale (misura diversa).`,
    { x: 8.3, y: 4.15, w: 4.4, h: 0.8, fontSize: 14, color: INK2 });
  citazione(s, "abdulla_drift", 8.3, 5.1, 4.4, 0.8);
}

// ==========================================================================================
// 14 · Conclusioni
// ==========================================================================================
pres.addSection({ title: "Chiusura" });
{
  const s = nuova("SCURO", "Chiusura",
    "Il manifold c'è nel senso debole, alla pari H1 sta nella parte alta, e vince chi modella il tempo", NOTE(
    `Riassumo le tre risposte. Primo: il manifold c'è nel senso debole, con una struttura condivisa sopra tutti i ` +
    `nulli, ${T("kpa_02")} componenti significative e angoli sempre sotto il caso; in senso forte solo in parte. ` +
    `Secondo: alla pari con la letteratura H1 sta nella parte alta: sotto la soglia di Gallego, in linea con ` +
    `Silvernagel e con Oby, al bordo con Degenhart; e la dimensionalità cresce con i canali. Come dicono Cunningham e ` +
    `Yu, è più sicuro fare affermazioni relative. Terzo: vince chi modella il tempo, i neuroni aggiungono informazione ` +
    `all'orologio, e tra i giorni conta ricentrare la media dei canali, non allineare con due trial.`,
    `k_PA ${T("kpa_02")}; angoli ${T("angoli_sotto")} su ${T("angoli_tot")}; R1 ${T("r1")}%; orologio + GPFA ` +
    `${T("fase_c_diff")} punti; ridge ricentrato ${T("xs_ridge", 1)} (fonti nelle slide 6, 7, 9, 12).`,
    `${QA("cy_relative")}: ${Q("cy_relative")}`));
  const D = [
    ["1", "Il manifold c'è?", `Sì nel senso debole: ${T("kpa_02")} componenti sopra il nullo, ${T("angoli_sotto")} angoli su ${T("angoli_tot")} sotto il caso. In senso forte solo in parte.`],
    ["2", "E la letteratura?", `Alla pari H1 sta nella parte alta: sotto Gallego (${T("r1", 0)}-${T("r1", 2)}% contro ≥ ${T("gallego_soglia")}%), in linea con Silvernagel e Oby. Nessuna saturazione con i canali.`],
    ["3", "Quale metodo regge?", `Chi modella il tempo: orologio + GPFA ${T("fase_c_diff")} punti sull'orologio. Tra i giorni conta ricentrare, non allineare con ${T("xs_shots")} trial.`],
  ];
  D.forEach(([n, dom, r], i) => {
    const x = 0.6 + i * 4.1;
    scheda(s, x, 1.7, 3.85, 3.9, { fill: "1F4650" });
    cerchio(s, x + 0.3, 1.95, 0.65, n);
    testo(s, dom, { x: x + 0.3, y: 2.8, w: 3.3, h: 0.6, fontSize: 20, bold: true, color: "FFFFFF", fontFace: "Cambria" });
    testo(s, r, { x: x + 0.3, y: 3.45, w: 3.3, h: 2.1, fontSize: 15, color: CHIARO });
  });
  citazione(s, "cy_relative", 0.6, 5.95, 12, 0.8, { color: "FFFFFF", autore: CHIARO });
}

// ==========================================================================================
// 15 · Limiti e lavoro futuro
// ==========================================================================================
{
  const s = nuova("CONTENUTO", "Chiusura",
    "Limiti e lavoro futuro: un partecipante, pochi trial di adattamento, nessuna valutazione nascosta", NOTE(
    `I limiti. Un solo partecipante, in calibrazione open-loop. Per l'adattamento tra i giorni ho usato ` +
    `${T("xs_shots")} trial del giorno nuovo. Le valutazioni sono su minival e sulle mie divisioni dei dati, non sulla ` +
    `valutazione nascosta di FALCON. Gli iperparametri di LFADS sono fissi. CEBRA multi-sessione non è stato provato, ` +
    `e jPCA e tangling sono rimandati. Il lavoro futuro parte da qui: più partecipanti, più trial per l'adattamento e ` +
    `i modelli multi-sessione.`,
    `${T("xs_shots")} trial di adattamento (registro crosssession, k_shot).`));
  const L = [
    ["Un solo partecipante", "calibrazione open-loop, movimento tentato"],
    [`${T("xs_shots")} trial di adattamento`, "per il giorno nuovo, nel cross-sessione"],
    ["Nessuna valutazione nascosta", "minival e divisioni proprie, non il test di FALCON"],
    ["LFADS con iperparametri fissi", "nessuna ricerca per sessione"],
    ["CEBRA multi-sessione", "non provato: un solo modello senza etichette di sessione"],
    ["jPCA e tangling", "rimandati agli sviluppi futuri"],
  ];
  L.forEach(([t, d], i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.7 + Math.floor(i / 3) * 2.45;
    scheda(s, x, y, 3.85, 2.15);
    cerchio(s, x + 0.25, y + 0.25, 0.5, String(i + 1), { fill: K.dk2, size: 16 });
    testo(s, t, { x: x + 0.25, y: y + 0.9, w: 3.35, h: 0.5, fontSize: 18, bold: true, color: K.dk2 });
    testo(s, d, { x: x + 0.25, y: y + 1.4, w: 3.35, h: 0.65, fontSize: 14, color: INK2 });
  });
}

// ==========================================================================================
// Riserva
// ==========================================================================================
pres.addSection({ title: "Riserva" });
{
  const s = nuova("CONTENUTO", "Riserva", "Riserva · Le regole di decisione sono state fissate il 3/11, prima dei risultati", NOTE(
    "Slide di riserva: le regole di decisione, committate il 3/11 prima dei risultati, e il verdetto di ognuna.",
    `R1 ${T("r1")}%; R2 ${T("r2")}; R3 ${T("r3_oby")} e ${T("r3_deg")}; R4 ${T("r4")}% contro ${T("deg_32")}%; R5 k_PA ` +
    `${T("kpa_02")} e ${T("kpa_gal")}; R6 nessuna saturazione; R7 ${T("fase_c_diff")} punti, p ${T("fase_c_p")} ` +
    `(registro, esperimento soglia; docs/soglia/regole_decisione.md, commit 7cde125).`));
  const R = [
    ["Regola", "Criterio", "Soglia", "H1: S1 / S2 / S5", "Verdetto"],
    ["R1", "varianza dei primi 12 PC, 66 canali (Gallego 2018)", `≥ ${T("gallego_soglia")}%`, `${T("r1")}%`, "sotto"],
    ["R2", "componenti per l'80%, 96 canali (Silvernagel 2026)", `${T("silv_min")}-${T("silv_max")}`, T("r2"), "in linea"],
    ["R3", "dimensioni FA per il 95% condiviso (Oby 2019; Degenhart 2020)", `${T("oby_min")}-${T("oby_max")}; ${T("deg_min")}-${T("deg_max")}`, `${T("r3_oby")}; ${T("r3_deg")}`, "in linea solo in S2"],
    ["R4", "quota condivisa di popolazione (Degenhart 2020)", `accanto al ${T("deg_32")}%`, `${T("r4")}%`, "nessun verdetto"],
    ["R5", "Parallel Analysis, circular shift", "k_PA ≥ 1", `${T("kpa_02")}; ${T("kpa_gal")}`, "sì"],
    ["R6", "saturazione con i canali (S1)", "plateau: AIC più basso di 2", "lineare e potenza preferiti", "non satura"],
    ["R7", "orologio + GPFA contro solo orologio", "> 0 con p < 0,05, 3 su 3", `${T("fase_c_diff")}; p ${T("fase_c_p", 0)}`, "sì"],
  ];
  tabella(s, R, { x: 0.5, y: 1.6, w: 12.3, colW: [0.8, 4.6, 2.4, 2.8, 1.7], fontSize: 13, rowH: 0.56, objectName: nome("tabella") });
}
{
  const s = nuova("CONTENUTO", "Riserva", "Riserva · Parallel Analysis: il circular shift tiene l'autocorrelazione, lo shuffle no", NOTE(
    "Slide di riserva: dettagli della Parallel Analysis. Il circular shift sposta ogni canale tra 2 secondi e T meno 2 " +
    "secondi, escludendo una finestra di 2 secondi intorno ai multipli della durata del trial; lo shuffle di Altan " +
    "rompe l'autocorrelazione dei dati smussati e dà soglie troppo basse.",
    `k_PA circular shift ${T("kpa_02")} (pipeline 02) e ${T("kpa_gal")} (Gallego); shuffle ${T("kpa_02_shuffle")} e ` +
    `${T("kpa_gal_shuffle")}; durata del trial ${T("durata_trial_3")} s; spostamenti esclusi ${T("esclusi_3")}% ` +
    `(registro soglia/2_pa_* e 1a_gallego).`));
  const R = [["Sessione", "Pipeline", "k_PA, circular shift", "k_PA / N", "k_PA, shuffle di Altan", "durata del trial (s)"]];
  ["S1", "S2", "S5"].forEach((sx, i) => {
    R.push([sx, "notebook 02: σ 50 ms, z-score", T("kpa_02", i), `${T("kpaN_02", i)}%`, T("kpa_02_shuffle", i), T("durata_trial_3", i)]);
    R.push([sx, "Gallego: radice, σ 50 ms", T("kpa_gal", i), `${T("kpaN_gal", i)}%`, T("kpa_gal_shuffle", i), T("durata_trial_3", i)]);
  });
  tabella(s, R, { x: 0.5, y: 1.6, w: 12.3, colW: [1.2, 3.6, 2.0, 1.5, 2.3, 1.7], fontSize: 13, rowH: 0.5, objectName: nome("tabella") });
  testo(s, `200 surrogati per nullo; soglia = 95° percentile dello stesso rango; spostamenti esclusi ${T("esclusi_3")}% ` +
    "(entro 2 s dai multipli della durata del trial).", { x: 0.5, y: 5.4, w: 12.3, h: 0.6, fontSize: 13, color: INK2 });
}
{
  const s = nuova("CONTENUTO", "Riserva", `Riserva · Cross-sessione, mediane su ${T("held_out")} sessioni held-out`, NOTE(
    "Slide di riserva: la tabella completa del cross-sessione, con tutti i metodi.",
    `results/crosssession/table_conditions.csv (mediane su ${T("held_out")} sessioni held-out).`));
  const key = { "ridge sui canali": "xs_ridge", PCA: "xs_pca", LFADS: "xs_lfads", GPFA: "xs_gpfa", FA: "xs_fa", Isomap: "xs_isomap", UMAP: "xs_umap", CEBRA: "xs_cebra" };
  const R = [["R², mediana", "zero-shot", "ricentratura", "allineamento", "few-shot"]];
  DATI.xs_tutti.forEach((m, i) => R.push([{ text: m, options: { align: "left", fill: { color: i % 2 ? "FFFFFF" : "F6F8F8" } } },
    ...V[key[m]].t]));
  tabella(s, R, { x: 0.5, y: 1.6, w: 9.5, colW: [2.7, 1.7, 1.7, 1.7, 1.7], fontSize: 14, rowH: 0.52, align: "center", objectName: nome("tabella") });
}
{
  const s = nuova("CONTENUTO", "Riserva", "Riserva · Citazioni principali, con la pagina", NOTE(
    "Slide di riserva: le citazioni usate nella presentazione, con autore e pagina.",
    "Testi identici a docs/soglia/prompt.md (controllo in scripts/soglia_slide_dati.py)."));
  const R = [["Citazione", "Fonte", "Slide"]];
  DATI.citazioni.forEach((c) => R.push([Q(c.key), QA(c.key), c.slide.join(", ")]));
  tabella(s, R, { x: 0.5, y: 1.55, w: 12.3, colW: [7.9, 3.4, 1.0], fontSize: 12, rowH: 0.4, objectName: nome("tabella") });
}
{
  const s = nuova("CONTENUTO", "Riserva", "Riserva · Truffatore e Frankenstein: quanto della struttura è il compito (1g, a posteriori)", NOTE(
    "Slide di riserva, analisi aggiunta dopo i primi risultati: non cambia i verdetti. Mescolando i trial resta circa un " +
    "terzo della struttura sopra il nullo; la quota non è lineare, e nel collaudo uno scenario a metà dà circa il 30 per " +
    "cento. Si perde la parte che richiede la registrazione simultanea, ma anche il segnale specifico di ogni condizione.",
    `R1 senza z-score: dati ${T("g_dati")}, fasi da trial diversi ${T("g_mesc")}, nullo ${T("g_nullo")}; quota ` +
    `${T("g_quota")}%; Frankenstein ${T("g_frank")} contro ${T("g_frank_nullo")}; Truffatore gruppo A ${T("g_A")} contro ` +
    `nullo ${T("g_A_nullo")}, r² ${T("g_r2")}; controllo ${T("g_ctrl_fase")}% contro ${T("g_ctrl_inizio")}% (registro soglia/1g_*).`));
  const R = [
    ["Misura (R1, senza z-score)", "S1", "S2", "S5"],
    ["dati veri", ...V.g_dati.t], ["fasi da trial diversi", ...V.g_mesc.t], ["nullo a circular shift", ...V.g_nullo.t],
    ["quota che resta mescolando i trial (%)", ...V.g_quota.t],
    ["gruppo A del Truffatore: dati / nullo", ...V.g_A.t.map((t, i) => `${t} / ${V.g_A_nullo.t[i]}`)],
    ["r² tra varianza dei 12 canali e R1", ...V.g_r2.t],
    ["ripetibilità: fase per fase / dall'inizio (%)", ...V.g_ctrl_fase.t.map((t, i) => `${t} / ${V.g_ctrl_inizio.t[i]}`)],
  ];
  tabella(s, R, { x: 0.5, y: 1.6, w: 8.6, colW: [4.4, 1.4, 1.4, 1.4], fontSize: 14, rowH: 0.52, objectName: nome("tabella") });
  testo(s, `Frankenstein (22 canali da ogni sessione sui trial di S1): ${T("g_frank")}% contro il suo nullo ${T("g_frank_nullo")}%.`,
    { x: 9.4, y: 1.7, w: 3.4, h: 1.5, fontSize: 15, color: K.dk2 });
  testo(s, "La quota non è lineare: nel collaudo uno scenario a metà tra compito e struttura interna dà circa il 30%.",
    { x: 9.4, y: 3.4, w: 3.4, h: 1.6, fontSize: 14, color: INK2 });
}
{
  const s = nuova("CONTENUTO", "Riserva", "Riserva · Analisi opzionali: CCA alla Gallego 2020 e GPFA su 61 canali", NOTE(
    "Slide di riserva: le due analisi opzionali approvate. La CCA allineata, normalizzata sul valore dentro lo stesso " +
    "giorno, è vicina a uno, come in Gallego 2020; la GPFA su 61 canali sceglie almeno 20-25 fattori, il doppio di Yu " +
    "2009, ma il massimo è al bordo della griglia e i criteri sono diversi.",
    `CCA normalizzata S1-S2, S1-S5, S2-S5: allineate ${T("cca_norm")}, non allineate ${T("cca_non_norm")}; Gallego 2020 ` +
    `${T("cca_gallego")}; GPFA a 61 canali d ${T("gp61", 0)}-${T("gp61", 1)} contro p* = ${T("yu_p")} di Yu 2009 ` +
    `(registro soglia/5a_cca_*, 5d_gpfa_61canali).`));
  const R = [
    ["Analisi", "H1", "Letteratura"],
    ["CCA allineata, normalizzata (S1-S2, S1-S5, S2-S5)", T("cca_norm"), `Gallego 2020: ${T("cca_gallego")}`],
    ["CCA non allineata, normalizzata", T("cca_non_norm"), `Gallego 2020: ${T("cca_gallego_non")}`],
    ["GPFA su 61 canali, S1: fattori per cross-validation", `${T("gp61", 0)}-${T("gp61", 1)} (al bordo della griglia: limite inferiore)`, `Yu 2009: p* = ${T("yu_p")}`],
  ];
  tabella(s, R, { x: 0.5, y: 1.6, w: 12.3, colW: [5.0, 4.3, 3.0], fontSize: 14, rowH: 0.62, objectName: nome("tabella") });
}

// ------------------------------------------------------------------------------------------
(async () => {
  await pres.writeFile({ fileName: OUT });
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));
    await applyTheme(OUT, THEME);
  }
  console.log("scritto", OUT);
})();
