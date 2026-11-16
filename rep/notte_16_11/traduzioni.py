"""Traduzioni delle stringhe delle figure (notte del 16/11): voci esatte e modelli con i numeri.

I modelli (espressioni regolari) servono per le stringhe che contengono numeri diversi da un'esecuzione all'altra (es.
"l'orologio da solo (48.5%)"): da ogni stringa raccolta si genera una voce esatta del dizionario, così il dizionario
finale ha una voce per ogni stringa (prompt, Passo 3a). Terminologia come in results/conclusions_crosssession.md e
results/table_timing.md; grafia britannica come la stesura (colour, grey, recognised).

Uso: python traduzioni.py   -> legge docs/figures_en/da_tradurre.json, scrive docs/figures_en/da_tradurre_auto.json
(le voci risolte) e stampa quelle che restano; poi: python fig_en_tools.py unisci docs/figures_en/da_tradurre_auto.json
"""
import json
import re
from pathlib import Path

GIT = Path.home() / "tesi_h1_git"

EXACT = {
    # parole e nomi che restano uguali
    **{k: k for k in ["FA", "GPFA", "LFADS", "PCA", "UMAP", "Isomap", "PLS", "LDA", "Intertrial", "z", "trial", "Reach",
                      "Orient", "SnapTo", "Shape", "Grasp", "Carry", "Orient2", "Release", "Presentation", "CEBRA-Time",
                      "CEBRA-Behavior", "GPFA (d = 25)", "S1", "S2", "S5"]},
    "% dei 10 vicini": "% of the 10 neighbours",
    "160 canali smussati (nessuna PCA)": "160 smoothed channels (no PCA)",
    "160 canali, conteggi grezzi": "160 channels, raw counts",
    "25 fattori GPFA": "25 GPFA factors",
    "Analisi di sensibilità: una scelta alla volta (blu: modello; verde: input; rosso: etichette)":
        "Sensitivity analysis: one choice at a time (blue: model; green: input; red: labels)",
    "CEBRA-Behavior, posizione + velocità": "CEBRA-Behavior, position + velocity",
    "CEBRA-Time (3 e 4 dimensioni)": "CEBRA-Time (3 and 4 dimensions)",
    "Chi sono i 10 vicini di ogni punto? (mappe stimate su tutti i trial)":
        "Who are the 10 neighbours of each point? (maps fitted on all trials)",
    "FA: primo fattore ordinato": "FA: first ordered factor",
    "Fase e orologio, trial mai visti": "Phase and clock, unseen trials",
    "GPFA (primi fattori)": "GPFA (first factors)",
    "GPFA alla pari": "matched GPFA",
    "GPFA alla pari: primo fattore ordinato": "matched GPFA: first ordered factor",
    "GPFA come nel §7b": "GPFA as in §7b",
    "Intorno al primo confine: banda colorata = fase (Presentation, Release); linea = numero del trial":
        "Around the first boundary: coloured band = phase (Presentation, Release); line = trial number",
    "LFADS impara i pesi sui trial grigi, si ferma guardando quelli blu, si valuta su quelli rossi":
        "LFADS learns its weights on the grey trials, stops by watching the blue ones and is scored on the red ones",
    "Le 14 ripetizioni di Release, colorate per versione del task": "The 14 repetitions of Release, coloured by task version",
    "Le 14 ripetizioni di Release, colorate per versione del task (modelli stimati su tutti i trial)":
        "The 14 repetitions of Release, coloured by task version (models fitted on all trials)",
    "PCA: prima coordinata": "PCA: first coordinate",
    "PLS, posizione + velocità": "PLS, position + velocity",
    "Pesi della ricucitura: nella zona comune il pezzo che finisce (1 − x²) passa la mano a quello che comincia (x²)":
        "Stitching weights: in the overlap the piece that ends (1 − x²) hands over to the one that starts (x²)",
    "Riconoscimento della fase su trial mai visti: FA, GPFA e LFADS (barre nere: minimo-massimo tra i semi)":
        "Phase recognition on unseen trials: FA, GPFA and LFADS (black bars: min-max over seeds)",
    "Riconoscimento della fase su trial mai visti: tutti i metodi": "Phase recognition on unseen trials: all methods",
    "Riconoscimento della fase, trial mai visti (punto piccolo = un seme, grande = media)":
        "Phase recognition, unseen trials (small dot = one seed, large = mean)",
    "Trial 1, primi 6 s: un pezzo da 600 ms ogni 400 ms (la banda in alto è la fase)":
        "Trial 1, first 6 s: a 600 ms piece every 400 ms (the band at the top is the phase)",
    "Trial di training (grigio) e di test (rosso, con il numero); ▼ = giunta nella sequenza di training":
        "Training trials (grey) and test trials (red, with their number); ▼ = junction in the training sequence",
    "UMAP (seme 0): prima coordinata": "UMAP (seed 0): first coordinate",
    "UMAP, d = 2 sui 25 PC (§4)": "UMAP, d = 2 on the 25 PCs (§4)",
    "a caso": "chance", "altro": "other", "catena del tempo": "time chain",
    "distanza euclidea (offset10-model-mse)": "Euclidean distance (offset10-model-mse)",
    "etichette scambiate tra trial (blocco 0, seme 0)": "labels swapped between trials (block 0, seed 0)",
    "fase riconosciuta (%)": "phase recognised (%)",
    "fase riconosciuta (%), 3 semi (punto = media, barra = minimo-massimo)":
        "phase recognised (%), 3 seeds (dot = mean, bar = min-max)",
    "fase riconosciuta, accuratezza bilanciata (%)": "phase recognised, balanced accuracy (%)",
    "fasi del task (classi)": "task phases (classes)",
    "finestra di 100 ms (offset5-model)": "100 ms window (offset5-model)",
    "finestra di 720 ms (offset36-model)": "720 ms window (offset36-model)",
    "input: 25 PC": "input: 25 PCs",
    "l'orologio da solo": "the clock alone", "l'orologio da solo (§5.3)": "the clock alone (§5.3)",
    "ms dall'inizio della fase": "ms from phase onset",
    "nessuna mappa, 25 dimensioni": "no map, 25 dimensions",
    "orologio ricavato dalla mappa (R², %)": "clock read from the map (R², %)",
    "peso": "weight", "pezzi 1, 3, 5, ...": "pieces 1, 3, 5, ...", "pezzi 2, 4, 6, ...": "pieces 2, 4, 6, ...",
    "posizione + velocità (§6)": "position + velocity (§6)",
    "primi 2 fattori": "first 2 factors", "primi 3 fattori": "first 3 factors",
    "principale: minimo-massimo dei 3 semi": "main: min-max of the 3 seeds",
    "rete senza finestra (offset1-model)": "network without window (offset1-model)",
    "senza mappa": "no map", "solo bin di movimento (25 PC)": "movement bins only (25 PCs)",
    "solo velocità (7)": "velocity only (7)", "solo velocità di mano e polso (4)": "hand and wrist velocity only (4)",
    "stessa fase, altro trial": "same phase, other trial",
    "tempo (minuti)": "time (minutes)", "tempo (s)": "time (s)",
    "tempo dall'inizio della sessione (s)": "time from session start (s)",
    "tetto alla pari: finestra in fila (250 numeri)": "matched ceiling: window concatenated (250 numbers)",
    "tetto alla pari: media sulla finestra (25 numeri)": "matched ceiling: window average (25 numbers)",
    "tetto, 25 dimensioni": "ceiling, 25 dimensions", "tetto: tutti i 25 fattori": "ceiling: all 25 factors",
    "trial dispari": "odd trials", "trial dispari (media)": "odd trials (mean)",
    "trial pari": "even trials", "trial pari (media)": "even trials (mean)",
    "τ = 2.25 (articolo, CEBRA-Time)": "τ = 2.25 (paper, CEBRA-Time)",
    "τ imparata (partenza 1, minimo 0.1)": "learned τ (start 1, minimum 0.1)",
}

# (espressione regolare sulla stringa intera, sostituzione); i numeri passano come sono (virgola già in punto)
NUM = r"([−\-+]?[\d.]+)"
PATTERNS = [
    (rf"^{NUM} coordinate\nlibere$", r"\1 free\ncoordinates"),
    (rf"^{NUM} coordinate libere$", r"\1 free coordinates"),
    (rf"^{NUM} passi$", r"\1 steps"),
    (rf"^{NUM} dimensioni$", r"\1 dimensions"),
    (rf"^blocco {NUM}$", r"block \1"),
    (rf"^a caso \({NUM}%\)$", r"chance (\1%)"),
    (rf"^l'orologio da solo \({NUM}%\)$", r"the clock alone (\1%)"),
    (rf"^nessuna mappa, 25 PC \({NUM}%\)$", r"no map, 25 PCs (\1%)"),
    (rf"^parte A: UMAP d = 3 sui 25 PC \({NUM}%\)$", r"part A: UMAP d = 3 on the 25 PCs (\1%)"),
    (rf"^parte A: tetto sui 25 PC \({NUM}%\)$", r"part A: ceiling on the 25 PCs (\1%)"),
    (rf"^principale: media \({NUM}%\)$", r"main: mean (\1%)"),
    (rf"^tetto alla pari, 200 ms \({NUM}%\)$", r"matched ceiling, 200 ms (\1%)"),
    (rf"^(Isomap|PCA|UMAP), d = {NUM}$", r"\1, d = \2"),
    (rf"^UMAP, d = {NUM} \({NUM} semi\)$", r"UMAP, d = \1 (\2 seeds)"),
    (rf"^CEBRA-Time, {NUM} dimensioni$", r"CEBRA-Time, \1 dimensions"),
    (rf"^CEBRA-Time, {NUM} dimensioni \(seme {NUM}\): prima coordinata$", r"CEBRA-Time, \1 dimensions (seed \2): first coordinate"),
    (rf"^CEBRA-Time, {NUM} dimensioni: i {NUM} punti di valutazione \(nel gemello i colori sono solo un riferimento\)$",
     r"CEBRA-Time, \1 dimensions: the \2 evaluation points (in the twin the colours are only a reference)"),
    (rf"^CEBRA-Time, Δ = {NUM} \({NUM} semi\)$", r"CEBRA-Time, Δ = \1 (\2 seeds)"),
    (rf"^CEBRA-Time \(blocco {NUM}, seme {NUM}\)$", r"CEBRA-Time (block \1, seed \2)"),
    (rf"^CEBRA-Behavior \(blocco {NUM}, seme {NUM}\): colore = fase$", r"CEBRA-Behavior (block \1, seed \2): colour = phase"),
    (rf"^CEBRA-Behavior \(blocco {NUM}, seme {NUM}\): colore = versione$", r"CEBRA-Behavior (block \1, seed \2): colour = version"),
    (rf"^Dati veri \(blocco {NUM}, seme {NUM}\)$", r"Real data (block \1, seed \2)"),
    (rf"^Gemello {NUM} \(blocco {NUM}\)$", r"Twin \1 (block \2)"),
    (rf"^LFADS \(seme {NUM}\): primo fattore ordinato$", r"LFADS (seed \1): first ordered factor"),
]

EXACT.update({
    "12 + 16 trial, con le altre due sessioni": "12 + 16 trials, with the other two sessions",
    "12 trial di training": "12 training trials", "CEBRA-Time (4 dimensioni)": "CEBRA-Time (4 dimensions)",
    "Canali nascosti (solo i modelli che ricostruiscono l'attività)": "Hidden channels (only the models that reconstruct the activity)",
    "Canali nascosti (verde: con la regressione di Poisson)": "Hidden channels (green: with the Poisson regression)",
    "Canali nascosti dei trial di test": "Hidden channels of the test trials",
    "Canali nascosti dei trial di test (barre nere: minimo-massimo tra i semi)": "Hidden channels of the test trials (black bars: min-max over seeds)",
    "Da sinistra a destra in ogni coppia: trial visti (training) → trial nuovi (test); in grigio i 5 blocchi":
        "Left to right in each pair: seen trials (training) → new trials (test); in grey the 5 blocks",
    "FA\nlineare,\nsenza tempo": "FA\nlinear,\nno time", "Fase (linea tratteggiata: la principale)": "Phase (dashed line: the main configuration)",
    "GPFA\n+ regressione di Poisson": "GPFA\n+ Poisson regression", "GPFA\nlineare,\ncon il tempo": "GPFA\nlinear,\nwith time",
    "GPFA + regressione di Poisson": "GPFA + Poisson regression", "GPFA + regressione di Poisson\n(§12.4)": "GPFA + Poisson regression\n(§12.4)",
    "GPFA alla pari con gli stessi fattori": "matched GPFA with the same factors", "GPFA alla pari sugli stessi pezzi": "matched GPFA on the same pieces",
    "L2 sul generatore × 10": "generator L2 × 10", "LFADS\n(5 semi)": "LFADS\n(5 seeds)", "LFADS\n(§12.4, 5 semi)": "LFADS\n(§12.4, 5 seeds)",
    "LFADS\nnon lineare,\ncon il tempo": "LFADS\nnonlinear,\nwith time", "LFADS (3 semi)": "LFADS (3 seeds)", "LFADS (5 semi)": "LFADS (5 seeds)",
    "LFADS + regressione di Poisson": "LFADS + Poisson regression", "LFADS + regressione di Poisson\n(5 semi)": "LFADS + Poisson regression\n(5 seeds)",
    "LFADS a 4 trial, con i passi del §12": "LFADS with 4 trials, with the steps of §12", "LFADS con il controller": "LFADS with the controller",
    "LFADS con il controller\n(§14b, 3 semi)": "LFADS with the controller\n(§14b, 3 seeds)", "LFADS con il controller (§14b)": "LFADS with the controller (§14b)",
    "LFADS, seme 0": "LFADS, seed 0", "LFADS: media dei 3 semi (punti piccoli: i semi)": "LFADS: mean of the 3 seeds (small dots: the seeds)",
    "Per fascia di frequenza, tutta la sessione": "By frequency band, whole session",
    "Riconoscimento della fase (a caso 12.5%)": "Phase recognition (chance 12.5%)",
    "Riconoscimento della fase, metodi senza etichette": "Phase recognition, unsupervised methods",
    "Riconoscimento della fase, trial di test": "Phase recognition, test trials",
    "Trial 12, canale nascosto 102 (blocco 3: il trial è di test); in alto i bin con spike":
        "Trial 12, hidden channel 102 (block 3: it is a test trial); at the top the bins with spikes",
    "VAE per bin": "per-bin VAE", "VAE per bin\n(3 semi)": "per-bin VAE\n(3 seeds)", "VAE per bin\nnon lineare,\nsenza tempo": "per-bin VAE\nnonlinear,\nno time",
    "bit per spike, 10 nascosti": "bits per spike, 10 hidden", "bit per spike, 40 nascosti": "bits per spike, 40 hidden",
    "bit per spike, 40 nascosti, trial di test": "bits per spike, 40 hidden, test trials", "controller": "controller",
    "fase riconosciuta (%), tetto (a caso 12.5)": "phase recognised (%), ceiling (chance 12.5)",
    "fase riconosciuta (%), tetto: 25 fattori (a caso 12.5)": "phase recognised (%), ceiling: 25 factors (chance 12.5)",
    "fase riconosciuta (%), trial mai visti": "phase recognised (%), unseen trials", "fase riconosciuta (%), tutti i fattori": "phase recognised (%), all factors",
    "fattori 10": "10 factors", "fattori 40": "40 factors",
    "firing rate smussato (σ = 50 ms), solo per l'occhio": "smoothed firing rate (σ = 50 ms), for the eye only",
    "generatore 128": "generator 128", "generatore 32": "generator 32", "media sui blocchi": "mean over blocks",
    "peso del KL × 0.1": "KL weight × 0.1", "pezzi da 1 s": "1 s pieces", "pezzi da 400 ms": "400 ms pieces", "principale (§12)": "main (§12)",
    "secondi dall'inizio del trial": "seconds from trial start", "smoothing\n+ GLM\n(riferimento)": "smoothing\n+ GLM\n(reference)",
    "smoothing + GLM": "smoothing + GLM", "smoothing + GLM\n(riferimento, §12.4)": "smoothing + GLM\n(reference, §12.4)",
    "smoothing + GLM (riferimento)": "smoothing + GLM (reference)", "spike al secondo": "spikes per second",
    "trial di training (28 = i nostri 12 + i 16 delle altre due sessioni; quadrati vuoti)":
        "training trials (28 = our 12 + the 16 of the other two sessions; empty squares)",
    "trial di training dati al modello (su 12)": "training trials given to the model (out of 12)",
    "tutta la sessione": "whole session", "tutte le dimensioni (tetto)": "all dimensions (ceiling)",
})
PATTERNS += [
    (rf"^fascia {NUM}\n{NUM}-{NUM} Hz$", r"band \1\n\2-\3 Hz"),
]


def traduci(s):
    if s in EXACT:
        return EXACT[s]
    for pat, rep in PATTERNS:
        if re.fullmatch(pat, s):
            return re.sub(pat, rep, s)
    return None


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(GIT / "src"))
    from tesi_h1 import fig_en
    todo = json.load(open(GIT / "docs/figures_en/da_tradurre.json", encoding="utf-8"))
    out, rest = {}, []
    for k in todo:
        t = traduci(k)
        if t is None:
            t = traduci(fig_en.decimal_point(k))
        if t is None:
            rest.append(k)
        else:
            out[k] = t
    json.dump(out, open(GIT / "docs/figures_en/da_tradurre_auto.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"risolte {len(out)}, restano {len(rest)}")
    for k in rest:
        print(repr(k))
