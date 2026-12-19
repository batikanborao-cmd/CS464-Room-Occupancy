"""Final presentation (10 minutes, 5 speakers) as a 16:9 PDF."""
import json
from pathlib import Path

from slidekit import ACCENT, Deck, GREY, NAVY, W

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
R = json.loads((ROOT / "results" / "final_results.json").read_text(encoding="utf-8"))
FIN = R["final"]
OUT = Path(__file__).resolve().parent / "20_Final_Presentation.pdf"

d = Deck(OUT, "CS464 Group 20 - Robust Room Occupancy Estimation")

d.title_slide("Robust Room Occupancy Estimation", "CS464 Final Presentation · Group 20",
              ["Turan Emre Adıgüzel · Ali Osman Karahasanoğlu · Batıkan Bora Özüer", "Merve Topuz · Öykü Kurt"],
              "December 2026")

# 2
d.slide("Problem and Goal")
d.bullets(["Estimate the number of people in a room (<b>0, 1, 2 or 3</b>) without cameras",
           "Input: 16 sensor features (temperature, light, sound, CO<sub>2</sub>, PIR motion)",
           "Use: heating, ventilation and lighting control while protecting privacy",
           "Our question: <b>does a model trained on some days work on a new day?</b>",
           "  What happens when sensors are noisy or missing?",
           "Four models: Logistic Regression, Random Forest, XGBoost, MLP"], 50, 430, 860, size=22)

# 3
d.slide("Dataset")
d.bullets(["UCI Room Occupancy Estimation: 10,129 readings, every ~30 s, 7 days",
           "<b>81% empty room</b> → macro-F1 is our main metric",
           "People only on 3 days: 22 Dec, 23 Dec, 10 Jan",
           "Light, sound and CO<sub>2</sub> change most with occupancy"], 40, 440, 420, size=18)
d.image(FIG / "timeseries_2017-12-22.png", 480, 450, w=440, h=380)

# 4
d.slide("Day-Based Split")
d.bullets(["Consecutive readings are almost identical",
           "  random split → near-identical readings in train and test → 0.990 (too optimistic)",
           "Split by <b>calendar day</b>, same split for all main experiments",
           "  Train: 22, 24–26 Dec · Validation: 10–11 Jan · Test: 23 Dec",
           "Each split has exactly one occupied day",
           "Class 1 exists only in December → validation scored on classes 0, 2, 3"], 40, 440, 520, size=18)
d.image(FIG / "split_distribution.png", 590, 440, w=330, h=300)

# 5
d.slide("Evaluation Protocol")
d.bullets(["<b>Macro-F1</b>: average F1 of the classes, each class counts equally",
           "All choices (hyperparameters, imbalance handling, sensors) on <b>validation only</b>",
           "Selected models are scored on the <b>same test day</b>; robustness tests also use it",
           "Models with randomness: 5 seeds for the final comparison, 3 for tuning and robustness",
           "Leave-one-day-out: each occupied day held out in turn → diagnostic only",
           "Robustness: Gaussian noise, missing sensor groups (mean / kNN imputation, retraining)"], 50, 430, 860, size=21)

# 6
d.slide("Models")
rows = [("Logistic Regression", "linear score per class + softmax, L2 penalty (C)"),
        ("Random Forest", "many deep trees on bootstrap samples, probabilities averaged"),
        ("XGBoost", "boosting rounds (one tree per class each), fixing earlier errors"),
        ("MLP", "small neural network, ReLU, Adam, early stopping")]
y = 430
for n, t in rows:
    d.box(f"<b>{n}</b>: {t}", 60, y, 840, size=21)
    y -= 82

# 7
d.slide("Hyperparameter Tuning on Validation")
d.bullets(["Grid search on the training days, scored on 10–11 January (mean of 3 seeds)",
           "Selected configurations:",
           "  LR: C = 10 (weaker regularisation)",
           "  RF: 100 trees, no depth limit, balanced class weights",
           "  XGBoost: 100 boosting rounds, depth 6, learning rate 0.05, balanced",
           "  MLP: one hidden layer with 16 units, alpha = 0.01",
           "Tuned vs. default (5 seeds): validation macro-F1 +0.045 to +0.075"], 50, 430, 860, size=20)

# 8
d.slide("Main Result: Validation vs. Test")
d.image(FIG / "final_val_test.png", 30, 455, w=560, h=330)
d.bullets([f"<b>Logistic Regression is best</b>: val {FIN['LR_tuned']['val']['mean']:.3f}, test "
           f"{FIN['LR_tuned']['test']['mean']:.3f}",
           "Every model: test much higher than validation",
           "Tuning lowered test score of RF, XGBoost, MLP",
           "  one occupied validation day → selection adapts to that day"], 610, 430, 320, size=17)

# 9
d.slide("Why Is Validation So Hard?")
d.image(FIG / "final_confusion_val.png", 40, 455, w=880, h=230)
d.bullets(["10 Jan, 15:00–17:00: three people in a <b>dark room</b> (≤ 10 lux)",
           "181–184 of 201 predicted as empty by LR, RF and XGBoost",
           "LR gets the two-person samples right (84 of 93) → higher validation score"], 50, 210, 860, size=18)

# 10
d.slide("Class Imbalance")
im = R["imbalance"]
d.bullets(["Compared: no re-weighting, class weights, random oversampling",
           f"Class weights help trees on validation (RF {im['RF']['none']['val']:.3f} → {im['RF']['class_weight']['val']:.3f}, "
           f"XGB {im['XGB']['none']['val']:.3f} → {im['XGB']['class_weight']['val']:.3f})",
           "  … but lower their test score",
           "Oversampling (minority copies): helps trees, hurts LR and MLP on validation",
           "Imbalance handling moves errors between classes 2 and 3",
           "It cannot fix the dark room: that is a shift in the input"], 50, 430, 860, size=21)

# 11
d.slide("Sensor Ablation (Validation)")
d.image(FIG / "final_ablation.png", 30, 460, w=440, h=400)
d.bullets(["LR needs light: 0.627 → 0.471 without it",
           "Trees improve without CO<sub>2</sub> (RF 0.449 → 0.541)",
           "Only sound or only PIR beats the full tree models",
           "No subset helps every model → we keep all sensors",
           "One occupied validation day → indications only"], 490, 430, 440, size=17)

# 12
d.slide("Noise Robustness")
d.image(FIG / "final_noise.png", 40, 455, w=880, h=320)
d.bullets(["Test: scores mostly fall as noise grows; LR highest for small noise, MLP for strong",
           "Validation: noise helps RF and MLP. Possible reason: it blurs the misleading low light values"], 50, 125, 860, size=17)

# 13
d.slide("Missing Sensors and Imputation")
d.image(FIG / "final_missing.png", 30, 455, w=900, h=250)
d.bullets(["Missing <b>light</b> is the worst case: mean imputation → 0.22–0.26 (LR, RF, XGB); MLP 0.59",
           "kNN imputation from the other sensors recovers 0.69–0.72, better than retraining",
           "Missing CO<sub>2</sub> with mean imputation: LR 0.997 → 0.808 (kNN: 0.986)"], 50, 190, 860, size=18)

# 14
d.slide("Leave-One-Day-Out and Efficiency")
d.image(FIG / "final_lodo.png", 30, 450, w=470, h=300)
ef = R["efficiency"]
lo = R["lodo"]
d.bullets([f"Mean over 3 days: LR {lo['LR']['mean']:.3f}, MLP {lo['MLP']['mean']:.3f}, "
           f"RF {lo['RF']['mean']:.3f}, XGB {lo['XGB']['mean']:.3f}",
           "10 Jan is the hardest day for every model",
           "Proposal's 74%: same check, earlier RF setup (0.738)",
           f"LR: {ef['LR']['inference_us_per_sample']:.1f} µs per sample, {ef['LR']['size_kb']:.0f} KB",
           f"RF: {ef['RF']['inference_us_per_sample']:.0f} µs, {ef['RF']['size_kb']:.0f} KB"], 520, 430, 410, size=17)

# 15
d.slide("Conclusions")
d.bullets(["On a familiar day: <b>0.997 macro-F1</b> with Logistic Regression",
           "On a new day with different light: 0.45–0.63 for all models",
           "The simplest model generalised best, and is the fastest and smallest",
           "One validation day is not enough to trust tuning",
           "Losing light hurts most; kNN imputation recovers much of it",
           "Future: more days, light-independent features, sequence models"], 50, 430, 860, size=21)
d.c.setFillColor(ACCENT); d.c.setFont("Sans-B", 26); d.c.drawCentredString(W / 2, 60, "Thank you! Questions?")
d.save()
print(OUT, d.n, "slides")
