"""Content of the CS464 final report (Group 20). Numbers come from results/*.json."""
import json
from decimal import ROUND_HALF_UP, Decimal
import re
from pathlib import Path

R = json.loads((Path(__file__).resolve().parents[1] / "results" / "final_results.json").read_text(encoding="utf-8"))
FIN = R["final"]


def f(x, n=3):
    # half-up rounding; values that sit on a rounding boundary are stored with six decimals
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def ms(key, split):
    d = FIN[key][split]
    return f"{f(d['mean'])} ± {f(d['std'])}" if d["std"] > 0 else f(d["mean"])


TITLE = ["CS 464", "Final Report: Robust Room Occupancy Estimation", "Group 20"]
AUTHORS = [
    ("Turan Emre Adıgüzel", "22203033"),
    ("Ali Osman Karahasanoğlu", "22201636"),
    ("Batıkan Bora Özüer", "22202849"),
    ("Merve Topuz", "22302937"),
    ("Öykü Kurt", "22202131"),
]
DATE = "December 25, 2026"

C = []
h1 = lambda t: C.append(("h1", t))
h2 = lambda t: C.append(("h2", t))
p = lambda t: C.append(("p", t))
ul = lambda *items: C.append(("ul", list(items)))
ol = lambda *items: C.append(("ol", list(items)))
table = lambda cap, head, rows, **kw: C.append(("table", cap, head, rows, kw))
fig = lambda fl, cap, w=0.85: C.append(("fig", fl, cap, w))

M = ["LR", "RF", "XGB", "MLP"]
NAME = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost", "MLP": "MLP"}

# ======================================================================= 1
h1("Introduction")
p("The goal of this project is to estimate how many people are in a room (0, 1, 2 or 3) from simple environmental "
  "sensors: temperature, light, sound, CO2 and passive-infrared (PIR) motion sensors. Knowing the occupancy of a room "
  "is useful for controlling heating, ventilation and lighting, and doing it without cameras protects the privacy of "
  "the people inside.")
p("In a building, the model has to work on days it has never seen. Our main question is "
  "therefore not only how accurate the models are, but how well they **transfer to a new day**, and how they behave "
  "when the input is imperfect. We compare four models, Logistic Regression, Random Forest, XGBoost and a Multi-Layer "
  "Perceptron (MLP), on one fixed day-based split, and we study:")
ul("how much tuning on a separate validation day helps on the test day,",
   "which sensor types are useful when the model is applied to a different day (sensor ablation),",
   "how performance changes with Gaussian noise on the readings and with a missing sensor group, and how much "
   "different imputation strategies help,",
   "whether class weighting or oversampling helps with the strong class imbalance, and",
   "how fast and how large each model is.")
p("In short, Logistic Regression is the best model in our study: it has the highest validation macro-F1 "
  f"({f(FIN['LR_tuned']['val']['mean'])}), the highest test macro-F1 ({f(FIN['LR_tuned']['test']['mean'])}) and the "
  f"highest leave-one-day-out mean ({f(R['lodo']['LR']['mean'])}). All models, however, struggle on 10 January 2018, "
  "the only occupied day in the validation split, where the room was dark while three people were present.")

# ======================================================================= 2
h1("Dataset")
h2("Dataset Analysis")
p("We use the UCI Room Occupancy Estimation dataset [1, 2]. It contains 10,129 tabular samples recorded about every "
  "30 seconds (median interval 31 s) in one room between 22 December 2017 and 11 January 2018. The data has no images "
  "and no missing values. Each sample has a date, a time, 16 numeric sensor-derived features (Table 1) and the label "
  "`Room_Occupancy_Count`.")
table("Sensor features in the dataset",
      ["Sensor type", "Features", "Unit / range"],
      [["Temperature", "S1_Temp to S4_Temp", "24.4 to 29.0 °C"],
       ["Light", "S1_Light to S4_Light", "0 to 280 lux"],
       ["Sound", "S1_Sound to S4_Sound", "0.04 to 3.88 V (microphone amplitude)"],
       ["CO2", "S5_CO2, S5_CO2_Slope", "345 to 1270 ppm; slope over a sliding window"],
       ["Motion (PIR)", "S6_PIR, S7_PIR", "binary 0/1"]], align="lll", widths=[3.2, 4.6, 7.4])
p("There are four classes (0, 1, 2 and 3 occupants) and the data is highly imbalanced: 81.2% of the samples are from "
  "an empty room (Table 2).")
table("Class distribution of the whole dataset",
      ["Occupants", "Samples", "Share"],
      [["0", "8,228", "81.2%"], ["1", "459", "4.5%"], ["2", "748", "7.4%"], ["3", "694", "6.9%"]],
      align="crr", widths=[3, 3, 3])
p("Two observations shaped how we designed the experiments:")
ul("**People are present on only three days.** Only 22 Dec 2017, 23 Dec 2017 and 10 Jan 2018 contain occupied "
   "samples; the other four days contain only an empty room. Class 1 appears only on 22 and 23 December.",
   "**Light, sound and CO2 change most with occupancy.** Mean S1_Light is 2.7 lux for an empty room and 113 to 136 lux "
   "when people are present, and mean CO2 rises from 404 ppm (empty) to 851 ppm (three people). Mean temperatures of "
   "the classes differ by at most about 1.4 °C. The four light sensors are strongly correlated with each other, and "
   "so are the four temperature sensors.")
fig("timeseries_2017-12-22.png", "Light, sound, CO2 and temperature on 22 Dec 2017 with the true occupant count "
    "(bottom). Light and sound react to occupancy almost immediately, CO2 and temperature with a delay.", 0.8)
fig("feature_by_class.png", "Distribution of six features per class (box = interquartile range, outliers hidden). "
    "The empty room is clearly separated, while classes 2 and 3 overlap.", 0.9)

h2("Dataset Preprocessing")
p("**Day-based split.** Readings taken 30 s apart are very similar, so a random split would put almost the same "
  "sample in both training and test data and give optimistic scores. We therefore split the data "
  "**by calendar day**: validation days are separate from the test day, and **the same split is used for every model "
  "and every main experiment** (only the leave-one-day-out check in Section 5 uses other splits). Because only three days are occupied, each split gets exactly one occupied day; training and validation also contain empty days "
  "(Table 3, Figure 3). The code checks that no day appears in more than one split.")
table("Fixed day-based split and samples per class",
      ["Split", "Days", "0", "1", "2", "3", "Total"],
      [["Train", "22, 24, 25, 26 Dec 2017", "4,480", "205", "257", "363", "5,305 (52%)"],
       ["Validation", "10, 11 Jan 2018", "1,751", "0", "93", "201", "2,045 (20%)"],
       ["Test", "23 Dec 2017", "1,997", "254", "398", "130", "2,779 (27%)"]],
      align="llrrrrr", widths=[2.3, 4.5, 1.4, 1.1, 1.1, 1.1, 2.6])
fig("split_distribution.png", "Class distribution per split.", 0.55)
p("Class 1 exists on only two days, so it cannot appear in all three splits; the validation days have no class-1 "
  "samples. Validation macro-F1 is therefore always computed over the fixed label set {0, 2, 3} "
  "(`zero_division = 0`), and test macro-F1 over all four classes.")
p("**Other steps.** Date and Time are not used as features, so the models cannot use the time of day or the date "
  "directly. No imputation is needed for the clean data. Logistic Regression and the MLP use a standard scaler that "
  "is fitted on the training split only (inside a scikit-learn pipeline); the tree-based models use the raw values.")
p("**A key insight.** On 10 January, the only occupied validation day, the room was dark between 15:00 and 16:59 "
  "although three people were present: all three-person samples that the Random Forest baseline misclassified as empty have "
  "S1_Light of at most 10 lux, while three-person training samples have a mean of 153 lux. This shift between days "
  "explains most validation errors in Section 6.")

# ======================================================================= 3
h1("Coding Environment")
p("All code is written in Python 3.12 and runs on a laptop CPU; no GPU is needed because every model trains in "
  "under a second. The tools are listed in Table 4. The code is organised into separate scripts for data loading and "
  "splitting, dataset analysis, the progress-report baselines, the final experiments and the figures, which are "
  "run in this order to produce the results and figures.")
table("Tools and libraries",
      ["Tool", "Use"],
      [["pandas, NumPy", "Loading the CSV, time stamps, split construction, statistics"],
       ["scikit-learn 1.9 [4]", "Logistic Regression, Random Forest, MLP, scaling, imputation, metrics"],
       ["XGBoost 3.4 [6]", "Gradient-boosted trees"],
       ["Matplotlib [5]", "All figures"],
       ["Git", "Version control within the team"]], align="ll", widths=[5, 10.2])

# ======================================================================= 4
h1("Details of the Trained Models")
p("We chose four models that differ in how they draw decision boundaries: one linear model, two tree ensembles and "
  "one neural network. Table 5 lists the hyperparameters we tuned and the values selected on the validation split.")

h2("Logistic Regression")
p("Multinomial Logistic Regression computes one linear score per class from the standardised features and turns "
  "the scores into probabilities with the softmax function. It is trained by minimising the cross-entropy loss with "
  "an L2 penalty. The inverse regularisation strength C controls the trade-off: a small C keeps the weights small and "
  "the model simple, a large C lets it fit the training days more closely. Because the classes in our data are "
  "separated mostly by the level of a few sensors (light, CO2, sound), a linear model is a natural baseline.")

h2("Random Forest")
p("A Random Forest [3] is an ensemble of decision trees. Each tree is trained on a bootstrap sample of the training "
  "data, and at each split it looks at only a random subset of the features (√16 = 4) and picks the threshold that "
  "reduces Gini impurity, 1 − Σ p_k², the most. The class probabilities of all trees are averaged. Because the trees "
  "see different data, their errors are less correlated and the average is more stable than a single deep tree. "
  "Deeper trees and smaller leaves fit the training days more closely; class weights make errors on the rare classes "
  "more costly.")

h2("XGBoost")
p("XGBoost [6] also builds an ensemble of trees, but sequentially in boosting rounds (with four classes, each round "
  "adds one tree per class): each new tree is fitted to the errors (gradients of "
  "the loss) of the trees before it, and its contribution is scaled by the learning rate. We use shallow to medium "
  "trees, row and column subsampling of 0.8, and optional class-balanced sample weights. A smaller learning rate with "
  "more rounds usually generalises better; deeper trees can model feature interactions but also overfit faster.")

h2("Multi-Layer Perceptron")
p("The MLP is a feed-forward neural network with ReLU hidden units and a softmax output, trained with the Adam "
  "optimiser on the cross-entropy loss. We use scikit-learn's `MLPClassifier` with standardised inputs, early "
  "stopping on 10% of the training data and up to 300 epochs. The number and size of the hidden layers control the "
  "capacity of the network, and the L2 penalty alpha limits the size of the weights.")

table("Tuning grids and the configuration selected on validation macro-F1",
      ["Model", "Grid (all combinations)", "Selected"],
      [["LR", "C = {0.01, 0.1, 1, 10, 100}; class weight = {none, balanced}", "C = 10, no class weight"],
       ["RF", "trees = {100, 300}; max depth = {none, 4, 8}; min leaf = {1, 10, 50}; class weight = {none, balanced}",
        "100 trees, no depth limit, min leaf 1, balanced"],
       ["XGBoost", "boosting rounds = {100, 300}; max depth = {2, 4, 6}; learning rate = {0.05, 0.3}; class weight = {none, "
        "balanced}", "100 rounds, depth 6, learning rate 0.05, balanced"],
       ["MLP", "hidden layers = {(16), (64), (64, 32)}; alpha = {0.0001, 0.01, 1}", "one hidden layer of 16, "
        "alpha = 0.01"]], align="lXl", widths=[1.9, 8.2, 5.1])

# ======================================================================= 5
h1("Experimental Setup")
p("All experiments use the fixed split of Table 3 and all 16 sensor features unless stated otherwise. Because 81% of "
  "the samples come from an empty room, **macro-F1** (the unweighted mean of the per-class F1 scores) is the main "
  "metric; accuracy is reported as a secondary score. For Random Forest, XGBoost and the MLP the results depend on "
  "the random seed, so we average over seeds and report the spread.")
p("The experiments and their goals are:")
ol("**Hyperparameter tuning.** For each model we train every configuration of the grid in Table 5 on the training "
   "days and score it on the validation days (mean of seeds 0 to 2). The configuration with the highest validation "
   "macro-F1 is selected. The test day plays no role in this choice.",
   "**Final comparison.** The selected configuration of each model is trained with seeds 0 to 4 and evaluated on the "
   "test day. For reference, we also report a default configuration of each model, which uses the library default "
   "values for the tuned hyperparameters (LR: C = 1; RF: 100 trees; XGBoost: 100 rounds, depth 6, learning rate 0.3; "
   "MLP: 100 hidden units, alpha = 0.0001) and keeps the fixed settings of Section 4 (for example XGBoost subsampling "
   "0.8 and MLP early stopping).",
   "**Class imbalance.** For each selected model we compare no re-weighting, class-balanced weights and random "
   "oversampling. Oversampling keeps every original training sample and adds random copies of the minority-class "
   "samples until each class is as large as the empty-room class. Because it is random, it uses seeds 0 to 2 for every "
   "model, including Logistic Regression. For the MLP, copies of the same sample can fall into both its training part "
   "and its internal early-stopping part, so its early stopping is less reliable in this setting.",
   "**Sensor ablation.** We retrain each selected model with one sensor type removed and with only one sensor type, "
   "and score it on validation only.",
   "**Noise robustness.** We add Gaussian noise to every continuous feature of the validation and test data, with a "
   "standard deviation of 0, 0.1, 0.25, 0.5 or 1 times the training standard deviation of that feature (three noise "
   "draws per level). The binary PIR features are left unchanged.",
   "**Missing sensors.** We remove one sensor group from the validation and test data and fill it with (a) the "
   "training mean, (b) a k-nearest-neighbour imputer (k = 5) fitted on the training data that estimates the missing "
   "group from the other sensors, or (c) we retrain the model without that group.",
   "**Efficiency.** We measure training time, inference time per sample and the size of the stored model.",
   "**Leave-one-day-out check.** Each occupied day is held out in turn and the selected model is trained on all "
   "other days. Every run uses the validation or test day for training, so this is a diagnostic only.")
p("The test day was also used in the progress report, and the class-imbalance and robustness experiments (3, 5, 6) "
  "report test scores for the already selected models. No model, hyperparameter or sensor subset was chosen using the test day.")

# ======================================================================= 6
h1("Results & Discussion")
h2("Hyperparameter Tuning and Final Comparison")
rows = []
for m in M:
    for tag, lab in (("tuned", "tuned"), ("default", "default")):
        k = f"{m}_{tag}"
        rows.append([f"{NAME[m]} ({lab})", ms(k, "val"), ms(k, "test"), f(FIN[k]["test_acc"]["mean"]),
                     f(FIN[k]["train"]["mean"])])
table("Validation and test results (mean ± std over seeds 0 to 4; LR is deterministic). Validation macro-F1 is over "
      "classes 0/2/3, test macro-F1 over all four classes.",
      ["Model", "Val macro-F1", "Test macro-F1", "Test acc.", "Train macro-F1"], rows,
      align="lrrrr", bold_rows=[0], midrule_before=None, widths=[5.4, 3, 3, 2, 2.6])
fig("final_val_test.png", "Validation and test macro-F1 of the tuned models (error bars: std over seeds).", 0.8)
p(f"Logistic Regression has the highest validation macro-F1 ({f(FIN['LR_tuned']['val']['mean'])}), so it is our "
  f"selected model. It also reaches {f(FIN['LR_tuned']['test']['mean'])} macro-F1 on the test day, with only four "
  "errors out of 2,779 samples (Figure 5). Tuning raised the validation score of every model (by 0.045 to 0.075), but for "
  "the three non-linear models it **lowered** the test score: for example, Random Forest went from "
  f"{f(FIN['RF_default']['test']['mean'])} to {f(FIN['RF_tuned']['test']['mean'])} and XGBoost from "
  f"{f(FIN['XGB_default']['test']['mean'])} to {f(FIN['XGB_tuned']['test']['mean'])}. Both selected tree models use "
  "class-balanced weights, which help on the validation day, and on the test day they confuse two and three people "
  "(138 and 142 two-person samples predicted as three). For Random Forest, class weights are the only difference "
  "from the default configuration; for XGBoost the learning rate also changed, so we cannot attribute these errors "
  "to the weights alone. With only one occupied validation day, the selection "
  "adapts to that particular day; this is the main limitation of the study.")
p("The tree models and the MLP fit the training data very closely (train macro-F1 0.97 to 1.00) and still lose a lot "
  "on the validation day. Logistic Regression is less flexible, and this seems to help it transfer to new days.")
fig("final_confusion_test.png", "Confusion matrices of the tuned models on the test day (23 Dec 2017, seed 0).", 1.0)

h2("Why the Validation Day Is Hard")
fig("final_confusion_val.png", "Confusion matrices of the tuned models on the validation days (rows: true classes "
    "0, 2, 3; seed 0).", 1.0)
p("Figure 6 shows the same two error groups for all models. First, almost all three-person samples recorded between "
  "15:00 and 16:59 on 10 January are predicted as an empty room (181 to 184 of 201 for LR, RF and XGBoost). In this "
  "period the light sensors read at most 10 lux; in 77% of these samples at least one PIR sensor was active, and mean "
  "CO2 was 386 ppm in the first hour, no higher than in an empty room. The MLP recognises most "
  "of them as occupied (only 43 predicted as empty, against 181 to 184 for the other models). Second, two-person samples recorded after 17:00 under normal "
  "light are often predicted as three people. Logistic Regression gets most of these right (84 of 93), which is the "
  "main reason for its higher validation score. Why the room was dark is not known from the data.")

h2("Class Imbalance")
im = R["imbalance"]
rows = []
for m in M:
    r = im[m]
    cw = r.get("class_weight")
    rows.append([NAME[m], f"{f(r['none']['val'])} / {f(r['none']['test'])}",
                 f"{f(cw['val'])} / {f(cw['test'])}" if cw else "n/a",
                 f"{f(r['oversampling']['val'])} / {f(r['oversampling']['test'])}"])
table("Class-imbalance handling for the selected configurations: validation / test macro-F1 (mean of seeds 0 to 2). "
      "MLPClassifier has no class_weight parameter; we did not try sample-weighted MLP training.",
      ["Model", "No re-weighting", "Class weights", "Oversampling"], rows, align="lrrr", widths=[4, 3.6, 3.6, 3.6])
p("Re-weighting the classes helps the tree models on validation (Random Forest 0.394 to 0.449, XGBoost 0.402 to 0.502), "
  "which is why the tuning selected it, but it lowers their test scores. Oversampling also helps the tree models on validation "
  "(Random Forest 0.394 to 0.430, XGBoost 0.402 to 0.500), but is worse than no re-weighting for Logistic Regression "
  "(0.627 to 0.557) and the MLP (0.521 to 0.476). On the test day it lowers Logistic Regression and the tree models, "
  "while the MLP improves (0.920 to 0.983). In our data, imbalance handling mainly moves errors between "
  "classes 2 and 3 and cannot fix the dark-room problem, which is a shift in the input rather than a lack of "
  "minority samples.")

h2("Sensor Ablation")
fig("final_ablation.png", "Sensor ablation with the selected configurations: validation macro-F1 (mean of seeds "
    "0 to 2).", 0.62)
p("Figure 7 shows which sensors are useful on the validation day. For Logistic Regression, light and temperature are "
  "the most important groups: removing light lowers validation macro-F1 from 0.627 to 0.470 and removing temperature "
  "to 0.548, while removing sound, CO2 or PIR changes little. For the tree models, removing CO2 helps (Random Forest "
  "0.449 to 0.541, XGBoost 0.502 to 0.546), and models with only sound or only PIR score higher than the full models. "
  "With temperature alone, LR, Random Forest and XGBoost score only 0.308, about what a model that always predicts an empty room would get. The MLP behaves differently: removing light helps it "
  "(0.563) and removing CO2 hurts it (0.367). There is no sensor subset that helps every model, so we keep all sensors. "
  "These results come from a single occupied validation day and should be read as indications.")

h2("Noise Robustness")
fig("final_noise.png", "Macro-F1 under Gaussian noise added to the continuous features of the validation and test "
    "data (mean of seeds 0 to 2 and three noise draws).", 0.95)
p("On the test day all models lose performance as the noise grows, apart from a negligible change for XGBoost at the "
  "smallest level (Figure 8). Logistic Regression keeps the highest score for small noise (0.993 at 0.1 and 0.941 at 0.25 training standard deviations) but drops fastest at high noise "
  "(0.583 at 1.0), where the MLP keeps the highest score (0.692). On the validation day, noise **improves** "
  "Random Forest and the MLP (Random Forest 0.449 to 0.534 at 1.0), and XGBoost up to moderate noise. One possible "
  "explanation is that the noise blurs the very low light values that make the models predict an empty room; we did "
  "not test this directly, for example by adding noise to the light sensors only.")

h2("Missing Sensors and Imputation")
fig("final_missing.png", "Test macro-F1 when one sensor group is missing (mean of seeds 0 to 2). Dashed line: no sensor "
    "missing.", 1.0)
p("Losing the light sensors is by far the most harmful case (Figure 9). With mean imputation every light reading "
  "becomes the training mean, which looks like a weakly lit room, and test macro-F1 falls to between 0.22 and 0.26 for LR, RF and "
  "XGBoost; the MLP is less affected (0.593). The kNN imputer, which estimates the light values from the other "
  "sensors, recovers 0.69 to 0.70 for these three models (0.715 for the MLP), and is also better than retraining without light (0.64 to 0.68). Missing CO2 also hurts Logistic Regression with mean "
  "imputation (0.808), but kNN imputation brings it back to 0.986. Missing temperature, sound or PIR changes the test score less. On the validation day, with light missing, "
  "retraining without light is the best strategy for Random Forest, XGBoost and the MLP (0.451, 0.462 and 0.563) and kNN "
  "for Logistic Regression (0.486); mean imputation is the worst strategy for LR and the tree models there as well. "
  "kNN imputation is the best or close to the best strategy in most cases on the test day, while mean imputation is "
  "risky for sensors with a large range such as light.")

h2("Efficiency")
ef = R["efficiency"]
table("Efficiency of the selected models (training on 5,305 samples; inference averaged over the test day)",
      ["Model", "Training time (s)", "Inference (µs/sample)", "Model size (KB)", "Val macro-F1"],
      [[NAME[m], f(ef[m]["train_s"], 2), f(ef[m]["inference_us_per_sample"], 1), f(ef[m]["size_kb"], 1),
        f(FIN[f"{m}_tuned"]["val"]["mean"])] for m in M], align="lrrrr", widths=[4, 2.8, 3.2, 2.8, 2.4])
p("Measured on a laptop CPU, all models need far less time than the 30 s between two readings. Logistic "
  f"Regression is also the fastest (about {f(ef['LR']['inference_us_per_sample'], 1)} µs per sample) and the smallest "
  f"model (2 KB), while the Random Forest is about "
  f"{round(ef['RF']['inference_us_per_sample'] / ef['LR']['inference_us_per_sample'] / 5) * 5} times slower and more "
  "than 300 times larger. Timings vary slightly between runs. This suggests that Logistic Regression would be the most practical "
  "choice for a small building controller, although we did not test it on such a device.")

h2("Leave-One-Day-Out Check")
fig("final_lodo.png", "Leave-one-day-out macro-F1 of the selected configurations (diagnostic only).", 0.7)
lo = R["lodo"]
p(f"The leave-one-day-out check gives the same ranking as the test day (Figure 10): Logistic Regression has the highest mean "
  f"({f(lo['LR']['mean'])}), followed by the MLP ({f(lo['MLP']['mean'])}), Random Forest ({f(lo['RF']['mean'])}) and "
  f"XGBoost ({f(lo['XGB']['mean'])}). For every model, 10 January is the hardest held-out day (0.52 to 0.59), while "
  "22 and 23 December reach 0.77 to 0.94. The 74% reported in our proposal was this kind of three-day average for a "
  "Random Forest; the fixed test day (23 December) is one of the easier days, which explains why test scores are "
  "much higher than validation scores.")

# ======================================================================= 7
h1("Conclusions")
p("**Can we estimate room occupancy from environmental sensors on a new day?** On a day that resembles the training "
  "days, yes: the selected Logistic Regression reaches 0.997 macro-F1 on 23 December. On a day with a different "
  "light pattern, performance drops sharply for all four models (validation macro-F1 0.45 to 0.63). For Logistic Regression, "
  "Random Forest and XGBoost the main reason is that three people in a dark room look like an empty room; the MLP "
  "recognises most of these samples but often confuses two and three people. Validation and test scores are also "
  "computed over different class sets (0/2/3 and 0/1/2/3), so they are not directly comparable.")
p("**What we learned about the methods:**")
ul("The simplest model generalised best. Logistic Regression was the best model on validation, test and the "
   "leave-one-day-out check, and it is also the fastest and smallest. The flexible models fit the training days "
   "very closely (train macro-F1 0.97 to 1.00) but transferred worse.",
   "With only one occupied validation day, tuning can adapt to that day: it improved every model on validation but "
   "lowered the test score of the three non-linear models. Evaluating on more than one day is necessary to trust a "
   "result.",
   "A random split hides this problem completely (0.990 macro-F1 for Random Forest in our progress report).",
   "Light is the most important sensor for Logistic Regression, and losing it is the most harmful failure on "
   "the test day. When it is missing, imputing it from the other sensors "
   "with kNN is much better than mean imputation.",
   "Class weighting and oversampling do not solve errors caused by a shift in the input.")
p("**Future directions.** More occupied days, ideally with different lighting, would allow a more reliable "
  "validation scheme, such as leave-one-day-out tuning. Features that do not depend on the absolute light level, "
  "such as changes in light, sound and CO2 over time, and sequence models that use several consecutive readings, are "
  "promising ways to make the models less sensitive to lighting conditions.")

# ======================================================================= 8
h1("Workload Distribution")
p("[to be filled by the group]")

# ======================================================================= appendix
h1("Appendix: Top Configurations in Hyperparameter Tuning")
rows = []
for m in M:
    for r in R["tuning"][m]["top"][:3]:
        rows.append([NAME[m], re.sub(r"\b(cw|n|h|lr|depth|leaf)=", lambda k: {"cw": "class weight=", "n": "rounds=" if m == "XGB" else "trees=", "h": "hidden=", "lr": "learning rate=", "depth": "max depth=", "leaf": "min leaf="}[k.group(1)], r["params"]).replace("None", "none"),
                     f"{f(r['val_macro_f1'])}", f"{f(r['val_std'])}"])
table("The three best configurations of each model on validation macro-F1 (mean and std over seeds 0 to 2)",
      ["Model", "Configuration", "Val macro-F1", "Std"], rows, align="lXrr", widths=[3.4, 8.2, 2.2, 1.4])

REFS = [
    "A. P. Singh, V. Jain, S. Chaudhari, F. A. Kraemer, S. Werner and V. Garg, \"Machine Learning-Based Occupancy "
    "Estimation Using Multivariate Sensor Nodes,\" in *2018 IEEE Globecom Workshops (GC Wkshps)*, Abu Dhabi, 2018.",
    "A. P. Singh and S. Chaudhari, *Room Occupancy Estimation* [Dataset], UCI Machine Learning Repository, 2018. "
    "DOI: 10.24432/C5P605. Available: `https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation`.",
    "L. Breiman, \"Random Forests,\" *Machine Learning*, vol. 45, no. 1, pp. 5-32, 2001.",
    "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" *Journal of Machine Learning Research*, "
    "vol. 12, pp. 2825-2830, 2011.",
    "J. D. Hunter, \"Matplotlib: A 2D Graphics Environment,\" *Computing in Science & Engineering*, vol. 9, no. 3, "
    "pp. 90-95, 2007.",
    "T. Chen and C. Guestrin, \"XGBoost: A Scalable Tree Boosting System,\" in *Proc. 22nd ACM SIGKDD Int. Conf. on "
    "Knowledge Discovery and Data Mining*, 2016, pp. 785-794.",
]
