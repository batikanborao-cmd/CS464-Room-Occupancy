"""Builds the CS464 progress report from one content source.

Outputs (in this folder):
  main.tex                              LaTeX source (compile on Overleaf: pdflatex main.tex, twice for the contents)
  CS464_Progress_Report_Group20.pdf     PDF rendered with ReportLab in the same layout

Inline markup in the text below: **bold**, *italic*, `code`.
"""
import re
from pathlib import Path

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.lib.utils import ImageReader

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"

TITLE = ["CS 464", "Progress Report: Robust Room Occupancy Estimation", "Group 20"]
AUTHORS = [
    ("Turan Emre Adıgüzel", "22203033"),
    ("Ali Osman Karahasanoğlu", "22201636"),
    ("Batıkan Bora Özüer", "22202849"),
    ("Merve Topuz", "22302937"),
    ("Öykü Kurt", "22202131"),
]
DATE = "November 29, 2026"

# ---------------------------------------------------------------- content
# ("h1", text) ("h2", text) ("p", text) ("ul", [items]) ("ol", [items])
# ("table", caption, header, rows, {"bold_rows": [...], "align": "lrr..."}) ("fig", file, caption, width_fraction)
C = []
h1 = lambda t: C.append(("h1", t))
h2 = lambda t: C.append(("h2", t))
p = lambda t: C.append(("p", t))
ul = lambda *items: C.append(("ul", list(items)))
ol = lambda *items: C.append(("ol", list(items)))
table = lambda cap, head, rows, **kw: C.append(("table", cap, head, rows, kw))
fig = lambda f, cap, w=0.85: C.append(("fig", f, cap, w))

h1("Introduction")
p("The goal of this project is to estimate the number of people in a room (0, 1, 2 or 3) from non-intrusive "
  "environmental sensors (temperature, light, sound, CO2 and passive-infrared motion) instead of cameras. "
  "Camera-free occupancy estimation is useful for energy-efficient heating, ventilation and lighting control "
  "while preserving privacy.")
p("We will also test how performance changes when sensors are removed, measurements become noisy, or readings "
  "are missing. The final study will compare Logistic Regression, Random Forest, XGBoost and a Multi-Layer "
  "Perceptron on the same day-based evaluation protocol.")
p("This progress report covers the first phase: dataset analysis, the fixed train/validation/test split that all "
  "later experiments will share, initial results of a Random Forest and a Logistic Regression, and a first sensor "
  "ablation on the validation split. Both untuned models score much higher on the test day than on the validation "
  "days (macro-F1 0.906 versus 0.429 for Random Forest, 0.995 versus 0.582 for Logistic Regression), so the result "
  "depends strongly on which day is evaluated.")

h1("Dataset")
h2("Dataset Analysis")
p("We use the UCI Room Occupancy Estimation dataset [1, 2]: 10,129 tabular samples recorded every ~30 seconds "
  "(median interval 31 s) in a room between 22 December 2017 and 11 January 2018. There are no missing values "
  "and no images; each sample has a date, a time, 16 numeric sensor features and the label "
  "`Room_Occupancy_Count`. The sensors are summarised in Table 1.")
table("Sensor features in the dataset",
      ["Sensor type", "Features", "Unit / range"],
      [["Temperature", "S1–S4_Temp", "24.4–29.0 °C"],
       ["Light", "S1–S4_Light", "0–280 lux"],
       ["Sound", "S1–S4_Sound", "0.04–3.88 V (microphone amplitude)"],
       ["CO2", "S5_CO2, S5_CO2_Slope", "345–1270 ppm; slope over a sliding window"],
       ["Motion (PIR)", "S6_PIR, S7_PIR", "binary 0/1"]], align="lll", widths=[3.2, 4.6, 7.4])
p("The target has four classes (0, 1, 2, 3 occupants) and is highly imbalanced: an empty room accounts for "
  "81.2% of the samples (Table 2).")
table("Class distribution of the whole dataset",
      ["Occupants", "Samples", "Share"],
      [["0", "8,228", "81.2%"], ["1", "459", "4.5%"], ["2", "748", "7.4%"], ["3", "694", "6.9%"]], align="crr", widths=[3, 3, 3])
p("Two findings from the analysis shape the rest of the project:")
ul("**Occupancy is concentrated in three days.** Only 22 Dec 2017, 23 Dec 2017 and 10 Jan 2018 contain people; "
   "the other four days contain only empty-room samples. Class 1 appears only on 22 and 23 Dec 2017.",
   "**Light, sound and CO2 separate the classes most clearly.** Mean S1_Light is 2.7 lux for an empty room versus "
   "113–136 lux when occupied, and mean CO2 rises from 404 ppm (0 people) to 851 ppm (3 people). Mean "
   "temperature differs by less than 1 °C between classes. The four light sensors are strongly correlated with "
   "each other, as are the four temperature sensors.")
fig("timeseries_2017-12-22.png", "Light, sound, CO2 and temperature on 22 Dec 2017 with the true occupant count "
    "(bottom). Light and sound change with occupancy almost instantly; CO2 and temperature follow with a delay.", 0.8)
p("Figure 1 shows one occupied day. Figure 2 shows the distribution of six features per class: an empty room is "
  "clearly separated, while classes 2 and 3 overlap strongly.")
fig("feature_by_class.png", "Distribution of six features per class (box = interquartile range, outliers hidden).", 0.9)

h2("Dataset Preprocessing")
p("**Split.** Consecutive readings 30 s apart are nearly identical, so a random split puts near-duplicates of test "
  "samples into training and gives optimistic scores (Section 6.5). Following our TA's feedback, we use a "
  "**day-based split** in which validation days are separate from test days, and **the same split is used for "
  "every model and experiment** (defined once in the code). Because only three days are occupied, each split "
  "receives exactly one occupied day, plus empty days to balance sizes (Table 3, Figure 3). The code checks "
  "that no calendar day appears in more than one split.")
table("Fixed day-based split and samples per class",
      ["Split", "Days", "0", "1", "2", "3", "Total"],
      [["Train", "22, 24, 25, 26 Dec 2017", "4,480", "205", "257", "363", "5,305 (52%)"],
       ["Validation", "10, 11 Jan 2018", "1,751", "0", "93", "201", "2,045 (20%)"],
       ["Test", "23 Dec 2017", "1,997", "254", "398", "130", "2,779 (27%)"]], align="llrrrrr", widths=[2.3, 4.5, 1.4, 1.1, 1.1, 1.1, 2.6])
fig("split_distribution.png", "Class distribution per split.", 0.6)
p("Train and test contain all four classes. The validation days contain no class-1 samples: class 1 exists only "
  "on two days, so it cannot appear in three disjoint day groups. This is a structural limit of the dataset. "
  "Validation macro-F1 is therefore computed over a fixed label set {0, 2, 3} (`zero_division = 0`), the same for "
  "every model, and class-1 performance cannot be monitored on validation during tuning. We plan to confirm this "
  "choice with our TA.")
p("**Other steps.** Date and Time are dropped from the features so the model cannot memorise when a day was "
  "recorded. No imputation is needed. Tree-based models do not require feature scaling; for Logistic Regression, a "
  "standard scaler is fitted on the training split only.")

h1("Coding Environment")
p("All code is written in Python 3.12 and runs on a standard laptop CPU; Random Forest training takes about 0.5 s, "
  "so no GPU is needed at this stage. The tools are listed in Table 4.")
table("Tools and libraries",
      ["Tool", "Use"],
      [["pandas, NumPy", "Loading the CSV, time stamps, split construction, statistics"],
       ["scikit-learn 1.9 [4]", "Random Forest, Logistic Regression, scaling, metrics"],
       ["Matplotlib [5]", "All figures in this report"],
       ["Git + GitHub", "Version control and sharing within the team"],
       ["XGBoost, PyTorch (planned)", "XGBoost and MLP models in the next phase"]], align="ll", widths=[5, 10.2])
p("The code is public on GitHub [6]. `src/common.py` holds data loading and the fixed split, `src/eda.py` "
  "produces the dataset analysis, `src/train_rf.py` trains and evaluates the baseline, "
  "`src/verify_and_ablate.py` checks the split, trains Logistic Regression and runs the sensor ablation, and "
  "`src/leave_one_day_out.py` runs the leave-one-day-out check. Results can be reproduced by installing "
  "`requirements.txt` and running these scripts inside `src/`.")

h1("Details of the Trained Models")
h2("Random Forest")
p("We chose **Random Forest** [3] as the first model because it needs no feature scaling, handles correlated "
  "features, trains in under a second on this data, and reports feature importances that are a first input for the "
  "sensor-ablation study.")
p("**How it works.** A Random Forest is an ensemble of decision trees. Each tree is trained on a bootstrap sample "
  "of the training set (sampling with replacement), and at every split it only considers a random subset of the "
  "features. Each tree greedily chooses the feature and threshold that most reduce Gini impurity, "
  "1 − Σ p_k², where p_k is the fraction of class k in the node. At prediction time the trees' class "
  "probabilities are averaged and the most likely class is returned. Bootstrapping and feature subsampling make "
  "the trees less correlated, so averaging them reduces variance compared with a single deep tree.")
p("**Hyperparameters and their expected effects.** The baseline uses scikit-learn defaults (Table 5); tuning on "
  "the validation split is planned for the final report. A fixed random seed (42) is used so that results are "
  "reproducible.")
table("Random Forest hyperparameters of the baseline and their expected effects",
      ["Hyperparameter", "Value", "Expected effect"],
      [["n_estimators", "100", "More trees give more stable predictions with diminishing returns; training and "
                               "inference time grow linearly."],
       ["max_depth", "None", "Fully grown trees fit the training data perfectly (train macro-F1 = 1.0); limiting "
                             "depth adds bias but can generalise better across days."],
       ["max_features", "sqrt(16) = 4", "Fewer features per split decorrelate the trees; more features make each "
                                        "tree stronger but the ensemble more similar."],
       ["min_samples_leaf", "1", "Larger leaves smooth the decision boundary and reduce overfitting to "
                                 "near-duplicate readings."],
       ["class_weight", "None", "\"balanced\" re-weights classes by inverse frequency, which should help the "
                                "minority classes 1–3."],
       ["criterion", "gini", "Entropy usually gives similar results; minor effect expected."]],
      align="llX", widths=[3.7, 2.6, 8.9])

h2("Logistic Regression")
p("As a simple linear second model we trained **multinomial Logistic Regression** on standardised features. It "
  "computes one linear score per class and converts the scores to probabilities with softmax. We use scikit-learn "
  "defaults (L2 regularisation, C = 1) with max_iter = 5000. A smaller C regularises more strongly and should give a "
  "smoother model; a larger C fits the training days more closely.")

h1("Experimental Setup")
p("Both models are trained on the training days with all 16 sensor features and evaluated on the training, "
  "validation and test splits. The Random Forest results use seed 42; because the score depends on the seed, we also "
  "repeat it with seeds 0–9. A Random Forest with identical settings is trained on a stratified random 80/20 split, "
  "only as a reference. Because 81% of samples are empty-room readings, **macro-F1 is the main metric** (the "
  "unweighted mean of per-class F1, so each class counts equally); accuracy is a secondary score.")
p("**Sensor ablation.** We train on the training days with one sensor type removed, or with only one sensor type, "
  "and score on the **validation split only**, so the test day is not used to choose sensors. Random Forest scores "
  "are averaged over seeds 0–4.")
p("**Leave-one-day-out check.** Each of the three occupied days is held out in turn and the model is trained on all "
  "other days. Because this reuses the validation and test days for training, it is a diagnostic only and is not "
  "used for model selection.")
p("The goals of this first set of experiments are:")
ol("Establish reproducible baselines on the fixed day-based split that every later model is compared against on "
   "the same test day.",
   "Show how optimistic a random split is compared with the day-based split (reference only, not used for model "
   "selection).",
   "Identify which sensors the models rely on and start the sensor ablation.",
   "Check that the split has no day overlap and explain the gap to the preliminary 74% in our proposal.")
p("The protocol follows our TA's feedback. No hyperparameter, model or sensor subset was selected using the test "
  "day. The test day has, however, been scored more than once (both models, several seeds, and diagnostic "
  "checks). From now on, all choices will be made on the validation split, and the final "
  "comparison of all models will be done on the same test day with the same split.")
p("**Planned experiments for the final report:** XGBoost and an MLP on the same split; hyperparameter tuning; a "
  "fuller sensor ablation; noise robustness (Gaussian noise of increasing strength); missing-sensor simulation with "
  "different imputation strategies; class-imbalance handling (class weighting, resampling); and an efficiency "
  "comparison (inference time versus macro-F1).")

h1("Results")
p("Table 6 compares the two untuned models. Random Forest reaches a test macro-F1 of **0.906** and Logistic "
  "Regression **0.995**; on validation they reach 0.429 and 0.582. Over the same three classes (0, 2, 3), the Random "
  "Forest test score is 0.884, so its drop between days is not explained by the missing class. Random Forest training "
  "took 0.46 s and inference about 0.01 ms per sample.")
table("Results of the two untuned models (Random Forest: seed 42)",
      ["Evaluation", "RF F1", "RF Acc.", "LR F1", "LR Acc."],
      [["Train (22, 24–26 Dec 2017)", "1.000", "1.000", "0.978", "0.995"],
       ["Validation (10–11 Jan 2018), classes 0/2/3", "0.429", "0.868", "0.582", "0.890"],
       ["Test (23 Dec 2017), all classes", "0.906", "0.945", "0.995", "0.998"],
       ["Random 80/20 split (reference)", "0.990", "0.997", "–", "–"]],
      align="lrrrr", bold_rows=[2], widths=[7.6, 1.9, 2.1, 1.9, 2.1])
p("The Random Forest score depends on the seed: over ten seeds the test macro-F1 is 0.903 on average (0.819–0.978) "
  "and the validation macro-F1 is 0.408 (0.345–0.515). Logistic Regression scores higher on both splits, but with "
  "one occupied day in each this is not enough to conclude that it is the better model in general.")

h2("Random Forest on the Test Day")
fig("rf_confusion_matrix.png", "Random Forest confusion matrix on the test day (23 Dec 2017): counts (left) and "
    "row-normalised (right).", 0.95)
p("The weakest class is 2 occupants: 111 of 398 samples (28%) are predicted as an empty room, and 26 as three "
  "people (Figure 4). Classes 0, 1 and 3 are recognised with F1 at or above 0.90 (Table 7).")
table("Random Forest classification report on the test day",
      ["", "Precision", "Recall", "F1-Score", "Support"],
      [["0 occupants", "0.94", "1.00", "0.97", "1997"],
       ["1 occupant", "0.99", "0.96", "0.97", "254"],
       ["2 occupants", "0.97", "0.65", "0.78", "398"],
       ["3 occupants", "0.83", "0.98", "0.90", "130"],
       ["Accuracy", "", "", "0.94", "2779"],
       ["Macro Avg", "0.93", "0.90", "0.91", "2779"],
       ["Weighted Avg", "0.95", "0.94", "0.94", "2779"]], align="lrrrr", bold_rows=[4, 5, 6], midrule_before=4, widths=[3.6, 2.4, 2.4, 2.4, 2.4])

h2("Feature Importance")
p("The model relies mostly on light: S2_Light (0.208) and S1_Light (0.205) together account for 41% of the total "
  "Gini importance, followed by S5_CO2_Slope (0.115), S3_Light (0.094) and S5_CO2 (0.077) (Figure 5). The two "
  "PIR motion sensors have very low Gini importance (0.002 and 0.001). Gini importance is affected by correlated "
  "features and describes the training data, not what is useful on another day, so we also ran an ablation.")
fig("rf_feature_importance.png", "Gini feature importance of the Random Forest baseline.", 0.6)

h2("Initial Sensor Ablation")
table("Sensor ablation: validation macro-F1 (classes 0/2/3). RF is the mean over seeds 0–4 with the range.",
      ["Sensors", "RF mean", "RF range", "LR"],
      [["All", "0.396", "0.345–0.455", "0.582"],
       ["Without temperature", "0.361", "0.349–0.403", "0.548"],
       ["Without light", "0.408", "0.396–0.429", "0.473"],
       ["Without sound", "0.401", "0.332–0.481", "0.575"],
       ["Without CO2", "0.525", "0.450–0.544", "0.620"],
       ["Without PIR", "0.460", "0.392–0.531", "0.572"],
       ["Only temperature", "0.307", "0.307–0.307", "0.307"],
       ["Only light", "0.546", "0.544–0.548", "0.548"],
       ["Only sound", "0.585", "0.573–0.593", "0.559"],
       ["Only CO2", "0.473", "0.471–0.475", "0.394"],
       ["Only PIR", "0.617", "0.617–0.617", "0.553"]],
      align="lrrr", midrule_before=1, bold_rows=[0], widths=[5, 2.4, 3.4, 2.4])
p("Table 8 gives the first ablation results. Removing the CO2 features raises the validation score of both models, "
  "and PIR, sound, light or CO2 alone each beat the full Random Forest. Removing light does not clearly "
  "change Random Forest (0.408, within the seed range of the full model) and lowers Logistic Regression to 0.473. "
  "More sensors therefore do not automatically transfer better to a new day. These are results on one occupied "
  "validation day without class 1, so we treat them as indications and make no sensor selection yet.")

h2("Why Validation Is Much Lower: A Shift Between Days")
p("There are two main error groups on 10 January (Random Forest, seed 42). First, 184 of 201 three-person "
  "samples are predicted as an empty room. All 184 have S1_Light of at most 10 lux, while three-person training "
  "samples have a mean of 153 lux. Nearly all were recorded between 15:00 and 16:59, when the room was dark although "
  "people were present; in 77% of them at least one PIR sensor was active, compared with 0.1% of the empty "
  "validation samples. Mean CO2 in the first of these hours was 386 ppm, not above the overall empty-room mean "
  "(404 ppm), and rose to 614 ppm in the next hour. Logistic Regression also predicts 184 three-person samples as "
  "empty.")
p("Second, 77 of 93 two-person samples are predicted as three people. These were recorded between 17:00 and 17:59 "
  "under normal light (about 145 lux on S1), so low light cannot explain them. Low light is consistent with the "
  "first group, but the ablation shows that simply removing light does not fix Random Forest. The validation "
  "drop is therefore not caused by light alone. Why the room was dark is not known from the data.")

h2("Split Verification and the Preliminary 74%")
p("**No shared days.** Train, validation and test come from different calendar days, with no day in common. Train "
  "and test are adjacent in time at midnight (smallest gap 1 min 1 s), so we repeated the Random Forest without "
  "24 December (test macro-F1 0.902) and without the hour around the test day (0.912). Both are close to 0.906, so "
  "we see no sign that the boundary inflates the score.")
p("**The 0.99.** For Random Forest, 0.990 is the random 80/20 split reference; its day-based test result is 0.906. "
  "Near-duplicate readings 30 s apart fall on both sides of a random split; training size and day composition also "
  "differ, so the gap cannot be attributed to leakage alone. Logistic Regression does reach 0.995 on the day-based "
  "test split, but only 0.582 on validation.")
p("**The 74%.** The preliminary score in our proposal was the mean of a leave-one-day-out evaluation over the three "
  "occupied days. Repeating that setup gives 0.738 (Table 9). Our fixed test score is measured on one day "
  "only, 23 December, whereas the 74% also includes 10 January, the hardest day. The training days also differ, so "
  "the numbers are not directly comparable.")
table("Leave-one-day-out macro-F1 over the classes present on the held-out day (diagnostic only)",
      ["Held-out day", "RF, 300 trees, seed 0", "RF, 100 trees, seed 42", "LR"],
      [["22 Dec 2017", "0.836", "0.855", "0.877"],
       ["23 Dec 2017", "0.856", "0.846", "0.957"],
       ["10 Jan 2018", "0.522", "0.495", "0.522"],
       ["Mean", "0.738", "0.732", "0.785"]],
      align="lrrr", bold_rows=[3], midrule_before=3, widths=[3.4, 4.6, 4.8, 2])
p("The fixed test score comes from a single, comparatively easy day and should not be read as general robustness. "
  "We therefore report validation, test and leave-one-day-out results together.")

h1("Division of Work Among Teammates")
p("We divided the workload as follows:")
ul("**Batıkan Bora Özüer**: [to be filled]",
   "**Turan Emre Adıgüzel**: [to be filled]",
   "**Ali Osman Karahasanoğlu**: [to be filled]",
   "**Merve Topuz**: [to be filled]",
   "**Öykü Kurt**: [to be filled]")

REFS = [
    "A. P. Singh, V. Jain, S. Chaudhari, F. A. Kraemer, S. Werner and V. Garg, \"Machine Learning-Based Occupancy "
    "Estimation Using Multivariate Sensor Nodes,\" in *2018 IEEE Globecom Workshops (GC Wkshps)*, Abu Dhabi, 2018.",
    "A. P. Singh and S. Chaudhari, *Room Occupancy Estimation* [Dataset], UCI Machine Learning Repository, 2018. "
    "DOI: 10.24432/C5P605. Available: `https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation`.",
    "L. Breiman, \"Random Forests,\" *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.",
    "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" *Journal of Machine Learning Research*, "
    "vol. 12, pp. 2825–2830, 2011.",
    "J. D. Hunter, \"Matplotlib: A 2D Graphics Environment,\" *Computing in Science & Engineering*, vol. 9, no. 3, "
    "pp. 90–95, 2007.",
    "Project repository, *CS464-Room-Occupancy*, GitHub. Available: "
    "`https://github.com/batikanborao-cmd/CS464-Room-Occupancy`.",
]


# ---------------------------------------------------------------- LaTeX output
def tex_escape(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}
    s = "".join(rep.get(ch, ch) for ch in s)
    s = s.replace("p\\_k²", "$p_k^2$")
    s = s.replace("°C", r"\textdegree{}C").replace("Σ", r"$\sum$").replace("²", r"$^2$").replace("−", r"$-$")
    s = s.replace("p\\_k", r"$p_k$").replace("–", "--").replace("CO2", r"CO\textsubscript{2}")
    return s


def tex_inline(s):
    out, pos = [], 0
    for m in re.finditer(r"`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*", s):
        out.append(tex_escape(s[pos:m.start()]))
        if m.group(1) is not None:
            code = m.group(1)
            out.append(r"\url{%s}" % code if code.startswith("http") else r"\texttt{%s}" % tex_escape(code))
        elif m.group(2) is not None:
            out.append(r"\textbf{%s}" % tex_escape(m.group(2)))
        else:
            out.append(r"\textit{%s}" % tex_escape(m.group(3)))
        pos = m.end()
    out.append(tex_escape(s[pos:]))
    return "".join(out).replace('"', "''")


def build_tex():
    L = [r"\documentclass[12pt,a4paper]{article}",
         r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}", r"\usepackage{textcomp}",
         r"\usepackage{graphicx}", r"\usepackage{booktabs}", r"\usepackage{tabularx}", r"\usepackage{float}",
         r"\usepackage[margin=1in]{geometry}", r"\usepackage{url}", r"\usepackage{hyperref}",
         r"\hypersetup{hidelinks}", r"\graphicspath{{figures/}}", "",
         r"\title{" + r" \\ ".join(TITLE) + "}",
         r"\author{" + r" \\ ".join(f"{n} {i}" for n, i in AUTHORS) + "}",
         r"\date{" + DATE + "}", "", r"\begin{document}", r"\maketitle", r"\thispagestyle{empty}",
         r"\begin{center}\includegraphics[width=0.6\textwidth]{bilkent_logo.png}\end{center}",
         r"\newpage", r"\setcounter{page}{1}", r"\tableofcontents", r"\newpage", ""]
    for item in C:
        kind = item[0]
        if kind == "h1":
            L += [r"\section{%s}" % tex_inline(item[1])]
        elif kind == "h2":
            L += [r"\subsection{%s}" % tex_inline(item[1])]
        elif kind == "p":
            L += [tex_inline(item[1]), ""]
        elif kind in ("ul", "ol"):
            env = "itemize" if kind == "ul" else "enumerate"
            L += [r"\begin{%s}" % env] + [r"  \item " + tex_inline(x) for x in item[1]] + [r"\end{%s}" % env, ""]
        elif kind == "table":
            _, cap, head, rows, kw = item
            align = kw.get("align", "l" * len(head))
            spec = align.replace("X", "X")
            tabenv = "tabularx" if "X" in align else "tabular"
            widtharg = r"{\textwidth}" if "X" in align else ""
            bold = set(kw.get("bold_rows", []))
            L += [r"\begin{table}[H]", r"\centering", r"\begin{%s}%s{%s}" % (tabenv, widtharg, spec), r"\toprule",
                  " & ".join(r"\textbf{%s}" % tex_inline(h) for h in head) + r" \\", r"\midrule"]
            for r_i, row in enumerate(rows):
                if kw.get("midrule_before") == r_i:
                    L.append(r"\midrule")
                cells = [tex_inline(c) for c in row]
                if r_i in bold:
                    cells = [r"\textbf{%s}" % c if c else c for c in cells]
                L.append(" & ".join(cells) + r" \\")
            L += [r"\bottomrule", r"\end{%s}" % tabenv, r"\caption{%s}" % tex_inline(cap), r"\end{table}", ""]
        elif kind == "fig":
            _, f, cap, w = item
            L += [r"\begin{figure}[H]", r"\centering", r"\includegraphics[width=%.2f\textwidth]{%s}" % (w, f),
                  r"\caption{%s}" % tex_inline(cap), r"\end{figure}", ""]
    L += [r"\begin{thebibliography}{9}"]
    L += [r"\bibitem{r%d} %s" % (i + 1, tex_inline(r)) for i, r in enumerate(REFS)]
    L += [r"\end{thebibliography}", r"\end{document}", ""]
    (HERE / "main.tex").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- PDF output
FONT_DIR = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Serif", str(FONT_DIR / "times.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Bold", str(FONT_DIR / "timesbd.ttf")))
pdfmetrics.registerFont(TTFont("Serif-Italic", str(FONT_DIR / "timesi.ttf")))
pdfmetrics.registerFont(TTFont("Serif-BoldItalic", str(FONT_DIR / "timesbi.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONT_DIR / "consola.ttf")))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                              boldItalic="Serif-BoldItalic")

BODY = ParagraphStyle("body", fontName="Serif", fontSize=12, leading=15, alignment=TA_JUSTIFY, spaceAfter=4)
BODY_IND = ParagraphStyle("bodyind", parent=BODY, firstLineIndent=18)
H1 = ParagraphStyle("h1", fontName="Serif-Bold", fontSize=17, leading=21, spaceBefore=16, spaceAfter=8)
H2 = ParagraphStyle("h2", fontName="Serif-Bold", fontSize=14, leading=18, spaceBefore=12, spaceAfter=6)
CAP = ParagraphStyle("cap", parent=BODY, alignment=TA_CENTER, spaceBefore=4, spaceAfter=12)
CELL = ParagraphStyle("cell", fontName="Serif", fontSize=11, leading=13)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="Serif-Bold")
REF = ParagraphStyle("ref", parent=BODY, fontSize=12, leftIndent=26, firstLineIndent=-26, alignment=0, spaceAfter=6)


def rl_inline(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"`([^`]+)`", r'<font name="Mono" size="11">\1</font>', s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
    s = s.replace("CO2", "CO<sub>2</sub>").replace("p_k²", "p<sub>k</sub><super>2</super>")
    s = s.replace("p_k", "p<sub>k</sub>")
    return s


class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=2.6 * cm, rightMargin=2.6 * cm, topMargin=2.5 * cm,
                         bottomMargin=2.5 * cm, title="CS464 Progress Report - Group 20",
                         author="CS464 Group 20")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=self._footer)])

    @staticmethod
    def _footer(canvas, doc):
        n = canvas.getPageNumber() - 1
        if n >= 1:
            canvas.setFont("Serif", 12)
            canvas.drawCentredString(A4[0] / 2, 1.5 * cm, str(n))

    def afterFlowable(self, f):
        for g in (f._content if isinstance(f, KeepTogether) else [f]):
            if isinstance(g, Paragraph) and getattr(g, "_toc", None) is not None:
                level, text = g._toc
                key = f"h{id(g)}"
                self.canv.bookmarkPage(key)
                self.notify("TOCEntry", (level, text, self.page - 1, key))


def build_pdf():
    out = HERE / "CS464_Progress_Report_Group20.pdf"
    doc = Doc(out)
    s = []
    # title page
    s.append(Spacer(1, 2.2 * cm))
    for t in TITLE:
        s.append(Paragraph(t, ParagraphStyle("t", fontName="Serif", fontSize=20, leading=25, alignment=TA_CENTER)))
    s.append(Spacer(1, 14))
    for n, i in AUTHORS:
        s.append(Paragraph(f"{n} {i}", ParagraphStyle("a", fontName="Serif", fontSize=12, leading=15,
                                                      alignment=TA_CENTER)))
    s.append(Spacer(1, 10))
    s.append(Paragraph(DATE, ParagraphStyle("d", fontName="Serif", fontSize=12, alignment=TA_CENTER)))
    s.append(Spacer(1, 1.2 * cm))
    s.append(Image(str(FIG / "bilkent_logo.png"), width=11 * cm, height=11 * cm))
    s.append(PageBreak())
    # contents
    s.append(Paragraph("Contents", ParagraphStyle("ct", fontName="Serif-Bold", fontSize=20, leading=24,
                                                  spaceAfter=14)))
    toc = TableOfContents(dotsMinLevel=1)
    toc.levelStyles = [
        ParagraphStyle("t0", fontName="Serif-Bold", fontSize=12, leading=15, leftIndent=18, firstLineIndent=-18,
                       spaceBefore=8),
        ParagraphStyle("t1", fontName="Serif", fontSize=12, leading=15, leftIndent=46, firstLineIndent=-28),
    ]
    s.append(toc)
    s.append(PageBreak())

    sec = sub = tab = fg = 0
    after_heading = True
    pending = []
    for item in C:
        kind = item[0]
        start = len(s)
        if kind in ("h1", "h2"):
            if kind == "h1":
                sec, sub = sec + 1, 0
                num, style, lvl = f"{sec}", H1, 0
            else:
                sub += 1
                num, style, lvl = f"{sec}.{sub}", H2, 1
            text = rl_inline(item[1])
            para = Paragraph(f"{num}&nbsp;&nbsp;&nbsp;&nbsp;{text}", style)
            para._toc = (lvl, f"{num}&nbsp;&nbsp;&nbsp;{text}")
            pending.append(para)
            after_heading = True
            continue
        elif kind == "p":
            para = Paragraph(rl_inline(item[1]), BODY if after_heading else BODY_IND)
            after_heading = False
            if item[1].rstrip().endswith(":"):
                pending.append(para)
                continue
            s.append(para)
        elif kind in ("ul", "ol"):
            items = [ListItem(Paragraph(rl_inline(x), BODY), leftIndent=24) for x in item[1]]
            s.append(ListFlowable(items, bulletType="bullet" if kind == "ul" else "1",
                                  start="•" if kind == "ul" else None, bulletFontName="Serif", bulletFontSize=12,
                                  leftIndent=24, bulletDedent=14, spaceBefore=2, spaceAfter=6))
            after_heading = False
        elif kind == "table":
            _, cap, head, rows, kw = item
            tab += 1
            align = kw.get("align", "l" * len(head))
            bold = set(kw.get("bold_rows", []))
            data = [[Paragraph(f"<b>{rl_inline(h)}</b>", CELL) for h in head]]
            for r_i, row in enumerate(rows):
                st = CELL_B if r_i in bold else CELL
                data.append([Paragraph(rl_inline(c), st) for c in row])
            if kw.get("widths"):
                widths = [w * cm for w in kw["widths"]]
            elif "X" in align:
                fixed = 3.2 * cm
                widths = [fixed if a != "X" else None for a in align]
                rest = doc.width - fixed * align.count("l")
                widths = [w if w else rest for w in widths]
            else:
                widths = None
            t = Table(data, colWidths=widths, hAlign="CENTER")
            ts = [("LINEABOVE", (0, 0), (-1, 0), 1.1, "black"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, "black"),
                  ("LINEBELOW", (0, -1), (-1, -1), 1.1, "black"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                  ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                  ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
            if kw.get("midrule_before") is not None:
                ts.append(("LINEABOVE", (0, kw["midrule_before"] + 1), (-1, kw["midrule_before"] + 1), 0.6, "black"))
            for c_i, a in enumerate(align):
                if a == "r":
                    for r_i in range(len(data)):
                        data[r_i][c_i].style = ParagraphStyle("r", parent=data[r_i][c_i].style, alignment=2)
                elif a == "c":
                    for r_i in range(len(data)):
                        data[r_i][c_i].style = ParagraphStyle("c", parent=data[r_i][c_i].style, alignment=1)
            t.setStyle(TableStyle(ts))
            s.append(KeepTogether([Spacer(1, 6), t, Paragraph(f"Table {tab}: {rl_inline(cap)}", CAP)]))
            after_heading = False
        elif kind == "fig":
            _, f, cap, w = item
            fg += 1
            path = FIG / f
            iw, ih = ImageReader(str(path)).getSize()
            width = doc.width * w
            height = width * ih / iw
            if height > doc.height * 0.62:
                height = doc.height * 0.62
                width = height * iw / ih
            s.append(KeepTogether([Spacer(1, 6), Image(str(path), width=width, height=height),
                                   Paragraph(f"Figure {fg}: {rl_inline(cap)}", CAP)]))
            after_heading = False
        if pending and len(s) > start:
            first = s.pop(start)
            s.insert(start, KeepTogether(pending + (first._content if isinstance(first, KeepTogether) else [first])))
            pending = []

    s.append(PageBreak())
    refs_h = Paragraph("References", H1)
    refs_h._toc = (0, "References")
    s.append(refs_h)
    for i, r in enumerate(REFS):
        s.append(Paragraph(f"[{i + 1}]&nbsp;&nbsp;{rl_inline(r)}", REF))
    doc.multiBuild(s)
    return out


# ---------------------------------------------------------------- Word output
def build_docx():
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    out = HERE / "CS464_Progress_Report_Group20.docx"
    d = Document()
    sec0 = d.sections[0]
    sec0.page_height, sec0.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin"):
        setattr(sec0, side, Cm(2.6))
    sec0.top_margin = sec0.bottom_margin = Cm(2.5)
    sec0.different_first_page_header_footer = True

    normal = d.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 17), ("Heading 2", 14)):
        st = d.styles[name]
        st.font.name, st.font.size, st.font.bold = "Times New Roman", Pt(size), True
        st.font.color.rgb = None
        st.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
        rf = st.element.rPr.rFonts
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        rf.set(qn("w:ascii"), "Times New Roman")
        rf.set(qn("w:hAnsi"), "Times New Roman")
        st.paragraph_format.space_before = Pt(16 if size == 17 else 12)
        st.paragraph_format.space_after = Pt(8 if size == 17 else 6)
        st.paragraph_format.keep_with_next = True

    def add_runs(par, text, size=None, bold=False):
        for m in re.finditer(r"`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*|([^`*]+|\*)", text):
            code, b, i, plain = m.groups()
            t = code or b or i or plain
            parts = re.split(r"(CO2|p_k²|p_k)", t)
            for part in parts:
                if not part:
                    continue
                if part == "CO2":
                    r = par.add_run("CO"); r2 = par.add_run("2"); r2.font.subscript = True
                    runs = [r, r2]
                elif part in ("p_k²", "p_k"):
                    r = par.add_run("p"); r2 = par.add_run("k"); r2.font.subscript = True
                    runs = [r, r2]
                    if part == "p_k²":
                        r3 = par.add_run("2"); r3.font.superscript = True; runs.append(r3)
                else:
                    runs = [par.add_run(part)]
                for r in runs:
                    r.bold = bool(b) or bold
                    r.italic = bool(i)
                    if code:
                        r.font.name = "Consolas"; r.font.size = Pt(11)
                    elif size:
                        r.font.size = Pt(size)

    def caption(text):
        c = d.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_after = Pt(12)
        add_runs(c, text)

    def border(cell, edge, sz):
        tcPr = cell._tc.get_or_add_tcPr()
        b = tcPr.find(qn("w:tcBorders"))
        if b is None:
            b = OxmlElement("w:tcBorders"); tcPr.append(b)
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "000000")
        b.append(e)

    def field(par, instr):
        r = par.add_run()
        f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
        f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
        t = OxmlElement("w:t"); t.text = "Right-click and choose Update Field to show the contents."
        f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
        for el in (f1, it, f2, t, f3):
            r._r.append(el)

    # title page
    for _ in range(4):
        d.add_paragraph()
    for t in TITLE:
        p_ = d.add_paragraph(); p_.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_.paragraph_format.space_after = Pt(2)
        add_runs(p_, t, size=20)
    d.add_paragraph()
    for n, i in AUTHORS:
        p_ = d.add_paragraph(f"{n} {i}"); p_.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_.paragraph_format.space_after = Pt(0)
    p_ = d.add_paragraph(); p_.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_.paragraph_format.space_before = Pt(10)
    p_.add_run(DATE)
    p_ = d.add_paragraph(); p_.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_.paragraph_format.space_before = Pt(24)
    p_.add_run().add_picture(str(FIG / "bilkent_logo.png"), width=Cm(10.5))

    # contents (new section so page numbering starts at 1)
    sec = d.add_section(WD_SECTION.NEW_PAGE)
    sec.different_first_page_header_footer = False
    pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1")
    cols = sec._sectPr.find(qn("w:cols"))
    if cols is not None:
        cols.addprevious(pg)
    else:
        sec._sectPr.append(pg)
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sec.footer.is_linked_to_previous = False
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run()
    for kind, txt in (("begin", None), ("instr", "PAGE"), ("end", None)):
        if kind == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        r._r.append(el)
    ct = d.add_paragraph(); add_runs(ct, "**Contents**", size=20)
    field(d.add_paragraph(), r'TOC \o "1-2" \h \z \u')
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    sec_n = sub = tab = fg = 0
    after_heading = True
    for item in C:
        kind = item[0]
        if kind == "h1":
            sec_n, sub = sec_n + 1, 0
            h = d.add_heading(level=1); add_runs(h, f"{sec_n}   {item[1]}")
            after_heading = True
        elif kind == "h2":
            sub += 1
            h = d.add_heading(level=2); add_runs(h, f"{sec_n}.{sub}   {item[1]}")
            after_heading = True
        elif kind == "p":
            par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if not after_heading:
                par.paragraph_format.first_line_indent = Cm(0.6)
            if item[1].rstrip().endswith(":"):
                par.paragraph_format.keep_with_next = True
            add_runs(par, item[1])
            after_heading = False
        elif kind in ("ul", "ol"):
            for x in item[1]:
                par = d.add_paragraph(style="List Bullet" if kind == "ul" else "List Number")
                par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_runs(par, x)
            after_heading = False
        elif kind == "table":
            _, cap, head, rows, kw = item
            tab += 1
            align = kw.get("align", "l" * len(head))
            bold = set(kw.get("bold_rows", []))
            t = d.add_table(rows=1 + len(rows), cols=len(head))
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            widths = kw.get("widths")
            allrows = [head] + rows
            for r_i, row in enumerate(allrows):
                for c_i, val in enumerate(row):
                    cell = t.cell(r_i, c_i)
                    if widths:
                        cell.width = Cm(widths[c_i])
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_after = Pt(1)
                    par.alignment = {"r": WD_ALIGN_PARAGRAPH.RIGHT, "c": WD_ALIGN_PARAGRAPH.CENTER}.get(
                        align[c_i], WD_ALIGN_PARAGRAPH.LEFT)
                    add_runs(par, val, size=11, bold=(r_i == 0 or (r_i - 1) in bold))
                    if r_i == 0:
                        border(cell, "top", 12); border(cell, "bottom", 6)
                    if r_i == len(allrows) - 1:
                        border(cell, "bottom", 12)
                    if kw.get("midrule_before") is not None and r_i - 1 == kw["midrule_before"]:
                        border(cell, "top", 6)
                    if r_i < len(allrows) - 1:
                        par.paragraph_format.keep_with_next = True
            caption(f"Table {tab}: {cap}")
            after_heading = False
        elif kind == "fig":
            _, f, cap, w = item
            fg += 1
            par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.keep_with_next = True
            iw, ih = ImageReader(str(FIG / f)).getSize()
            width_cm = 15.8 * w
            if width_cm * ih / iw > 15.5:
                width_cm = 15.5 * iw / ih
            par.add_run().add_picture(str(FIG / f), width=Cm(width_cm))
            caption(f"Figure {fg}: {cap}")
            after_heading = False

    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    h = d.add_heading(level=1); add_runs(h, "References")
    for i, ref in enumerate(REFS):
        par = d.add_paragraph()
        par.paragraph_format.left_indent = Cm(0.9)
        par.paragraph_format.first_line_indent = Cm(-0.9)
        add_runs(par, f"[{i + 1}]  {ref}")

    # ask Word to refresh the contents field when the file is opened
    st_el = d.settings.element
    zoom = st_el.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
    after = ["hdrShapeDefaults", "footnotePr", "endnotePr", "compat", "docVars", "rsids", "mathPr",
             "attachedSchema", "themeFontLang", "clrSchemeMapping", "doNotIncludeSubdocsInStats",
             "doNotAutoCompressPictures", "forceUpgrade", "captions", "readModeInkLockDown", "smartTagType",
             "schemaLibrary", "shapeDefaults", "doNotEmbedSmartTags", "decimalSymbol", "listSeparator"]
    anchor = next((c for c in st_el if c.tag.split("}")[1] in after), None)
    if anchor is not None:
        anchor.addprevious(upd)
    else:
        st_el.append(upd)
    d.save(str(out))
    return out


if __name__ == "__main__":
    build_tex()
    print("wrote", build_pdf())
    print("wrote", build_docx())
