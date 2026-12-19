"""Speaking script for the final presentation: five speakers, about two minutes each (9-10 minutes in total)."""
import re
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

WPM = 130  # a calm speaking pace

SCRIPT = [
    ("1", "Turan Emre Adıgüzel", "Slaytlar 1, 2, 3 ve 15", [
        ("1 · Title", "Good morning. We are Group 20, and our project is Robust Room Occupancy Estimation."),
        ("2 · Problem and Goal",
         "We want to estimate how many people are in a room, from zero to three, without cameras. Instead, we use "
         "sixteen sensor features: temperature, light, sound, CO2 and motion. This lets us count people without "
         "recording images. The question we cared about was simple: does a model trained on some days still work on "
         "a new day, and what happens when the sensors are noisy or missing? We compared four models: Logistic "
         "Regression, Random Forest, XGBoost and a small neural network, an MLP."),
        ("3 · Dataset",
         "We used the UCI Room Occupancy Estimation dataset: about ten thousand readings, one every thirty seconds, "
         "over seven days. Eighty-one percent of the readings come from an empty room, so accuracy alone would be "
         "misleading, and macro-F1 is our main metric. People are present on only three days: the twenty-second and "
         "twenty-third of December, and the tenth of January. With only three occupied days, splitting the data needed care. Ali will explain how we did it."),
        ("15 · Conclusions (at the end)",
         "So, can we estimate occupancy on a new day? On a day that looks like the training days, Logistic "
         "Regression reaches 0.997. On a new day with different light, all models fall to between 0.45 and 0.63. The "
         "simplest model generalised best. One validation day is not "
         "enough to trust tuning, and losing the light sensors hurts the most. In the future, more recorded days and "
         "features that do not depend on light could make the system more robust. Thank you, we are happy to take "
         "your questions."),
    ]),
    ("2", "Ali Osman Karahasanoğlu", "Slaytlar 4 ve 5", [
        ("4 · Day-Based Split",
         "Readings are only thirty seconds apart, so neighbouring readings are almost identical. With a random "
         "split, nearly the same moment ends up in both training and test data, and Random Forest reached 0.990, "
         "which is far too optimistic. So we split the data by calendar day, and we used the same split for all main "
         "experiments. Four December days are for training, the tenth and eleventh of January for "
         "validation, and the twenty-third of December is the test day. Each split gets exactly one occupied day. "
         "The one-person class occurs only in December, so on validation we compute macro-F1 over zero, two and "
         "three people."),
        ("5 · Evaluation Protocol",
         "Macro-F1 is the average of the per-class F1 scores, so the rare classes count as much as the empty room. "
         "Every choice, such as hyperparameters, class weighting and sensor subsets, was made on the validation "
         "days only. The selected models were then scored on the test day, and we used the same test day again to "
         "measure robustness, but never to choose a model. For models with randomness, the final comparison "
         "averages five seeds. We also held out each occupied day in turn, only as a diagnostic. Next, Batıkan presents the "
         "four models."),
    ]),
    ("3", "Batıkan Bora Özüer", "Slaytlar 6 ve 7", [
        ("6 · Models",
         "We compared a linear model, two tree ensembles and a neural network. Logistic Regression is linear. It "
         "computes one score per class from the standardised sensor values and turns these scores into "
         "probabilities with softmax. The parameter C controls regularisation: a small C keeps the model simple. "
         "Random Forest trains many deep decision trees, each on a bootstrap sample and with a random subset of "
         "features at each split, and averages their class probabilities. XGBoost also uses trees, but builds them "
         "in rounds, one tree per class in each round, and each round corrects the errors of the previous ones. The MLP is a small neural network "
         "with ReLU units, trained with Adam and early stopping."),
        ("7 · Hyperparameter Tuning",
         "For each model we ran a grid search. Every configuration was trained on the training days and scored on "
         "the validation days, averaged over three seeds. For Logistic Regression, C equal to ten gave the best "
         "score, so weaker regularisation. Our best Random Forest used one hundred trees, no depth limit and balanced "
         "class weights. For XGBoost, one hundred boosting rounds of depth six with a small learning rate worked best, "
         "also with balanced weights. The best MLP had one hidden layer of sixteen units, with alpha 0.01. Compared with the default settings, tuning "
         "raised the validation score of every model. Merve will explain what happened on the test day."),
    ]),
    ("4", "Merve Topuz", "Slaytlar 8, 9 ve 10", [
        ("8 · Main Result",
         "The light bars are validation and the dark bars are test. Logistic Regression is the best model on both: "
         "0.627 on validation and 0.997 on test, with only four mistakes on the test day. Every model scores much "
         "higher on the test day than on validation. And tuning actually lowered the test score of Random Forest, "
         "XGBoost and the MLP. With only one occupied validation day, the selection adapts to that particular day."),
        ("9 · Why Is Validation So Hard?",
         "On the tenth of January, between three and five in the afternoon, three people were in the room, but the "
         "light was at most ten lux. The models learned that low light means an empty room, so Logistic Regression, "
         "Random Forest and XGBoost predict almost all of these samples as empty. Logistic Regression scores higher "
         "mainly because it gets most two-person samples right, 84 of 93."),
        ("10 · Class Imbalance",
         "Since most readings come from an empty room, we also tried class weights and random oversampling. Class "
         "weights improved the tree models on validation, but lowered their test scores. Oversampling, which adds copies of the rare "
         "samples, helped the trees but made Logistic Regression and the MLP worse on validation. These methods mostly move errors between two and three "
         "people. They cannot fix the dark room, because that is a change in the input, not a lack of rare samples. "
         "Öykü continues with the robustness experiments."),
    ]),
    ("5", "Öykü Kurt", "Slaytlar 11, 12, 13 ve 14", [
        ("11 · Sensor Ablation",
         "In the sensor ablation, we retrained each model with one sensor type removed, or with only one type, and "
         "scored it on validation. Logistic Regression depends most on light: without it, its score drops from 0.627 "
         "to 0.471. Both tree models improve without CO2, and with only sound or only motion they even beat the full "
         "model. No subset helped every model, so we kept all sensors."),
        ("12 · Noise Robustness",
         "Next, we added Gaussian noise to the readings. On the test day, the scores mostly fall as the noise grows. "
         "Logistic Regression stays highest for small noise, and the MLP for very strong noise. On validation, noise "
         "helps Random Forest and the MLP. One possible reason is that it blurs the misleading low light values."),
        ("13 · Missing Sensors",
         "We also removed one sensor group and handled it in three ways: filling it with the training mean, "
         "estimating it from the other sensors with k-nearest neighbours, or retraining without it. Missing light "
         "is the worst case. With the mean, Logistic Regression and the tree models fall to about 0.25, while the "
         "MLP keeps 0.59. k-nearest neighbours brings all models back to about 0.70, better than retraining."),
        ("14 · Leave-One-Day-Out and Efficiency",
         "Finally, we held out each occupied day in turn. Logistic Regression has the highest average, 0.806, and the "
         "tenth of January is the hardest day for every model. Logistic Regression is also the fastest and smallest model, while Random Forest "
         "is many times slower and much larger. Turan will now conclude."),
    ]),
]


def words(t):
    # spoken length: "0.997" is read as "zero point nine nine seven" (5 words)
    n = 0
    for w in t.split():
        m = re.fullmatch(r"[^0-9]*(\d+)\.(\d+)[^0-9]*", w)
        n += 2 + len(m.group(2)) if m else 1
    return n


def main():
    F = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("A", str(F / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("A-B", str(F / "arialbd.ttf")))
    pdfmetrics.registerFontFamily("A", normal="A", bold="A-B", italic="A", boldItalic="A-B")
    H = ParagraphStyle("h", fontName="A-B", fontSize=16, leading=20, textColor=HexColor("#1F3A5F"), spaceAfter=2)
    SUB = ParagraphStyle("s", fontName="A", fontSize=10.5, leading=14, textColor=HexColor("#555555"), spaceAfter=10)
    SL = ParagraphStyle("sl", fontName="A-B", fontSize=11.5, leading=15, textColor=HexColor("#C44E52"), spaceBefore=8)
    BODY = ParagraphStyle("b", fontName="A", fontSize=13, leading=19)
    out = Path(__file__).resolve().parent / "20_Konusma_Metni.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.6 * cm, title="CS464 Grup 20 - Konuşma Metni")
    total = sum(words(t) for *_, parts in SCRIPT for _, t in parts)
    s = [Paragraph("CS464 Final Sunumu – Konuşma Metni (Grup 20)", H),
         Paragraph(f"Toplam {total} sesli kelime (ondalık sayılar okunduğu gibi sayıldı) ≈ {total / WPM:.1f} dakika (dakikada {WPM} kelimeyle, sakin bir hızla). "
                   "Herkes yaklaşık 2 dakika konuşuyor. Slayt geçişlerine 20–30 saniye pay kalıyor. "
                   "Sunumda kopya kağıdı yasak, bu metin ezber için.", SUB)]
    for num, name, slides, parts in SCRIPT:
        w = sum(words(t) for _, t in parts)
        s.append(Spacer(1, 6))
        s.append(Paragraph(f"{num}. {name}", H))
        s.append(Paragraph(f"{slides} · {w} kelime ≈ {w / WPM * 60:.0f} saniye", SUB))
        for slide, t in parts:
            s.append(Paragraph(f"Slayt {slide}", SL))
            s.append(Paragraph(t.replace("CO2", "CO<sub>2</sub>"), BODY))
        if num != "5":
            s.append(PageBreak())
    doc.build(s)
    print(out)
    for num, name, slides, parts in SCRIPT:
        w = sum(words(t) for _, t in parts)
        print(f"{name}: {w} words, {w / WPM * 60:.0f} s")
    print("total", total, "words", round(total / WPM, 1), "min")


if __name__ == "__main__":
    main()
