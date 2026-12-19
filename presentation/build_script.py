"""Speaking script for the final presentation: five speakers, about two minutes each (9-10 minutes in total)."""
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
         "Our goal is to estimate how many people are in a room, from zero to three, without using cameras. Instead, "
         "we use sixteen simple sensors: temperature, light, sound, CO2 and motion, which also protects privacy. But a model is only useful if it also "
         "works on a new day. So our main question is: does a model trained on some days still work on a new day, "
         "and what happens when the sensors are noisy or missing? We compared four models: Logistic Regression, "
         "Random Forest, XGBoost and a small neural network, an MLP."),
        ("3 · Dataset",
         "We used the UCI Room Occupancy Estimation dataset. It has about ten thousand readings, taken every thirty "
         "seconds over seven days. Eighty-one percent of them come from an empty room, so accuracy alone would be "
         "misleading, and macro-F1 is our main metric. People are present on only three days: the twenty-second and "
         "twenty-third of December, and the tenth of January. Ali will now explain how we split the "
         "data."),
        ("15 · Conclusions (at the end)",
         "To conclude. On a day that looks like the training days, Logistic Regression reaches 0.997 macro-F1. On a "
         "new day with different light, all models drop to between 0.45 and 0.63. The simplest model generalised "
         "best, and it is also the fastest and smallest. One validation day is not enough to trust tuning, and light "
         "is the most useful but also the most fragile sensor. Thank you, we are happy to take your questions."),
    ]),
    ("2", "Ali Osman Karahasanoğlu", "Slaytlar 4 ve 5", [
        ("4 · Day-Based Split",
         "Consecutive readings are only thirty seconds apart, so they are almost identical. If we split the data "
         "randomly, nearly the same moment ends up in both training and test data, and the model looks better than "
         "it is: with a random split, Random Forest reached 0.990 macro-F1. So we split the data by calendar day, "
         "and we used the same split for every model and experiment. The twenty-second and the twenty-fourth to "
         "twenty-sixth of December are for training, the tenth and eleventh of January for validation, and the "
         "twenty-third of December is the test day. Each split gets exactly one occupied day. One person appears "
         "only in December, so on validation we compute macro-F1 over zero, two and three people."),
        ("5 · Evaluation Protocol",
         "Our protocol follows our TA's feedback. Macro-F1 is the average of the per-class F1 scores, so every class "
         "counts equally, even the rare ones. All choices, such as hyperparameters, class weighting and sensor "
         "subsets, were made on the validation days only. The selected model of each type was then evaluated once on "
         "the same test day. For models with randomness, we report the average over five seeds. We also held out "
         "each occupied day in turn, but only as a diagnostic. Finally, we tested robustness with noise and with "
         "missing sensors. Batıkan will now present our models."),
    ]),
    ("3", "Batıkan Bora Özüer", "Slaytlar 6 ve 7", [
        ("6 · Models",
         "We chose four models that draw decision boundaries in different ways. Logistic Regression is a linear "
         "model. It computes one score per class from the standardised sensor values and turns these scores into "
         "probabilities with softmax. The parameter C controls regularisation: a small C keeps the model simple. "
         "Random Forest trains many deep decision trees, each on a bootstrap sample and with a random subset of "
         "features at each split, and averages their votes. XGBoost also uses trees, but adds them one by one, and "
         "each new tree corrects the errors of the previous ones. The learning rate controls the size of each step. "
         "The MLP is a small neural network with ReLU units, trained with the Adam optimiser and early stopping."),
        ("7 · Hyperparameter Tuning",
         "For each model we ran a grid search. Every configuration was trained on the training days and scored on the "
         "validation days, averaged over three seeds. The best configurations were: for Logistic Regression, C equal "
         "to ten, so weaker regularisation; for Random Forest, one hundred trees with no depth limit and balanced "
         "class weights; for XGBoost, one hundred trees of depth six, a learning rate of 0.05 and balanced weights; "
         "and for the MLP, one hidden layer with sixteen units. Tuning improved the validation score of every model "
         "by 0.045 to 0.075. Merve will now show what happened on the test day."),
    ]),
    ("4", "Merve Topuz", "Slaytlar 8, 9 ve 10", [
        ("8 · Main Result",
         "Here, the light bars are validation and the dark bars are test. Logistic Regression is the best model on "
         "both: 0.627 on validation and 0.997 on test, with only four mistakes out of almost 2,800 test samples. "
         "Every model scores much higher on the test day than on validation. Surprisingly, tuning lowered the test "
         "score of Random Forest, XGBoost and the MLP. With only one occupied validation day, the selection adapts to "
         "that particular day."),
        ("9 · Why Is Validation So Hard?",
         "On the tenth of January, between three and five in the afternoon, three people were in the room, but the "
         "light was below ten lux. The models learned that low light means an empty room, so Logistic Regression, "
         "Random Forest and XGBoost predict 181 to 184 of these 201 samples as empty. Logistic Regression scores "
         "higher mainly because it gets most two-person samples right, 84 of 93."),
        ("10 · Class Imbalance",
         "Since eighty-one percent of the data is an empty room, we also tried class weights and random "
         "oversampling. Class weights improved the tree models on validation, for example Random Forest from 0.394 "
         "to 0.449, but lowered their test scores. Oversampling hurt Logistic Regression and the MLP. These methods "
         "mostly move errors between two and three people. They cannot fix the dark room, because that is a change "
         "in the input, not a lack of minority samples. Öykü will now present the robustness experiments."),
    ]),
    ("5", "Öykü Kurt", "Slaytlar 11, 12, 13 ve 14", [
        ("11 · Sensor Ablation",
         "In the sensor ablation, we retrained each model with one sensor type removed, or with only one type, and "
         "scored it on validation. Logistic Regression depends most on light: without it, its score drops from 0.627 "
         "to 0.470. The tree models actually improve without CO2, Random Forest from 0.449 to 0.541. No subset helped "
         "every model, so we kept all sensors."),
        ("12 · Noise Robustness",
         "Next, we added Gaussian noise to the readings. On the test day, all models get worse as the noise grows. "
         "Logistic Regression is the most robust for small noise, and the MLP for very strong noise. On validation, "
         "noise slightly helps the tree models, because it hides the misleading low light values."),
        ("13 · Missing Sensors",
         "We also removed one sensor group and filled it in three ways. Missing light is the worst case. Filling it "
         "with the training mean makes the room look dimly lit, and test macro-F1 falls to about 0.22 to 0.26. "
         "Estimating the light values from the other sensors with k-nearest neighbours recovers about 0.70, which is "
         "even better than retraining without light."),
        ("14 · Leave-One-Day-Out and Efficiency",
         "Finally, we held out each occupied day in turn. Logistic Regression has the highest average, 0.806, and the "
         "tenth of January is the hardest day for every model. The 74 percent in our proposal was this kind of "
         "average for Random Forest. Logistic Regression is also the fastest model, about half a microsecond per "
         "sample, and only two kilobytes. Turan will now conclude."),
    ]),
]


def words(t):
    return len(t.split())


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
         Paragraph(f"Toplam {total} kelime ≈ {total / WPM:.1f} dakika (dakikada {WPM} kelimeyle, sakin bir hızla). "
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
