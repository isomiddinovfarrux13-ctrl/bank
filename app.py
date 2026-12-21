import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

paket = joblib.load("model.joblib")
model = paket["model"]
masshtab_vaqt = paket["masshtab_vaqt"]
masshtab_summa = paket["masshtab_summa"]
USTUNLAR = paket["ustunlar"]
model.n_jobs = 1  # serverda bitta oqim yetarli

with open("misollar.json", encoding="utf-8") as f:
    MISOLLAR = json.load(f)


@app.route("/")
def bosh():
    return render_template("index.html", ustunlar=USTUNLAR)


@app.route("/misollar")
def misollar():
    return jsonify(MISOLLAR)


@app.route("/tekshir", methods=["POST"])
def tekshir():
    malumot = request.get_json(force=True, silent=True) or {}
    chegara = float(malumot.pop("chegara", 0.5))
    try:
        tranzaksiya = {u: float(malumot.get(u) or 0) for u in USTUNLAR}
    except (TypeError, ValueError):
        return jsonify(xato="Barcha maydonlarga faqat raqam kiriting."), 400

    qator = pd.DataFrame([tranzaksiya])[USTUNLAR]
    qator["Time"] = masshtab_vaqt.transform(qator[["Time"]])
    qator["Amount"] = masshtab_summa.transform(qator[["Amount"]])

    ehtimol = float(model.predict_proba(qator)[0, 1])
    return jsonify(
        ehtimol=ehtimol,
        chegara=chegara,
        natija="noqonuniy" if ehtimol >= chegara else "qonuniy",
    )


@app.route("/salomatlik")
def salomatlik():
    return "ok"


if __name__ == "__main__":
    app.run(debug=True)
