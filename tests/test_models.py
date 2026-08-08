import joblib


def test_tfidf_model_predicts_sentiment():
    model = joblib.load("models/tfidf_logreg.joblib")
    pos_pred = model.predict(["This product was absolutely fantastic and worked perfectly."])[0]
    neg_pred = model.predict(["This product was a complete disappointment and kept breaking down."])[0]
    assert pos_pred == 1
    assert neg_pred == 0


def test_tfidf_model_confidence_reasonable():
    model = joblib.load("models/tfidf_logreg.joblib")
    proba = model.predict_proba(["I loved this, it exceeded my expectations."])[0]
    assert proba[1] > 0.6  # should lean confidently positive
