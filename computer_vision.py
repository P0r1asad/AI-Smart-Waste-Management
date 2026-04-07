from roboflow import Roboflow

# Connect to Roboflow
rf = Roboflow(api_key="Your Api Key")  #Ex:3Rnj1pGbBFqArKIAPHcB
project = rf.workspace("krishnaprasads-workspace").project("garbage-8ugwq-zcosw")
model = project.version(1).model


def detect_waste(image_path):

    result = model.predict(
        image_path,
        confidence=5,   
        overlap=30
    ).json()

    predictions = result["predictions"]

   # check only garbage class
    garbage_preds = [p for p in predictions if p["class"].lower() == "garbage"]

    if len(garbage_preds) > 0:
        conf = max([p["confidence"] for p in garbage_preds])

        if conf > 0.05:
            return 1, conf

    return 0, 0.0