import onnxruntime as ort
import numpy as np
import shap

class CreditScoringModel:
    def __init__(self, model_path="credits_scoring/model/model.onnx"):
        print("Loading model...")
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        print("Finish loading model...")

    def predict(self, X):
        print("Start to predict...")
        predictions = self.session.run(None, {self.input_name: X.astype(np.float32)})
        pred_result = predictions[0]
        print("Finish predicting...")
        def predict_wrapper(data):
            return self.session.run(None, {self.input_name: data.astype(np.float32)})[0]
        explainer = shap.KernelExplainer(predict_wrapper, X[:10])
        shap_values = explainer.shap_values(X)
        return {
            "prediction": pred_result.tolist(),
            "shap_values": shap_values.tolist()
        }