class ClassifierPredictorResults:
    def __init__(self):
        self.top_k_max_prediction = []
        self.top_k_max_prediction_and_confidence = []
        self.top_k_dirichlet_mean = []

    def add_top_k_max_prediction(self, prediction):
        self.top_k_max_prediction.append(prediction)

    def add_top_k_max_prediction_and_confidence(self, result):
        self.top_k_max_prediction_and_confidence.append(result)

    def add_top_k_dirichlet_mean(self, mean):
        self.top_k_dirichlet_mean.append(mean)
