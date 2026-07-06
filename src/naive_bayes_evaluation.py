import pandas as pd
import numpy as np
import math
df = pd.read_csv('water_portability.csv')
df.fillna(df.mean(), inplace=True)
class NaiveBayes:
    def __init__(self):
        self.cls_p = {}
        self.column_pb = {}

    def fit(self, X, y):
        self.cls_p = y.value_counts(normalize=True).to_dict()
        
        self.column_pb = {}
        for v in X.columns:
            self.column_pb[v] = {}
            for cls_name in y.unique():
                cls_data = X[y == cls_name]
                cls_mean = cls_data[v].mean()
                cls_std = cls_data[v].std()
                self.column_pb[v][cls_name] = (cls_mean, cls_std)

    def predict(self, X):
        predictions = []
        for _, row in X.iterrows():
            cls_scores = {}
            for cls_name, cls_prob in self.cls_p.items():
                log_prob = math.log(cls_prob)
                for v in X.columns:
                    mean, std = self.column_pb[v][cls_name]
                    log_prob += self.graph_find_thing(row[v], mean, std)
                cls_scores[cls_name] = log_prob
            

            predicted_stuff = max(cls_scores, key=cls_scores.get)
            predictions.append(predicted_stuff)
        
        return predictions
    
    def graph_find_thing(self, value, mean, std):
        exp = -0.5 * ((value - mean) ** 2) / (std ** 2)
        return -0.5 * math.log(2 * math.pi * (std ** 2)) + exp
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

train_size = int(len(X))
X_train, X_test = X[:train_size], X[0:]
y_train, y_test = y[:train_size], y[0:]
nb = NaiveBayes()
nb.fit(X_train, y_train)
predictions = nb.predict(X_test)
accuracy = np.mean(np.array(predictions) == y_test)
print(f'Accuracy: {accuracy * 100:.2f}%')
predictions_df = pd.DataFrame({'Prediction': predictions})
predictions_df.to_csv('predictions.csv', index=False)