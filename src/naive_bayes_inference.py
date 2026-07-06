# import pandas as pd
# import numpy as np
# import math

# # Load dataset and preprocess
# def load_data(file_path):
#     # Read the CSV file using pandas
#     df = pd.read_csv(file_path)
    
#     # Fill missing values with the mean of each column
#     df.fillna(df.mean(), inplace=True)
    
#     return df

# # Naive Bayes Classifier
# class NaiveBayes:
#     def __init__(self):
#         self.class_probs = {}
#         self.feature_probs = {}

#     def fit(self, X, y):
#         # Calculate class probabilities
#         total_samples = len(X)
#         self.class_probs = y.value_counts(normalize=True).to_dict()
        
#         # Calculate feature probabilities for each class
#         self.feature_probs = {}
#         for feature in X.columns:
#             self.feature_probs[feature] = {}
#             for class_label in y.unique():
#                 class_data = X[y == class_label]
#                 feature_mean = class_data[feature].mean()
#                 feature_std = class_data[feature].std()
#                 self.feature_probs[feature][class_label] = (feature_mean, feature_std)

#     def predict(self, X):
#         predictions = []
#         for _, row in X.iterrows():
#             # Calculate log probability for each class
#             class_scores = {}
#             for class_label, class_prob in self.class_probs.items():
#                 log_prob = math.log(class_prob)
#                 for feature in X.columns:
#                     mean, std = self.feature_probs[feature][class_label]
#                     # Using Gaussian likelihood (Normal distribution)
#                     log_prob += self._log_gaussian_likelihood(row[feature], mean, std)
#                 class_scores[class_label] = log_prob
            
#             # Predict the class with the highest score
#             predicted_class = max(class_scores, key=class_scores.get)
#             predictions.append(predicted_class)
        
#         return predictions

#     def _log_gaussian_likelihood(self, value, mean, std):
#         # Gaussian likelihood function (log version)
#         exponent = -0.5 * ((value - mean) ** 2) / (std ** 2)
#         return -0.5 * math.log(2 * math.pi * (std ** 2)) + exponent

# # Load dataset
# file_path = 'water_portability.csv'  # Change this to your file path
# df = load_data(file_path)

# # Assume last column is the target (potable or not)
# X = df.iloc[:, :-1]  # Features
# y = df.iloc[:, -1]   # Target variable

# # Split the data into training and testing sets (80% train, 20% test)
# train_size = int(0.8 * len(X))
# X_train, X_test = X[:train_size], X[train_size:]
# y_train, y_test = y[:train_size], y[train_size:]

# # Initialize and train the Naive Bayes model
# nb = NaiveBayes()
# nb.fit(X_train, y_train)

# # Make predictions on the test set
# predictions = nb.predict(X_test)

# # Calculate accuracy
# accuracy = np.mean(np.array(predictions) == y_test)
# print(f'Accuracy: {accuracy * 100:.2f}%')

# # Save predictions to a CSV file
# predictions_df = pd.DataFrame({'Prediction': predictions})
# predictions_df.to_csv('predictions.csv', index=False)

import pandas as pd
import numpy as np
import math

df = pd.read_csv('water_portability.csv')
df.fillna(df.mean(), inplace=True)

X = df.drop('Potability', axis=1).values
y = df['Potability'].values

not_potable = df[df['Potability'] == 0]
potable = df[df['Potability'] == 1]

p_not_potable = len(not_potable) / len(df)
p_potable = len(potable) / len(df)

mean_not = not_potable.drop('Potability', axis=1).mean()
std_not = not_potable.drop('Potability', axis=1).std()
mean_yes = potable.drop('Potability', axis=1).mean()
std_yes = potable.drop('Potability', axis=1).std()

def gauss_compare(x, mean, std):
    return (1 / (std * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((x - mean) / std) ** 2)

predictions = []
for i in range(len(X)):
    likelihood_not = p_not_potable
    for j in range(len(X[i])):
        likelihood_not *= gauss_compare(X[i][j], mean_not[j], std_not[j])
    
    likelihood_yes = p_potable
    for j in range(len(X[i])):
        likelihood_yes *= gauss_compare(X[i][j], mean_yes[j], std_yes[j])
    
    if likelihood_not > likelihood_yes:
        predictions.append(0)
    else:
        predictions.append(1)

accuracy = np.sum(np.array(predictions) == y) / len(y)
print(f'Accuracy: {accuracy * 100:.2f}%')

predictions_df = pd.DataFrame({'Prediction': predictions})
predictions_df.to_csv('predictions.csv', index=False)
