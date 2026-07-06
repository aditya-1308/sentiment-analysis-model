import pandas as pd
import numpy as np
import math

# Step 1: Load the CSV file and fill missing values with the mean of each column
def load_and_preprocess_data(file_path):
    # Read the dataset
    df = pd.read_csv(file_path)
    
    # Fill missing values with the mean of the respective columns
    df.fillna(df.mean(), inplace=True)
    
    return df

# Step 2: Implementing the Naive Bayes Classifier
class NaiveBayes:
    def __init__(self):
        self.class_probabilities = {}
        self.feature_probabilities = {}

    # Calculate the prior probability of each class
    def calculate_class_probabilities(self, df, target_column):
        class_counts = df[target_column].value_counts()
        total_samples = len(df)
        self.class_probabilities = {cls: count / total_samples for cls, count in class_counts.items()}

    # Calculate the likelihood (conditional probability) of each feature given the class
    def calculate_feature_probabilities(self, df, target_column):
        features = df.drop(target_column, axis=1)
        self.feature_probabilities = {}
        
        for column in features.columns:
            self.feature_probabilities[column] = {}
            for class_value in self.class_probabilities:
                class_data = df[df[target_column] == class_value]
                column_data = class_data[column]
                mean = column_data.mean()
                std_dev = column_data.std()
                self.feature_probabilities[column][class_value] = (mean, std_dev)
    
    # Calculate the likelihood of a feature using Gaussian distribution
    def gaussian_likelihood(self, value, mean, std_dev):
        if std_dev == 0:
            return 1 if value == mean else 0
        return (1 / (math.sqrt(2 * math.pi) * std_dev)) * math.exp(-0.5 * ((value - mean) / std_dev) ** 2)
    
    # Predict the class label for a given sample
    def predict(self, sample):
        posteriors = {}
        
        for class_value, class_prob in self.class_probabilities.items():
            posterior = math.log(class_prob)  # log of prior
            for column, value in sample.items():
                if column in self.feature_probabilities:
                    mean, std_dev = self.feature_probabilities[column][class_value]
                    posterior += math.log(self.gaussian_likelihood(value, mean, std_dev))
            posteriors[class_value] = posterior
        
        # Choose the class with the highest posterior probability
        return max(posteriors, key=posteriors.get)

# Step 3: Putting everything together
def main():
    # Load the dataset
    file_path = 'your_file.csv'  # Replace with your CSV file path
    df = load_and_preprocess_data(file_path)
    
    target_column = 'Potable'  # Replace with the column that contains whether water is potable or not
    
    # Create and train the NaiveBayes classifier
    nb = NaiveBayes()
    nb.calculate_class_probabilities(df, target_column)
    nb.calculate_feature_probabilities(df, target_column)
    
    # Test predictions on the dataset
    correct_predictions = 0
    total_samples = len(df)
    
    for index, row in df.iterrows():
        # Prepare the sample data (excluding the target column)
        sample = row.drop(target_column)
        true_label = row[target_column]
        
        # Predict the class for the sample
        predicted_label = nb.predict(sample)
        
        if predicted_label == true_label:
            correct_predictions += 1
    
    accuracy = correct_predictions / total_samples
    print(f'Accuracy: {accuracy * 100:.2f}%')

if __name__ == '__main__':
    main()
