import numpy as np
from sklearn.model_selection import train_test_split


class Classifier:
    def __init__(self, data_file, cluster_num=1):
        """
        Initialize the classifier with data and cluster configuration.
        :param data_file: Path to the input data file.
        :param cluster_num: Number of clusters.
        """
        self.data_file = data_file
        self.cluster_num = cluster_num
        self.data = np.loadtxt(data_file, delimiter=",")
        self.train_data = None
        self.test_data = None
        self.train_labels = None
        self.test_labels = None

    def train_test_split(self, test_size=0.2):
        """
        Splits data into training and testing sets.
        :param test_size: Proportion of data to use for testing.
        :return: Split data and labels.
        """
        X = self.data[:, :-1]
        y = self.data[:, -1]
        self.train_data, self.test_data, self.train_labels, self.test_labels = train_test_split(X, y, test_size=test_size, random_state=42)
        return self.train_data, self.test_data, self.train_labels, self.test_labels
