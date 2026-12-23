"""From-scratch algorithms, written to be read.

They favour clarity over speed and features. Use scikit-learn for real work.
The test suite checks each one against its library equivalent.
"""

from .association import apriori, association_rules, fp_growth
from .clustering import DBSCANScratch, KMeansScratch, agglomerative, euclidean, manhattan
from .linear import LinearRegressionGD, LogisticRegressionGD, SoftmaxRegressionGD, sigmoid, softmax
from .neural import MLP, Perceptron
from .pca import PCAScratch
from .trees import (
    AdaBoostStumps,
    BaggingScratch,
    DecisionTreeScratch,
    GradientBoostingScratch,
    entropy,
    gini,
    information_gain,
)

__all__ = [
    "MLP", "AdaBoostStumps", "BaggingScratch", "DBSCANScratch", "DecisionTreeScratch",
    "GradientBoostingScratch", "KMeansScratch", "LinearRegressionGD", "LogisticRegressionGD",
    "PCAScratch", "Perceptron", "SoftmaxRegressionGD", "agglomerative", "apriori",
    "association_rules", "entropy", "euclidean", "fp_growth", "gini", "information_gain",
    "manhattan", "sigmoid", "softmax",
]  # fmt: skip
