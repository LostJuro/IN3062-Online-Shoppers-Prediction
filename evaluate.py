"""
IN3062 coursework , group 13
evaluate.py - the shared folds,scores,baseline for every model

made by Rishi
adapted from the k-fold loop in exercises 2, cross_validate in exercises 5 and the scikit-learn documentation:
https://scikit-learn.org/stable/

To use it in a notebook:
    from evaluate import evaluate_model
    scores = evaluate_model('SVM', svm_model, X_train, y_train)
"""

#import libraries used
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate


#set up the 5 folds that every model uses
#stratified keeps about 15.5% buyers in each fold, and
#random_state=42 means we all get exactly the same folds
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

#the scores we report, F1 is the main one
#zero_division=0 gives a score of 0 if a model never predicts a purchase
#accuracy is only here to show that it is misleading on imbalanced data
scoring = {'f1': make_scorer(f1_score, zero_division=0),
           'precision': make_scorer(precision_score, zero_division=0),
           'recall': make_scorer(recall_score, zero_division=0),
           'roc_auc': 'roc_auc',
           'accuracy': 'accuracy'}


#function to print the mean and standard deviation of each score
#cross_validate calls the validation folds 'test', this is NOT our test set
def print_scores(name, scores):
    print(name)
    for s in scoring:
        train = scores['train_' + s]
        validate = scores['test_' + s]
        #ddof=1 gives the sample standard deviation, as we only have 5 folds
        print('%s: training %.3f ± %.3f, validation %.3f ± %.3f' % (
            s, np.mean(train), np.std(train, ddof=1),
            np.mean(validate), np.std(validate, ddof=1)))
    print()


#function to train and score a model on the 5 folds
#only use this with the training data, never the test set
#any scaling or encoding goes in a Pipeline with the model, so that
#it is fitted on the training folds only
def evaluate_model(name, model, X_train, y_train):
    scores = cross_validate(model, X_train, y_train, cv=kf,
                            scoring=scoring, return_train_score=True)
    print_scores(name, scores)
    return scores


#function to score the two baselines that every model has to beat
def evaluate_baselines(X_train, y_train):
    #always predicts the most common class, no purchase
    majority_model = DummyClassifier(strategy='most_frequent')
    majority_scores = evaluate_model('Always no purchase', majority_model,
                                     X_train, y_train)

    #guesses at random, predicting a purchase about 15.5% of the time
    random_model = DummyClassifier(strategy='stratified', random_state=42)
    random_scores = evaluate_model('Random at the 15.5% rate', random_model,
                                   X_train, y_train)

    return majority_scores, random_scores


#this part only runs with "python evaluate.py", not when it is imported
if __name__ == '__main__':
    #PROVISIONAL: change load_split to match the name in Omar's data_prep.py
    from data_prep import load_split

    X_train, X_test, y_train, y_test = load_split()
    evaluate_baselines(X_train, y_train)
