import pandas as pd
import numpy as np

def generate_eval_metrics(pred, test_labels, dataset):
    TP, FP, FN, TN = 0, 0, 0, 0
    labels = test_labels["label"]
    for pred, label in zip(pred, labels):
        if pred == 1 and label == 1:  TP += 1
        if pred == 1 and label == 0:  FP += 1
        if pred == 0 and label == 1:  FN += 1
        if pred == 0 and label == 0:  TN += 1
    
    accuracy = (TP+TN)/(TP+TN+FP+FN) if (TP+TN+FP+FN) > 0 else 0
    precision = (TP)/(TP+FP) if (TP+FP) > 0 else 0
    recall = (TP)/(TP+FN) if (TP+FN) > 0 else 0
    f1score = 2 * ((precision*recall)/(precision+recall)) if (precision+recall) > 0 else 0

    print(f"Dataset: {dataset}")
    print("Accuracy: " + str(accuracy)) # predicted n% correctly
    print("Precision: " + str(precision)) # m% were actual spam
    print("Recall: " + str(recall))  # x% actual spam were caught
    print("F1score: " + str(f1score)) # strong balance overall

    return f1score

datasets = ["enron1", "enron2", "enron4"]
for dataset in datasets:
    ###########################################################BOW DATA#####################################################
    train = f"./data/{dataset}_bow_train.csv"
    test = f"./data/{dataset}_bow_test.csv"

    train_bow_pdf = pd.read_csv(train)
    test_bow_pdf = pd.read_csv(test)

    def train(pdf):
        # calc priors P(Y)
        num_spams = pdf["label"].sum()
        num_rows = len(pdf)
        num_hams = num_rows - num_spams
        priors_spam = num_spams / num_rows
        priors_ham = 1 - priors_spam
        
        # calc likelihoods P(Xi|Y)
        spam_data = pdf[pdf["label"] == 1]
        ham_data = pdf[pdf["label"] == 0]

        # all words that is spam
        spam_col_sum = spam_data.drop("label", axis=1).sum()
        ham_col_sum = ham_data.drop("label", axis=1).sum()

        # count all words
        spam_total_words = spam_col_sum.sum()
        ham_total_words = ham_col_sum.sum()

        vocab_size = pdf.shape[1]-1

        def likelihood(word_count, class_total, vocab_size):
            likelihoods_of_words = {}
            for col, total in word_count.items():
                likelihoods_of_words[col] = np.log((total + 1)/ (class_total + vocab_size)) # V = column numbers
            return likelihoods_of_words
        
        spam_likelihood = likelihood(spam_col_sum, spam_total_words, vocab_size)
        ham_likelihood = likelihood(ham_col_sum, ham_total_words, vocab_size)
        
        return spam_likelihood, ham_likelihood, np.log(priors_spam), np.log(priors_ham)

    spam_log_likelihood, ham_log_likelihood, spam_log_priors, ham_log_priors = train(train_bow_pdf)
    
    def predict(log_likelihood, log_priors, test_row):
        score = log_priors
        features_per_row = test_row.drop("label")
        for word in features_per_row.index:
            score += log_likelihood[word] * test_row[word]  #different than normal NB need count
        return score

    # Now predicting for all test data ( all rows )
    predictions = []
    for _, row in test_bow_pdf.iterrows():
        spam_score = predict(spam_log_likelihood, spam_log_priors, row)
        ham_score = predict(ham_log_likelihood, ham_log_priors, row)
        if spam_score > ham_score:
            predictions.append(1)
        else:
            predictions.append(0)

    print("--------BoW Prediction--------")
    _ = generate_eval_metrics(predictions, test_bow_pdf, dataset)


for dataset in datasets:
    ###########################################################Bernoulli DATA#####################################################
    train = f"./data/{dataset}_bernoulli_train.csv"
    test = f"./data/{dataset}_bernoulli_test.csv"

    train_bernoulli_pdf = pd.read_csv(train)
    test_bernoulli_pdf = pd.read_csv(test)

    def train(pdf):
        # calc priors P(Y)
        num_spams = pdf["label"].sum()
        num_rows = len(pdf)
        num_hams = num_rows - num_spams
        priors_spam = num_spams / num_rows
        priors_ham = 1 - priors_spam

        # calc likelihoods P(Xi|Y)
        spam_data = pdf[pdf["label"] == 1]
        ham_data = pdf[pdf["label"] == 0]

        # sum count of each col that is spam
        spam_col_sum = spam_data.drop("label", axis=1).sum()
        ham_col_sum = ham_data.drop("label", axis=1).sum()

        def likelihood(word_count, class_total):
            likelihoods_of_words = {}
            for col, total in word_count.items():
                likelihoods_of_words[col] = np.log((total + 1)/ (class_total + 2)) 
            return likelihoods_of_words

        spam_likelihood = likelihood(spam_col_sum, num_spams)
        ham_likelihood = likelihood(ham_col_sum, num_hams)

        return spam_likelihood, ham_likelihood, np.log(priors_spam), np.log(priors_ham)

    spam_log_likelihood, ham_log_likelihood, spam_log_priors, ham_log_priors = train(train_bernoulli_pdf)

    def predict(log_likelihood, log_priors, test_row):
        score = log_priors
        features_per_row = test_row.drop("label")
        for word in features_per_row.index:
            if features_per_row[word] == 1:
                score += log_likelihood[word] #word is there
            else:
                score += np.log(1 - np.exp(log_likelihood[word])) #word absent, use exp to undo log and add 1- and log it
        return score

    # Now predicting for all test data ( all rows )
    predictions = []
    for _, row in test_bernoulli_pdf.iterrows():
        spam_score = predict(spam_log_likelihood, spam_log_priors, row)
        ham_score = predict(ham_log_likelihood, ham_log_priors, row)
        if spam_score > ham_score:
            predictions.append(1)
        else:
            predictions.append(0)
    
    print("--------Bernoulli Prediction--------")
    _ = generate_eval_metrics(predictions, test_bernoulli_pdf, dataset)

import random
import numpy as np

for dataset in datasets:
    ###########################################################BOW DATA#####################################################
    train = f"./data/{dataset}_bow_train.csv"
    test = f"./data/{dataset}_bow_test.csv"
    
    train_bow_pdf = pd.read_csv(train)
    test_bow_pdf = pd.read_csv(test)

    from sklearn.model_selection import train_test_split 
    train_split_df, val_split_df = train_test_split(train_bow_pdf, test_size=0.3, random_state=42)

    # add bias column
    train_split_df["bias"] = 1
    val_split_df["bias"] = 1

    # get number of features
    features = train_split_df.drop(columns=["label"], axis = 1)
    feature_size = features.shape[1]
    val_features = val_split_df.drop(columns=["label"], axis = 1)

    regularize_metric = [0.0, 0.005, 0.01, 0.05, 0.1]
    learning_rate = 0.001
    max_iter = 500
    best_f1 = 0
    best_reg = 0

    def train(reg, train, test, train_features, test_features):

        # generate random weights
        weights = np.random.uniform(-0.1, 0.1, size=feature_size)

        for i in range(max_iter):
            # predict
            predictions = train_features.dot(weights)

            # sigmoid
            probability = 1 / ( 1 + np.exp(-predictions))

            # grab labels 
            label = train["label"]

            # errors
            errors = (label - probability)

            # get gradient vec, mult features with errors
            gradient_vec = train_features.T.dot(errors) - (reg * weights)

            # update weights
            weights = weights + learning_rate * gradient_vec

    
        # get eval
        print(f"evaluation for regularization {reg} with learning rate {learning_rate}")
        predictions = test_features.dot(weights)
        pred = 1 / ( 1 + np.exp(-predictions))
        val_preds_binary = (pred >= 0.5).astype(int)
        f1score = generate_eval_metrics(val_preds_binary, test, dataset)
        return f1score

    print(f"------Logisti Regression BoW: Dataset {dataset}------")
    for reg in regularize_metric:
        f1score = train(reg, train_split_df, val_split_df, features, val_features)
        if f1score > best_f1: 
            best_f1 = f1score
            best_reg = reg
    
    train_bow_pdf["bias"] = 1
    test_bow_pdf["bias"] = 1

    train_features = train_bow_pdf.drop(columns=["label"], axis = 1)
    test_features = test_bow_pdf.drop(columns=["label"], axis = 1)
    print(f"------Logisti Regression with full dataset: Dataset {dataset}------")
    f1score = train(best_reg, train_bow_pdf, test_bow_pdf, train_features, test_features)
    print(f1score)
    
for dataset in datasets:
    ###########################################################Bernoulli DATA#####################################################
    train = f"./data/{dataset}_bernoulli_train.csv"
    test = f"./data/{dataset}_bernoulli_test.csv"
    
    train_bernoulli_pdf = pd.read_csv(train)
    test_bernoulli_pdf = pd.read_csv(test)

    from sklearn.model_selection import train_test_split 
    train_split_df, val_split_df = train_test_split(train_bernoulli_pdf, test_size=0.3, random_state=42)

    # add bias column
    train_split_df["bias"] = 1
    val_split_df["bias"] = 1

    # get number of features
    features = train_split_df.drop(columns=["label"], axis = 1)
    feature_size = features.shape[1]
    val_features = val_split_df.drop(columns=["label"], axis = 1)

    regularize_metric = [0.0, 0.005, 0.01, 0.05, 0.1]
    learning_rate = 0.001
    max_iter = 500
    best_f1 = 0
    best_reg = 0

    def train(reg, train, test, train_features, test_features):

        # generate random weights
        weights = np.random.uniform(-0.1, 0.1, size=feature_size)

        for i in range(max_iter):
            # predict
            predictions = train_features.dot(weights)

            # sigmoid
            probability = 1 / ( 1 + np.exp(-predictions))

            # grab labels 
            label = train["label"]

            # errors
            errors = (label - probability)

            # get gradient vec, mult features with errors
            gradient_vec = train_features.T.dot(errors) - (reg * weights)

            # update weights
            weights = weights + learning_rate * gradient_vec

    
        # get eval
        print(f"evaluation for regularization {reg} with learning rate {learning_rate}")
        predictions = test_features.dot(weights)
        pred = 1 / ( 1 + np.exp(-predictions))
        val_preds_binary = (pred >= 0.5).astype(int)
        f1score = generate_eval_metrics(val_preds_binary, test, dataset)
        return f1score

    print(f"------Logisti Regression Bernoulli: Dataset {dataset}------")
    for reg in regularize_metric:
        f1score = train(reg, train_split_df, val_split_df, features, val_features)
        if f1score > best_f1: 
            best_f1 = f1score
            best_reg = reg
    
    train_bernoulli_pdf["bias"] = 1
    test_bernoulli_pdf["bias"] = 1

    train_features = train_bernoulli_pdf.drop(columns=["label"], axis = 1)
    test_features = test_bernoulli_pdf.drop(columns=["label"], axis = 1)
    print(f"------Logisti Regression with full dataset: Dataset {dataset}------")
    f1score = train(best_reg, train_bernoulli_pdf, test_bernoulli_pdf, train_features, test_features)
