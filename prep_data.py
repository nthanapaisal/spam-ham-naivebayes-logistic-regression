# source ~/miniconda3/bin/activate
# conda create -n myenv python=3.11
# pip install pandas
# pip instal numpy


import os 
import pandas as pd

datasets = ["enron1", "enron2", "enron4"]
for dataset in datasets:
    ###########################################################RAW DATA#####################################################
    train_spam = f"./{dataset}/train/spam/"
    train_ham = f"./{dataset}/train/ham/"
    test_spam = f"./{dataset}/test/spam/"
    test_ham = f"./{dataset}/test/ham/"

    # read all files per train/test and per class
    def read_all_files_indir(path, label):
        all_emails = []
        for name in os.listdir(path):
            complete_path = os.path.join(path, name)
            if os.path.isfile(complete_path):
                try:
                    with open(complete_path, "r", encoding="utf-8") as f:
                        text = f.read()
                        all_emails.append((text,label))
                except UnicodeDecodeError:
                    print(f"Bad Files: {complete_path}")
                    continue
                
        return all_emails

    train_spam_emails = read_all_files_indir(train_spam, 1)
    train_ham_emails = read_all_files_indir(train_ham, 0)
    test_spam_emails = read_all_files_indir(test_spam, 1)
    test_ham_emails = read_all_files_indir(test_ham, 0)

    # combine spam ham for train and test
    # ["email1", "email2"]
    train_emails = train_spam_emails + train_ham_emails
    test_emails = test_spam_emails + test_ham_emails

    ###########################################################CLEAN DATA#####################################################
    import nltk
    from nltk.corpus import stopwords
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")
    stop = set(stopwords.words("english"))

    def get_cleaned_emails(data):
        emails_with_labels = list(map(lambda x: (x[0].split()[1:], x[1]), data)) #filter strings (emails)
        emails = list(map(
            lambda x: (
                list(map(lambda w: w.lower(), 
                    filter(lambda w: w.isalpha() and len(w) > 1 and w.lower() not in stop, x[0]) #filter words
                )), 
                x[1]
            ),
            emails_with_labels
        ))
        return emails

    from itertools import chain
    def get_vocab(data):
        all_words = list(map(lambda x: x[0],data))
        vocabs = set(list(chain.from_iterable(all_words)))
        return vocabs

    from collections import Counter
    def count_words(data, vocabs):
        counted = list(map(
            lambda email: (
                {word: count for word, count in Counter(email[0]).items()}, #count words for each email and put into dict
                email[1] #return as tuple with its label
            ),
            data
        ))
        return counted

    train_emails_cleaned = get_cleaned_emails(train_emails)
    test_emails_cleaned = get_cleaned_emails(test_emails)

    vocabs = sorted(list(get_vocab(train_emails_cleaned)))

    train_word_counts = count_words(train_emails_cleaned, vocabs)
    test_word_counts = count_words(test_emails_cleaned, vocabs)

    ###########################################################MATRICES#####################################################
    # Build empty matrix 
    vocab_index = {word: i for i, word in enumerate(vocabs)} #label col index to keep track of that vocab

    import numpy as np
    def build_matrix(emails, vocab_index):
        n_rows = len(emails)
        n_cols = len(vocab_index)
        matrix_row = np.zeros((n_rows, n_cols), dtype=int)
        matrix_bernoulli = np.zeros((n_rows, n_cols), dtype=int)
        labels = []

        for i, (word_counts, label) in enumerate(emails): #loop through email
            for word, count in word_counts.items(): #loop through each 
                if word in vocab_index: # if word in vocab (have a column for sure)
                    j = vocab_index[word]  # column index
                    matrix_row[i, j] = count
                    matrix_bernoulli[i,j] = 1
            labels.append(label)

        return matrix_row, matrix_bernoulli, labels

    # RoW Rep and Bernoulli Rep
    train_matrix_row, train_matrix_bernoulli, train_labels = build_matrix(train_word_counts, vocab_index)
    test_matrix_row, test_matrix_bernoulli, test_labels = build_matrix(test_word_counts, vocab_index)

    ###########################################################SAVE DATA AS CSV#####################################################
    # save data using pandas
    def save_data(matrix,labels,rep, splittype):
        pdf = pd.DataFrame(matrix, columns=vocabs)
        pdf["label"] = labels
        pdf.to_csv(f"./data/{dataset}_{rep}_{splittype}.csv", index=False)
    save_data(train_matrix_row, train_labels, "bow", "train")
    save_data(train_matrix_bernoulli, train_labels, "bernoulli", "train")
    save_data(test_matrix_row, test_labels, "bow","test")
    save_data(test_matrix_bernoulli, test_labels, "bernoulli","test")
