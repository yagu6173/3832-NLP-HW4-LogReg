# $!pip install nltk
import nltk
import string

from nltk.corpus import movie_reviews
import random
import nltk
import math
from sklearn.linear_model import SGDClassifier
from sklearn.linear_model import LogisticRegression



sentimentWordDictionary = {}
f = open('positive-words.txt', 'r')
for line in f:
    line = line.strip()
    if len(line) == 0: # ignore this line
        continue
    if line[0] == ';': # ignore this line
        continue
    sentimentWordDictionary[line.lower()] = 1
f.close()
f = open('negative-words.txt', 'r')
for line in f:
    line = line.strip()
    if len(line) == 0: # ignore this line
        continue
    if line[0] == ';': # ignore this line
        continue
    sentimentWordDictionary[line.lower()] = 0
f.close()

# for debugging purposes
print("There are", len(sentimentWordDictionary), "sentiment words.")

# Grab all the documents and shuffle them
documents = [(list(movie_reviews.words(fileid)), category)
             for category in movie_reviews.categories()
             for fileid in movie_reviews.fileids(category)]
random.shuffle(documents)
print("There are", len(documents), "documents.") # good for debugging
print(type(documents))

def countPositiveAndNegativeWords(d):
    countPositive = sum(1 for value in sentimentWordDictionary.values() if value == 1)
    countNegative = sum(1 for value in sentimentWordDictionary.values() if value == 0)

    # you have to do this
    return countPositive, countNegative

def noInDocument(d):
    return "no" in d

def countFirstSecondPersonPronouns(d):
    count = 0
    # complete this
    pronouns = {'i', 'me', 'my', 'mine', 'we', 'us', 'our', 'ours', 'you', 'your', 'yours'}
    for word in d:
        if word.lower() in pronouns:
            count += 1
    
    return count

def exclamationInDocument(d):
    return "!" in d 

def logOfLength(d):
    return math.log(len(d))

def lexicalDiversity(d):
    '''
    Returns the ratio of unique words to the total number of words.
    This represents how "rich" the vocabulary is.
    '''
    if len(d) == 0:
        return 0
    return len(set(d)) / len(d)

def document_features(document):
    '''
    Builds the set of features for each document.
    You don't need to modify this unless
    you want to add another feature.
    :param document: A list of words in the document.
    :return: A dictionary containing the features for that document.
    '''
    document_words = list(document) # do not turn into a set!!
    features = {}
    positive, negative = countPositiveAndNegativeWords(document_words)

    features['positiveCount']  = positive
    features['negativeCount'] = negative
    features['noInDoc'] = noInDocument(document_words)
    features['personalPronounCount'] = countFirstSecondPersonPronouns(document_words)
    features['exclamation'] = exclamationInDocument(document_words)
    features['logLength'] = logOfLength(document_words)
    features['lexicalDiversity'] = lexicalDiversity(document_words)
    return features

# for each document, extract its features
featuresets = [(document_features(d), c) for (d,c) in documents]

# build the training and test sets
trainingSize = int(0.8*len(featuresets))
train_set, test_set = featuresets[0:trainingSize], featuresets[trainingSize:]

# use stochastic gradient descent with log loss function
classifier = LogisticRegression(max_iter=1000, verbose=0)
x_Train = [list(a.values()) for (a,b) in train_set]
y_Train = [b for (a,b) in train_set]
classifier.fit(x_Train, y_Train)

#print(classifier.coef_)  # if you want to see the coefficients, unsorted

x_Test = [list(a.values()) for (a,b) in test_set]
y_Test = [b for (a,b) in test_set]

print("LR Fit", classifier.score(x_Test, y_Test))

# here is a block of code that sorts the features by absolute value
# and prints them out
featureNames = ['positiveCount', 'negativeCount', 'noInDoc', 'personalPronounCount',  'exclamation', 'logLength','lexicalDiversity']
featuresPlusImportance = [ (featureNames[i], classifier.coef_[0][i]) for i in range(len(classifier.coef_[0]))]
featuresPlusImportance.sort(key = lambda x: abs(x[1]), reverse=True)
#for x in range(len(featuresPlusImportance)):
#    print(featuresPlusImportance[x])
for name, weight in featuresPlusImportance:
    print(name+": ", round(weight,4))


correct_tags = [c for (w, c) in test_set]
test_tags = list(classifier.predict(x_Test))

# how about its precision and recall per category
mtrx = nltk.ConfusionMatrix(correct_tags, test_tags)
print()
print(mtrx)
print()
print(mtrx.evaluate())
