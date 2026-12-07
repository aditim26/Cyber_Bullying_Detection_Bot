# import contractions
import nltk
# import autocorrect 
# import string # from some string manipulation tasks
# import nltk # natural language toolkit
# import re # regex
from string import punctuation # solving punctuation problems
from nltk.corpus import stopwords # stop words in sentences
from nltk.stem import WordNetLemmatizer # For stemming the sentence
from nltk.stem import SnowballStemmer # For stemming the sentence
from contractions import contractions_dict # to solve contractions
from autocorrect import Speller #correcting the spellings
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('stopwords')

#Libraries for general purpose
import matplotlib.pyplot as plt
import seaborn as sns
#Data preprocessing
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
# from imblearn.over_sampling import RandomOverSampler
#Naive Bayes
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
import numpy as np
import pandas as pd

df = pd.read_csv("cyberbullying.csv")
df.drop(df[df['cyberbullying_type'] == 'other_cyberbullying'].index, inplace = True)
# Renaming Categories
df = df.rename(columns={'tweet_text': 'text', 'cyberbullying_type': 'sentiment'})
df["sentiment"].replace({"religion": 1, "age": 2, "gender": 3, "ethnicity": 4,"not_cyberbullying":5}, inplace=True)
sentiments = ["religion","age","gender","ethnicity","not bullying"]
import re, string
import nltk
from nltk.stem import WordNetLemmatizer,PorterStemmer
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))
import demoji
def remove_emojis(text):
    return demoji.replace(text, '')
#Remove punctuations, links, stopwords, mentions and \r\n new line characters
def strip_all_entities(text): 
    text = text.replace('\r', '').replace('\n', ' ').lower() #remove \n and \r and lowercase
    text = re.sub(r"(?:\@|https?\://)\S+", "", text) #remove links and mentions
    text = re.sub(r'[^\x00-\x7f]',r'', text) #remove non utf8/ascii characters such as '\x9a\x91\x97\x9a\x97'
    # banned_list= string.punctuation
    # table = str.maketrans('', '', banned_list)
    # text = text.translate(table)
    text = ''.join(filter(lambda x: x.isalpha() or x.isdigit() or x.isspace(), text))
    text = [word for word in text.split() if word not in stop_words]
    text = ' '.join(text)
    text =' '.join(word for word in text.split() if len(word) < 14) # remove words longer than 14 characters
    return text
def decontract(text):
    text = re.sub(r"can\'t", "can not", text)
    text = re.sub(r"n\'t", " not", text)
    text = re.sub(r"\'re", " are", text)
    text = re.sub(r"\'s", " is", text)
    text = re.sub(r"\'d", " would", text)
    text = re.sub(r"\'ll", " will", text)
    text = re.sub(r"\'t", " not", text)
    text = re.sub(r"\'ve", " have", text)
    text = re.sub(r"\'m", " am", text)
    return text

#clean hashtags at the end of the sentence, and keep those in the middle of the sentence by removing just the "#" symbol
def clean_hashtags(tweet):
    new_tweet = " ".join(word.strip() for word in re.split('#(?!(?:hashtag)\b)[\w-]+(?=(?:\s+#[\w-]+)*\s*$)', tweet)) #remove last hashtags
    new_tweet2 = " ".join(word.strip() for word in re.split('#|_', new_tweet)) #remove hashtags symbol from words in the middle of the sentence
    return new_tweet2

#Filter special characters such as "&" and "$" present in some words
def filter_chars(a):
    sent = []
    for word in a.split(' '):
        if ('$' in word) | ('&' in word):
            sent.append('')
        else:
            sent.append(word)
    return ' '.join(sent)

#Remove multiple sequential spaces
def remove_mult_spaces(text):
    return re.sub("\s\s+" , " ", text)

#Stemming
def stemmer(text):
    tokenized = nltk.word_tokenize(text)
    ps = PorterStemmer()
    return ' '.join([ps.stem(words) for words in tokenized])
#Lemmatization 
def lemmatize(text):
    tokenized = nltk.word_tokenize(text)
    lm = WordNetLemmatizer()
    return ' '.join([lm.lemmatize(words) for words in tokenized])

#Then we apply all the defined functions in the following order
def preprocess(text):
    text = remove_emojis(text)
    text = decontract(text)
    text = strip_all_entities(text)
    text = clean_hashtags(text)
    text = filter_chars(text)
    text = remove_mult_spaces(text)
    text = stemmer(text)
    return text
texts_cleaned = []
for t in df.text:
    texts_cleaned.append(preprocess(t))
print("clean text obtained")
df['text_clean'] = texts_cleaned
df.drop_duplicates("text_clean", inplace=True)
text_len = []
for text in df.text_clean:
    tweet_len = len(text.split())
    text_len.append(tweet_len)

df['text_len'] = text_len
df = df[df['text_len'] > 3]
df = df[df['text_len'] < 100]

from sklearn.preprocessing import LabelEncoder

lenc = LabelEncoder()
df.sentiment = lenc.fit_transform(df.sentiment)

for c in range(len(lenc.classes_)):
    string = ""
    for i in df[df.sentiment == c].text_clean.values:
        string = string + " " + i.strip()
from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.pipeline import Pipeline


tfidf = TfidfTransformer()
clf = CountVectorizer()
print("running tfid transformer")
X_cv =  clf.fit_transform(df['text_clean'])

tf_transformer = TfidfTransformer(use_idf=True).fit(X_cv)
X_tf = tf_transformer.transform(X_cv)
from sklearn.model_selection import train_test_split
# train and test
X_train, X_test, y_train, y_test = train_test_split(X_tf, df['sentiment'], test_size=0.20, stratify=df['sentiment'], random_state=42)
import threadpoolctl
from imblearn.over_sampling import SMOTE
vc = y_train.value_counts()
while (vc[0] != vc[4]) or (vc[0] !=  vc[2]) or (vc[0] !=  vc[3]) or (vc[0] !=  vc[1]):
    smote = SMOTE(sampling_strategy='minority')
    X_train, y_train = smote.fit_resample(X_train, y_train)
    vc = y_train.value_counts()

y_train.value_counts()
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
rf_clf = RandomForestClassifier()
rf_clf.fit(X_train, y_train)
rforest_pred = rf_clf.predict(X_test)
rforest_acc = accuracy_score(rforest_pred, y_test)
print("Test accuracy: {:.2f}%".format(rforest_acc*100))
def custom_input_prediction(text):
    t=text
    text = preprocess(text)
    text = [text]
    text = clf.transform(text)
    predict = rf_clf.predict(text)
    print(predict)
    word_list=['horrible jerk', 'cheat','beat you', 'hit','clever','rude', 'failure', 'rat', 'scoundrel', 'vulture', 'villain', 'vulgar', 'sinister', 'lame','beat', 'disgusting', 'worthless', 'unwanted', 'creeper', 'miserable', 'kill', 'backstabber', 'delusion', 'menace', 'fat', 'abuser', 'obnoxious', 'creep', 'stupid', 'whore', 'stalker', 'horrible', 'idiot', 'ignorant', 'nobody wants you', 'dumb', 'vile', 'die in a fire', 'immoral', 'die', 'slut', 'sissy', 'thief', 'nobody', 'insane', 'criminal', 'likes', 'wretched', 'freak', 'repugnant', 'geek', 'asshole', 'lousy', 'deadbeat', 'nerd', 'wretch', 'pest', 'two faced', 'coward', 'pathetic', 'inferior', 'pervert', 'get lost', 'hopeless', 'hater', 'fag', 'scum', 'crybaby', 'slob', 'bigot', 'yourself', 'fatty', 'douche', 'trash', 'annoying', 'pig', 'away', 'you', 'terrible', 'moron', 'go', 'shameless', 'waste of space', 'kill yourself', 'incompetent', 'mean', 'revolting', 'toxic', 'dumbass', 'garbage', 'wicked', 'jealous', 'deceiver', 'ugly', 'repulsive', 'disgrace', 'maniac', 'nuisance', 'dangerous', 'bad', 'troublemaker', 'lunatic', 'fatso', 'swine', 'sleazy', 'gross', 'defective', 'useless', 'vicious', 'wacko', 'slap', 'racist', 'zombie', 'jerk', 'hate', 'gay', 'weirdo', 'yuck', 'sick', 'retard', 'liar', 'psycho', 'bitch', 'snake', 'fake', 'cursed', 'you-suck', 'hideous', 'traitor', 'bully', 'evil', 'loser', 'burden', 'homo', 'despise', 'twisted', 'fool']
    print("reach")
    if(predict == 4):
        temp=preprocess(t)
        temp=temp.split(' ')
        ans=set(temp).intersection(word_list)
        if ans:
            predict=5
    interpretations = {
        0:"religion",
        1:"age",
        2:"Gender",
        3:"ethnicity",
        4:"not_cyberbullying",
        5:"other_cyberbullying"
    }
    for i in interpretations.keys():
        if i == predict:
            return interpretations[i]