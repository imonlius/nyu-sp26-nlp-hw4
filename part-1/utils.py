import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.

def get_synonym(word):
    synsets = wordnet.synsets(word.lower())
    if len(synsets) == 0:
        return word
    synonyms = wordnet.synsets(word.lower())[0].lemmas()
    candidates = [syn for syn in synonyms]
    if len(candidates) == 1:
        return word
    rand_syn = random.choice(candidates)
    return rand_syn.name().replace('_', ' ')

def typoify_char(char):
    nearby_keys = {
        'q': ['w', 'a', 's', '1', '2'],
        'w': ['q', 'e', 'a', 's', '1', '2'],
        'e': ['w', 'r', 's', 'd', 'f', '3'],
        'r': ['e', 't', 'd', 'f', '4', '5', 'g'],
        't': ['r', 'y', 'f', 'g', '5', '6'],
        'y': ['t', 'u', 'g', 'h', '6', '7'],
        'u': ['y', 'i', 'h', 'j', '7', '8'],
        'i': ['u', 'o', 'j', 'k', '8', '9', '1'],
        'o': ['i', 'p', 'k', 'l', '8', '9', '0'],
        'p': ['o', 'l', '9', '0'],
        'a': ['q', 'w', 's', 'z', '8'],
        's': ['a', 'w', 'e', 'd', 'z', 'x'],
        'd': ['s', 'e', 'r', 'f', 'x', 'c'],
        'f': ['d', 'r', 't', 'g', 'c', 'v'],
        'g': ['f', 't', 'y', 'h', 'v', 'b'],
        'h': ['g', 'y', 'u', 'j', 'b', 'n'],
        'j': ['h', 'u', 'i', 'k', 'n', 'm'],
        'k': ['j', 'i', 'o', 'l', 'm'],
        'l': ['k', 'o', 'p'],
        'z': ['a', 's', 'x'],
        'x': ['z', 's', 'd', 'c'],
        'c': ['x', 'd', 'f', 'v'],
        'v': ['c', 'f', 'g', 'b'],
        'b': ['v', 'g', 'h', 'n'],
        'n': ['b', 'h', 'j', 'm'],
        'm': ['n', 'j', 'k'],
    }
    if char in nearby_keys:
        return random.choice(nearby_keys[char.lower()] + [char + char])
    else:
        return random.choice([char, char+char])

def mashify(word, p=0.05):
    for i in range(len(word) - 1):
        if random.random() < p:
            word = word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word
    

def typoify(word, typo_prob=0.03):
    new_word = "".join(typoify_char(char) if random.random() < typo_prob 
                       else char for char in word)
    return new_word

def repeat_words(words, p=0.01):
    new_words = []
    for word in words:
        if random.random() < p:
            new_words.append(word)
        new_words.append(word)
    return new_words

def forget_spaces(words, p=0.1):
    new_words = []
    i = 0
    while i < len(words):
        if random.random() < p and i+1 < len(words):
            new_words.append(words[i] + words[i+1])
            i += 2
        else:
            new_words.append(words[i])
            i += 1
    return new_words
    
def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation
    prob = 0.3
    syn_prob = 0.1

    new_words = [get_synonym(word) if random.random() < syn_prob else word for word in example["text"].lower().split()]
    new_words = repeat_words(example["text"].lower().split())
    new_words = forget_spaces(new_words)
    new_words = [typoify(word) if random.random() < prob else word for word in new_words]
    
    # print("Le text", example["text"])
    # print("Les tokens", all_words)
    # new_words = [get_synonym(word) if len(word) > 3 and random.random() < prob
    #              else word for word in all_words]
    example["text"] = mashify(" ".join(new_words))
    return example