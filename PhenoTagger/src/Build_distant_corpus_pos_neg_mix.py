# -*- coding: utf-8 -*- 
import os
import argparse
import json
import numpy as np
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.corpus import wordnet

np.random.seed(123)

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()

def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R') or treebank_tag == 'IN':
        return wordnet.ADV
    else:
        return wordnet.NOUN

def pun_filter(temp_entity):
    pun_list1 = ['.', '!', ';', ':', '?', '(', ')', '[', ']', '{', '}']
    pun_list2 = [',', '-', '/']
    if (temp_entity[1].split('\t')[0] in pun_list2) or (temp_entity[-1].split('\t')[0] in pun_list2):
        return 1
    for ele in temp_entity[1:]:
        if ele.split('\t')[0] in pun_list1:
            return 1
    return 0

def pos_filter(temp_entity):
    pos_list = ['IN', 'DT', 'CC', 'O', 'MD', 'EX', 'POS', 'WDT', 'WP', 'WP$', 'WRB', 'TO', 'PRP', 'PRP$']
    verb_word = ['is', 'are', 'was', 'were', 'had', 'have', 'has', 'be', 'been', 'also']
    token_s = temp_entity[1].split('\t')[0]
    token_e = temp_entity[-1].split('\t')[0]
    pos_s = temp_entity[1].split('\t')[3]
    pos_e = temp_entity[-1].split('\t')[3]
    if token_s in verb_word or token_e in verb_word:
        return 1
    if pos_s in pos_list or pos_e in pos_list:
        return 1
    return 0

def train_neg(negfile, num, hpo_dic, outpath):
    with open(negfile, 'r', encoding='utf-8', errors='replace') as fin:
        all_text = fin.read().split()

    with open(os.path.join(outpath, 'fine_tune_train_neg_full.conll'), 'w', encoding='utf-8') as fout:
        indices = np.random.choice(len(all_text), num * 100)
        lengths = np.random.randint(1, 10, num * 100)
        neg_num = 0
        i = 0
        while neg_num < num and i < len(indices):
            negative_text = ' '.join(all_text[indices[i]:indices[i] + lengths[i]])
            tokens = word_tokenize(negative_text.strip().lower().replace('-', ' - ').replace('/', ' / '))
            negative_text = ' '.join(tokens)
            i += 1

            if negative_text not in hpo_dic:
                temp_out = ['HP:None\t' + negative_text]
                token_pos = nltk.pos_tag(tokens)
                for token in token_pos:
                    lemma = lemmatizer.lemmatize(token[0], get_wordnet_pos(token[1]))
                    stem = stemmer.stem(token[0])
                    temp_out.append(f"{token[0]}\t{lemma}\t{stem}\t{token[1]}\tB\tB")

                if not pun_filter(temp_out) and not pos_filter(temp_out):
                    neg_num += 1
                    fout.write('\n'.join(temp_out) + '\n\n')

def combine_pos_neg(posfile, outpath):
    with open(posfile, 'r', encoding='utf-8') as fin_pos, \
         open(os.path.join(outpath, 'fine_tune_train_neg_full.conll'), 'r', encoding='utf-8') as fin_neg, \
         open(os.path.join(outpath, 'fine_tune_train_full.conll'), 'w', encoding='utf-8') as fout:

        all_pos = fin_pos.read().strip()
        all_neg = fin_neg.read().strip()
        fout.write(all_pos + '\n\n' + all_neg + '\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Only generate negatives and mix with existing positives')
    parser.add_argument('--dict', '-d', help="the input path of the ontology dictionary", default='../dict2/')
    parser.add_argument('--fileneg', '-f', help="the text file used to generate the negatives", default='../data/mutation_disease/mutation_disease.txt')
    parser.add_argument('--negnum', '-n', help="the number of negatives", type=int, default=50000)
    parser.add_argument('--output', '-o', help="the output folder", default='sifang/finetunedatafull/')
    parser.add_argument('--posfile', '-p', help="path to your existing positive file", default='../data/106_train_data/fine_tune_train_pos_full.conll')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    with open(os.path.join(args.dict, 'noabb_lemma.dic'), 'r', encoding='utf-8') as fin_dic:
        hpo_dic = fin_dic.read().strip().split('\n')

    print('Generating training negatives...')
    train_neg(args.fileneg, args.negnum, hpo_dic, args.output)
    print('Done.')

    print('Combining with positive file...')
    combine_pos_neg(args.posfile, args.output)
    print('Final dataset saved to:', os.path.join(args.output, 'distant_train.conll'))
