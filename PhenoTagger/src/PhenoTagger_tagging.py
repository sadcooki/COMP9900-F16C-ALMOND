# -*- coding: utf-8 -*-
import argparse
from nn_model import bioTag_CNN, bioTag_BERT
from dic_ner import dic_ont
from tagging_text import bioTag
from negbio2.negbio_run import negbio_load, negbio_main
import os
import time
import json
import re
import bioc
import tensorflow as tf

# Initialize GPU
gpu = tf.config.list_physical_devices('GPU')
print("Num GPUs Available: ", len(gpu))
if len(gpu) > 0:
    tf.config.experimental.set_memory_growth(gpu[0], True)

# Negbio global variables to avoid duplicate loading
pipeline = None
argv = None

def PubTator_Converter(infile, outfile, biotag_dic, nn_model, para_set):
    with open(infile, 'r', encoding='utf-8') as fin, open(outfile, 'w', encoding='utf8') as fout:
        title = ''
        abstract = ''
        for line in fin:
            line = line.rstrip()
            p_title = re.compile('^([0-9]+)\|t\|(.*)$')
            p_abstract = re.compile('^([0-9]+)\|a\|(.*)$')
            if p_title.search(line):
                m = p_title.match(line)
                pmid = m.group(1)
                title = m.group(2)
                fout.write(pmid + "|t|" + title + "\n")
            elif p_abstract.search(line):
                m = p_abstract.match(line)
                pmid = m.group(1)
                abstract = m.group(2)
                fout.write(pmid + "|a|" + abstract + "\n")
            else:
                intext = title + ' ' + abstract
                tag_result = bioTag(intext, biotag_dic, nn_model,
                                    onlyLongest=para_set['onlyLongest'],
                                    abbrRecog=para_set['abbrRecog'],
                                    Threshold=para_set['ML_Threshold'])
                for ele in tag_result:
                    start, last, id, score = ele
                    mention = intext[int(start):int(last)]
                    fout.write(pmid + "\t" + str(start) + "\t" + str(last) + "\t" +
                               mention + "\tPhenotype\t" + id + "\t" + score + "\n")
                fout.write('\n')
                title = ''
                abstract = ''

def BioC_Converter(infile, outfile, biotag_dic, nn_model, para_set):
    with open(infile, 'r', encoding='utf-8') as fin, open(outfile, 'w', encoding='utf8') as fout:
        collection = bioc.load(fin)
        for document in collection.documents:
            mention_num = 0
            for passage in document.passages:
                passage_offset = passage.offset if passage.offset is not None else 0
                if passage.text:  # Normal passage structure
                    tag_result = bioTag(passage.text, biotag_dic, nn_model,
                                        onlyLongest=para_set['onlyLongest'],
                                        abbrRecog=para_set['abbrRecog'],
                                        Threshold=para_set['ML_Threshold'])
                    for ele in tag_result:
                        bioc_note = bioc.BioCAnnotation()
                        bioc_note.id = str(mention_num)
                        mention_num += 1
                        bioc_note.infons['identifier'] = ele[2]
                        bioc_note.infons['type'] = "Phenotype"
                        bioc_note.infons['score'] = ele[3]
                        start, last = int(ele[0]), int(ele[1])
                        loc = bioc.BioCLocation(offset=str(passage_offset + start), length=str(last - start))
                        bioc_note.locations.append(loc)
                        bioc_note.text = passage.text[start:last]
                        passage.annotations.append(bioc_note)

                elif passage.sentences:  # Nested sentence structure
                    for sentence in passage.sentences:
                        sentence_offset = sentence.offset
                        text = sentence.text
                        tag_result = bioTag(text, biotag_dic, nn_model,
                                            onlyLongest=para_set['onlyLongest'],
                                            abbrRecog=para_set['abbrRecog'],
                                            Threshold=para_set['ML_Threshold'])
                        for ele in tag_result:
                            bioc_note = bioc.BioCAnnotation()
                            bioc_note.id = str(mention_num)
                            mention_num += 1
                            bioc_note.infons['identifier'] = ele[2]
                            bioc_note.infons['type'] = "Phenotype"
                            bioc_note.infons['score'] = ele[3]
                            start, last = int(ele[0]), int(ele[1])
                            loc = bioc.BioCLocation(offset=str(sentence_offset + start), length=str(last - start))
                            bioc_note.locations.append(loc)
                            bioc_note.text = text[start:last]
                            sentence.annotations.append(bioc_note)

        bioc.dump(collection, fout, pretty_print=True)

def PubTator_negbio(pipeline, argv, infile, outpath):
    with open(infile, 'r', encoding='utf-8') as fin:
        all_in = fin.read().strip().split('\n\n')

    collection = bioc.BioCCollection()
    for doc in all_in:
        lines = doc.split('\n')
        seg1 = lines[0].split('|t|')
        pmid = seg1[0]
        seg2 = lines[1].split('|a|')
        text_in = seg1[1] + ' ' + seg2[1]

        document = bioc.BioCDocument()
        document.id = pmid

        passage = bioc.BioCPassage()
        passage.offset = 0
        passage.text = text_in.strip()
        document.add_passage(passage)

        mention_num = 0
        for i in range(2, len(lines)):
            ele = lines[i].split('\t')
            bioc_node = bioc.BioCAnnotation()
            bioc_node.id = str(mention_num)
            bioc_node.infons['identifier'] = ele[5]
            bioc_node.infons['type'] = "Phenotype"
            bioc_node.infons['score'] = ele[6]
            start, last = int(ele[1]), int(ele[2])
            loc = bioc.BioCLocation(offset=str(passage.offset + start), length=str(last - start))
            bioc_node.locations.append(loc)
            bioc_node.text = passage.text[start:last]
            passage.annotations.append(bioc_node)
            mention_num += 1

        collection.add_document(document)

    with open(outpath + 'tmp.xml', 'w') as fp:
        bioc.dump(collection, fp)

    # Run NegBio
    negbio_main(pipeline, argv, outpath + 'tmp.xml', outpath)

    # Convert back to PubTator
    with open(outpath + 'tmp.neg2.xml', 'r', encoding='utf-8') as fin:
        collection = bioc.load(fin)

    neg2_results = {}
    for document in collection.documents:
        pmid = document.id
        _mention = {}
        for passage in document.passages:
            for ann in passage.annotations:
                if 'uncertainty' in ann.infons:
                    _mention[ann.id] = 'uncertainty'
                elif 'negation' in ann.infons:
                    _mention[ann.id] = 'negation'
                else:
                    _mention[ann.id] = 'positive'
        neg2_results[pmid] = _mention

    with open(infile, 'r', encoding='utf-8') as fin:
        all_in = fin.read().strip().split('\n\n')

    seg = infile.split('.')
    with open('.'.join(seg[:-1]) + '.neg2.' + seg[-1], 'w', encoding='utf-8') as fout:
        for doc in all_in:
            lines = doc.split('\n')
            fout.write(lines[0] + '\n' + lines[1] + '\n')
            for i, line in enumerate(lines[2:]):
                seg = line.split('\t')
                fout.write(line + '\t' + neg2_results[seg[0]][str(i)] + '\n')
            fout.write('\n')

    os.remove(outpath + 'tmp.xml')
    os.remove(outpath + 'tmp.neg2.xml')


def phenotagger_tag(infolder, para_set, outfolder):
    global pipeline, argv

    ontfiles = {
        'dic_file': '../dict/noabb_lemma.dic',
        'word_hpo_file': '../dict/word_id_map.json',
        'hpo_word_file': '../dict/id_word_map.json'
    }

    if para_set['model_type'] == 'cnn':
        vocabfiles = {
            'w2vfile': '../models/bio_embedding_intrinsic.d200',
            'charfile': '../dict/char.vocab',
            'labelfile': '../dict/lable.vocab',
            'posfile': '../dict/pos.vocab'
        }
        modelfile = '../models/cnn_hpo_v1.1.h5'

    elif para_set['model_type'] == 'bioformer':
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/bioformer-cased-v1.0/',
            'lowercase': False
        }
        modelfile = '../models/bioformer_PT_v1.2.h5'

    elif para_set['model_type'] == 'pubmedbert':
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext/',
            'lowercase': True
        }
        modelfile = '../models/pubmedbert_PT_v1.2.h5'

    else:
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/biobert-base-cased-v1.2/',
            'lowercase': False
        }
        modelfile = '../models/biobert-PT.h5'

    biotag_dic = dic_ont(ontfiles)

    if para_set['model_type'] == 'cnn':
        nn_model = bioTag_CNN(vocabfiles)
        nn_model.load_model(modelfile)
    else:
        nn_model = bioTag_BERT(vocabfiles)
        nn_model.load_model(modelfile)

    if para_set['negation'] and pipeline is None:
        pipeline, argv = negbio_load()

    print("begin tagging........")
    start_time = time.time()
    filenames = os.listdir(infolder)
    for idx, filename in enumerate(filenames):
        print(f"Processing: {round(idx * 100 / len(filenames))}%", end="\r")
        with open(os.path.join(infolder, filename), 'r', encoding='utf-8') as fin:
            first_line = fin.readline()
            format = "PubTator" if "|" in first_line else "BioC"

        input_path = os.path.join(infolder, filename)
        output_path = os.path.join(outfolder, filename)

        if format == "PubTator":
            PubTator_Converter(input_path, output_path, biotag_dic, nn_model, para_set)
            if para_set['negation']:
                PubTator_negbio(pipeline, argv, output_path, outfolder)
        else:
            BioC_Converter(input_path, output_path, biotag_dic, nn_model, para_set)
            if para_set['negation']:
                negbio_main(pipeline, argv, output_path, outfolder)

    print("tag done:", time.time() - start_time)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--infolder', '-i', default='../example/GSC_input/', help="input folder path")
    parser.add_argument('--outfolder', '-o', default='../example/output2/', help="output folder path")
    args = parser.parse_args()

    if not os.path.exists(args.outfolder):
        os.makedirs(args.outfolder)

    para_set = {
        'model_type': 'pubmedbert',
        'onlyLongest': True,
        'abbrRecog': True,
        'negation': True,
        'ML_Threshold': 0.95
    }

    phenotagger_tag(args.infolder, para_set, args.outfolder)
    print('The results are in', args.outfolder)
