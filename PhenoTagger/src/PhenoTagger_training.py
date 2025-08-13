import os
import argparse
import datetime
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau
from nn_model import bioTag_BERT
from ml_ner import ml_intext
from dic_ner import dic_ont
from tagging_text import bioTag_ml
from evaluate import general_corpus
import numpy as np

# def visualize_sample_prediction(model, sample_x, epoch_num):
#     logits = model.predict(sample_x)  # shape: (1, num_classes)
#     print("logits.shape:", logits.shape)

#     probs = tf.nn.softmax(logits, axis=-1).numpy()  # shape: (1, num_classes)
#     print("probs.shape:", probs.shape)

#     confidences = probs[0]
#     print("Top 10 probabilities:", confidences[:10])
#     print("Max:", np.max(confidences), "Min:", np.min(confidences), "Mean:", np.mean(confidences))

#     plt.figure(figsize=(12, 4))
#     plt.plot(confidences, label='Probability per HP ID')
#     plt.title(f"Prediction Confidence over HP IDs (Epoch {epoch_num})")
#     plt.xlabel("HP ID Index")
#     plt.ylabel("Confidence")
#     plt.ylim(0, 1)
#     plt.grid(True)
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(f"confidence_epoch_{epoch_num}.png")
#     plt.close()
#     print(f">>> Confidence plot saved: confidence_epoch_{epoch_num}.png")




# GPU configuration
gpu = tf.config.list_physical_devices('GPU')
print("Num GPUs Available: ", len(gpu))
if len(gpu) > 0:
    tf.config.experimental.set_memory_growth(gpu[0], True)


# Dev evaluation
def run_dev(files, biotag_dic, nn_model):
    with open(files['devfile'], 'r', encoding='utf-8') as fin:
        all_dev = fin.read().strip().split('\n\n')
    with open(files['devout'], 'w', encoding='utf-8') as dev_out:
        for doc_dev in all_dev:
            lines = doc_dev.split('\n')
            pmid = lines[0]
            with tf.device('/CPU:0'):
                dev_result = bioTag_ml(lines[1], nn_model, onlyLongest=True, Threshold=0.95)
            dev_out.write(pmid + '\n' + lines[1] + '\n')
            for ele in dev_result:
                dev_out.write(f"{ele[0]}\t{ele[1]}\t{lines[1][int(ele[0]):int(ele[1])]}\t{ele[2]}\t{ele[3]}\n")
            dev_out.write('\n')
    ave_f = general_corpus(files['devout'], files['devfile'])
    return ave_f


# Main training logic
def BERT_training(trainfiles, vocabfiles, modelfile, EPOCH=30):
    bert_model = bioTag_BERT(vocabfiles)

    trainfile = trainfiles['trainfile']
    train_set, train_label = ml_intext(trainfile)

    train_x, train_y = bert_model.rep.load_data(train_set, train_label,
                                                word_max_len=bert_model.maxlen,
                                                training=True)
    # print(train_x)
    # print(type(train_x))
    # if isinstance(train_x, (list, tuple)):
    #     print(len(train_x))
    #      for i, x in enumerate(train_x):
    #         print(f"train_x[{i}] shape: {x.shape}")
    # else:
    #     print(train_x.shape)

    initial_lr = 5e-5
    optimizer = Adam(learning_rate=initial_lr)

    lr_scheduler = ReduceLROnPlateau(
        monitor='loss', factor=0.5, patience=1, verbose=1,
        min_lr=1e-6
    )
   
    bert_model.model.compile(optimizer=optimizer,
                             loss='sparse_categorical_crossentropy',
                             metrics=['accuracy'])

    bert_model.model.summary()

    if os.path.exists(modelfile):
        print(f"Loading existing weights from {modelfile}")
        bert_model.model.load_weights(modelfile)

    # Load ontology dictionary
    ontfiles = {
        'dic_file': '../dict/noabb_lemma.dic',
        'word_hpo_file': '../dict/word_id_map.json',
        'hpo_word_file': '../dict/id_word_map.json'
    }
    biotag_dic= dic_ont(ontfiles)

    max_dev = 0.0
    max_dev_epoch = 0
    Dev_ES = trainfiles['devfile'] != 'none'

    for i in range(EPOCH):
        print(f'epoch: {i}')

        bert_model.model.fit(
            train_x, train_y,
            batch_size=32,
            epochs=1,
            verbose=2,
            callbacks=[lr_scheduler]
        )

        #visualize_sample_prediction(bert_model.model, [train_x[0][0:1], train_x[1][0:1], train_x[2][0:1]], epoch_num=i)

        if i < 100:
            continue

        if Dev_ES:
            print('............dev evaluation..........')
            dev_ave_f = run_dev(trainfiles, biotag_dic, bert_model)

            if dev_ave_f > max_dev:
                max_dev = dev_ave_f
                max_dev_epoch = i
                bert_model.model.save_weights(f"{modelfile}_best.h5")
                print(f"max_dev_f={max_dev/2:.4f} at epoch {max_dev_epoch}")
                print('The model has saved.')

    bert_model.model.save_weights(f"{modelfile}_final.h5")
    print('The model has saved.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train PhenoTagger BioFormer model')
    parser.add_argument('--trainfile', '-t', default='../data/newhpo_train_data/distant_train.conll')
    parser.add_argument('--devfile', '-d', default='none')
    parser.add_argument('--modeltype', '-m', default='bioformer')
    parser.add_argument('--output', '-o', default='../newmodels/')
    args = parser.parse_args()

    if not os.path.exists(args.output):
        os.makedirs(args.output)

    if args.modeltype == 'bioformer':
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/bioformer-cased-v1.0/',
            'lowercase': False
        }

        trainfiles = {
            'trainfile': args.trainfile,
            'devfile': args.devfile,
            'devout': os.path.join(args.output, 'bioformer_dev_temp.tsv')
        }

        modelfile = os.path.join(args.output, 'bioformer_PT_v1.2.h5')
        BERT_training(trainfiles, vocabfiles, modelfile, EPOCH=30)
