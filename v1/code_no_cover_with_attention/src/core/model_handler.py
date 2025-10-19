'''
Created on Oct, 2019

@author: hugo

'''
import os
import time
import json

import torch
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
import numpy as np
from .model import Model, evaluate_predictions
from .utils.data_utils import prepare_datasets, DataStream, vectorize_input,Sequence
from .utils.seq_data_utils import prepare_datasets as seq_prepare_datasets
from .utils.seq_data_utils import DataStream as SeqDataStream
from .utils.seq_data_utils import vectorize_input as seq_vectorize_input
from .utils import Timer, DummyLogger, AverageMeter,AverageMeter
from .utils import constants as Constants


class ModelHandler(object):
    """High level model_handler that trains/validates/tests the network,
    tracks and logs metrics.
    """
    def __init__(self, config):
        # Evaluation Metrics:
        self._train_loss = AverageMeter()
        self._dev_loss = AverageMeter()
        self._train_metrics = {
            'Bleu_1': AverageMeter(),
            'Bleu_2': AverageMeter(),
            'Bleu_3': AverageMeter(),
            'Bleu_4': AverageMeter(),
            'ROUGE_L': AverageMeter(),
            'Semantic_Sim': AverageMeter()  # اضافه کردن Semantic_Sim
        }
        self._dev_metrics = {
            'Bleu_1': AverageMeter(),
            'Bleu_2': AverageMeter(),
            'Bleu_3': AverageMeter(),
            'Bleu_4': AverageMeter(),
            'ROUGE_L': AverageMeter(),
            'Semantic_Sim': AverageMeter()  # اضافه کردن Semantic_Sim
        }

        self.logger = DummyLogger(config, dirname=config['out_dir'], pretrained=config['pretrained'])
        self.dirname = self.logger.dirname
        if not config['no_cuda'] and torch.cuda.is_available():
            print('[ Using CUDA ]')
            self.device = torch.device('cuda' if config['cuda_id'] < 0 else 'cuda:%d' % config['cuda_id'])
            cudnn.benchmark = True
        else:
            self.device = torch.device('cpu')
        config['device'] = self.device

        # Load BERT featrues
        if config['use_bert']:
            from pytorch_pretrained_bert import BertTokenizer
            from pytorch_pretrained_bert.modeling import BertModel
            print('[ Using pretrained BERT features ]')
            bert_tokenizer = BertTokenizer.from_pretrained(config['bert_model'], do_lower_case=True)
            self.bert_model = BertModel.from_pretrained(config['bert_model']).to(self.device)
            config['bert_model'] = self.bert_model
            if not config.get('finetune_bert', None):
                print('[ Fix BERT layers ]')
                self.bert_model.eval()
                for param in self.bert_model.parameters():
                    param.requires_grad = False
            else:
                print('[ Finetune BERT layers ]')
        else:
            bert_tokenizer = None
            self.bert_model = None

        # Prepare datasets
        if config['model_name'] == 'seq2seq':
            datasets = seq_prepare_datasets(config)
            data_stream = SeqDataStream
            self.vectorize_input = seq_vectorize_input
        else:
            datasets = prepare_datasets(config)#it is still the original form not ebedding
            data_stream = DataStream
            self.vectorize_input = vectorize_input
            # with open("dataset.txt", "a", encoding='utf-8') as f:
            #
            #         for instance in datasets["train"]:
            #             graph_seq, out_seq, answers = instance
            #
            #             # Graph Sequence: print its graph dict
            #             f.write("Graph Sequence:\n")
            #             for k, v in graph_seq.graph.items():
            #                 f.write(f"  {k}: {v}\n")
            #
            #             # Output Sequence: print words
            #             f.write("Output Sequence:\n")
            #             f.write(f"  {out_seq.words}\n")
            #
            #             # Answers: list of Sequences
            #             f.write("Answers:\n")
            #             for ans in answers:
            #                 f.write(f"  {ans.words}\n")
            #
            #             f.write("\n")




        train_set = datasets['train']
        dev_set = datasets['dev']
        test_set = datasets['test']

        # Initialize the QA model
        self._n_train_examples = 0
        self.model = Model(config, train_set)
        self.model.network = self.model.network.to(self.device)
        # with open("network.txt", "a", encoding='utf-8') as f:
        #     f.write(str(self.model.network))


        if train_set:
            self.train_loader = data_stream(train_set, self.model.vocab_model.word_vocab, self.model.vocab_model.node_vocab, self.model.vocab_model.node_type_vocab, self.model.vocab_model.edge_type_vocab, config=config,
                 isShuffle=True, isLoop=True, isSort=True, ext_vocab=config['pointer'], bert_tokenizer=bert_tokenizer)
            # with open("../train_loader.txt", "a", encoding='utf-8') as f:
            #     f.write(
            #         f"DataStream: {self.train_loader.num_instances} instances, {self.train_loader.num_batch} batches\n")
            #
            #     for i, batch in enumerate(self.train_loader.batches):
            #         f.write(f"\n=== Batch {i} ===\n")
            #         f.write(f"Batch size: {batch.batch_size}\n")
            #         f.write(f"Out Seq Src (texts): {batch.out_seq_src}\n")
            #         f.write(f"Out Seq Lens: {batch.out_seq_lens.tolist()}\n")
            #         f.write(f"Out Seqs (word indices): {batch.out_seqs.tolist()}\n")
            #
            #         if hasattr(batch, "in_graphs"):
            #             if isinstance(batch.in_graphs, dict):
            #                 f.write(f"In Graph keys: {list(batch.in_graphs.keys())}\n")
            #                 for k, v in batch.in_graphs.items():
            #                     if isinstance(v, int):
            #                         f.write(f"  {k}: {v}\n")
            #                     elif isinstance(v, np.ndarray):
            #                         if v.size > 30:
            #                             f.write(f"  {k} (partial): {v.flatten()[:30].tolist()} ... (shape={v.shape})\n")
            #                         else:
            #                             f.write(f"  {k}: {v.tolist()}\n")
            #                     elif isinstance(v, list):
            #                         if isinstance(v[0], np.ndarray):
            #                             f.write(f"  {k} (partial first array): {v[0].tolist()}\n")
            #                         elif "sparse" in str(type(v[0])):
            #                             # It’s a sparse matrix, show a dense slice:
            #                             dense_example = v[0].todense()
            #                             f.write(f"  {k} [0] dense:\n{dense_example}\n")
            #                         else:
            #                             f.write(f"  {k}: {v[:3]} ... (total {len(v)})\n")
            #                     else:
            #                         f.write(f"  {k}: {v}\n")
            #             elif isinstance(batch.in_graphs, list):
            #                 f.write(f"In Graph: {len(batch.in_graphs)} graphs\n")
            #             else:
            #                 f.write(f"In Graphs: {type(batch.in_graphs)}\n")
            #
            #
            #         if hasattr(batch, "answers"):
            #             f.write(f"Answers (word indices): {batch.answers.tolist()}\n")
            #             f.write(f"Answer Lens: {batch.answer_lens.tolist()}\n")
            #             f.write(f"Num Answers: {batch.num_answers.tolist()}\n")


        else:
            self.train_loader = None

        if dev_set:
            self.dev_loader = data_stream(dev_set, self.model.vocab_model.word_vocab, self.model.vocab_model.node_vocab, self.model.vocab_model.node_type_vocab, self.model.vocab_model.edge_type_vocab, config=config,
                 isShuffle=False, isLoop=True, isSort=True, ext_vocab=config['pointer'], bert_tokenizer=bert_tokenizer)
            self._n_dev_batches = self.dev_loader.get_num_batch()
        else:
            self.dev_loader = None

        if test_set:
            self.test_loader = data_stream(test_set, self.model.vocab_model.word_vocab, self.model.vocab_model.node_vocab, self.model.vocab_model.node_type_vocab, self.model.vocab_model.edge_type_vocab, config=config,
                 isShuffle=False, isLoop=False, isSort=config.get('sort_test_data', True), batch_size=config.get('test_batch_size', config['batch_size']), ext_vocab=config['pointer'], bert_tokenizer=bert_tokenizer)
            self._n_test_batches = self.test_loader.get_num_batch()
            self._n_test_examples = len(test_set)
        else:
            self.test_loader = None

        self.config = self.model.config
        self.is_test = False

    def train(self):
        if self.train_loader is None or self.dev_loader is None:
            print("No training set or dev set specified -- skipped training.")
            return

        self.is_test = False
        timer = Timer("Train")
        if self.config['pretrained']:
            self._epoch = self._best_epoch = self.model.saved_epoch
        else:
            self._epoch = self._best_epoch = 0


        self._best_metrics = {}
        for k in self._dev_metrics:
            self._best_metrics[k] = self._dev_metrics[k].mean()
        self._reset_metrics()

        while self._stop_condition(self._epoch, self.config['patience']):
            self._epoch += 1
            rl_ratio = self.config['rl_ratio'] if self._epoch >= self.config['rl_start_epoch'] else 0
            print('rl_ratio: {}'.format(rl_ratio))

            print("\n>>> Train Epoch: [{} / {}]".format(self._epoch, self.config['max_epochs']))
            self.logger.write_to_file("\n>>> Train Epoch: [{} / {}]".format(self._epoch, self.config['max_epochs']))
            self._run_epoch(self.train_loader, training=True, rl_ratio=rl_ratio, verbose=self.config['verbose'])
            train_epoch_time = timer.interval("Training Epoch {}".format(self._epoch))
            format_str = "Training Epoch {} -- Loss: {:0.5f}".format(self._epoch, self._train_loss.mean())
            format_str += self.metric_to_str(self._train_metrics)
            self.logger.write_to_file(format_str)
            print(format_str)

            print("\n>>> Dev Epoch: [{} / {}]".format(self._epoch, self.config['max_epochs']))
            self.logger.write_to_file("\n>>> Dev Epoch: [{} / {}]".format(self._epoch, self.config['max_epochs']))
            self._run_epoch(self.dev_loader, training=False, verbose=self.config['verbose'])
            timer.interval("Validation Epoch {}".format(self._epoch))
            format_str = "Validation Epoch {} -- Loss: {:0.10f}".format(self._epoch, self._dev_loss.mean())
            format_str += self.metric_to_str(self._dev_metrics)
            self.logger.write_to_file(format_str)
            print(format_str)

            self.model.scheduler.step(self._dev_metrics[self.config['eary_stop_metric']].mean())
            if self._best_metrics[self.config['eary_stop_metric']] <= self._dev_metrics[self.config['eary_stop_metric']].mean():
                self._best_epoch = self._epoch
                for k in self._dev_metrics:
                    self._best_metrics[k] = self._dev_metrics[k].mean()

                if self.config['save_params']:
                    self.model.save(self.dirname, self._epoch)
                    print('Saved model to {}'.format(self.dirname))
                format_str = "!!! Updated: " + self.best_metric_to_str(self._best_metrics)
                self.logger.write_to_file(format_str)
                print(format_str)

            self._reset_metrics()
            if rl_ratio > 0:
                self.config['rl_ratio'] = min(self.config['max_rl_ratio'], self.config['rl_ratio'] ** self.config['rl_ratio_power'])


        timer.finish()
        self.training_time = timer.total

        print("Finished Training: {}".format(self.dirname))
        print(self.summary())
        return self._best_metrics


    def test(self):
        if self.test_loader is None:
            print("No testing set specified -- skipped testing.")
            return

        # Restore best model
        print('Restoring best model')
        self.model.init_saved_network(self.dirname)
        self.model.network = self.model.network.to(self.device)


        self.is_test = True
        self._reset_metrics()
        timer = Timer("Test")
        for param in self.model.network.parameters():
            param.requires_grad = False

        if self.bert_model is not None:
            for param in self.bert_model.parameters():
                param.requires_grad = False
        print('[ Beam size: {} ]'.format(self.config['beam_size']))
        output, gold = self._run_epoch(self.test_loader, training=False, verbose=0,
                                 out_predictions=self.config['out_predictions'])

        timer.finish()
        # Note: corpus-level BLEU computes micro-average
        metrics = evaluate_predictions(gold, output)
        format_str = "[test] | test_exs = {} | step: [{} / {}]".format(
                self._n_test_examples, self._n_test_batches, self._n_test_batches)
        format_str += self.plain_metric_to_str(metrics)
        print(format_str)
        self.logger.write_to_file(format_str)

        # print(self.self_report(self._n_test_batches, 'test'))

        if self.config['out_predictions']:
            out_dir = self.config['out_dir'] if self.config['out_dir'] else self.config['pretrained']
            out_path = os.path.join(out_dir, 'beam_{}_block_ngram_repeat_{}_{}'.format(self.config['beam_size'], self.config['block_ngram_repeat'], Constants._PREDICTION_FILE))
            with open(out_path, 'w', encoding='utf-8', errors='replace') as out_f:
                for line in output:
                    out_f.write(line + '\n')

            with open(os.path.join(out_dir, Constants._REFERENCE_FILE), 'w', encoding='utf-8', errors='replace') as ref_f:
                for line in gold:
                    ref_f.write(line + '\n')
            print('Saved predictions to {}'.format(out_path))

        print("Finished Testing: {}".format(self.dirname))
        self.logger.close()
        return metrics

    def _run_epoch(self, data_loader, training=True, rl_ratio=0, verbose=10, out_predictions=False):
        start_time = time.time()
        mode = "train" if training else ("test" if self.is_test else "dev")

        if training:
            self.model.optimizer.zero_grad()
        output = []
        gold = []
        for step in range(data_loader.get_num_batch()):
            input_batch = data_loader.nextBatch()
        #     with open("debug_nextBatch_output.txt", "a", encoding="utf-8") as f:
        #         f.write("\n=== DEBUG: input_batch ===\n")
        #         f.write(f"batch_size: {input_batch.batch_size}\n")
        #
        #         # Out Seq Src (original text)
        #         f.write(f"out_seq_src (len={len(input_batch.out_seq_src)}):\n")
        #         for i, s in enumerate(input_batch.out_seq_src[:5]):  # show first 5
        #             f.write(f"  [{i}] {s}\n")
        #
        #         # Out Seq Lens
        #         f.write(
        #             f"out_seq_lens: shape={input_batch.out_seq_lens.shape}, values={input_batch.out_seq_lens[:5]}\n")
        #
        #         # Out Seqs (indices)
        #         f.write(f"out_seqs: shape={input_batch.out_seqs.shape}\n")
        #         f.write(f"  first row: {input_batch.out_seqs[0]}\n")
        #
        #         # Instances
        #         f.write(f"instances: len={len(input_batch.instances)}\n")
        #         first_instance = input_batch.instances[0]
        #         f.write(f"  first instance: {first_instance}\n")
        #
        #         # In Graphs keys
        #         f.write(f"in_graphs keys: {list(input_batch.in_graphs.keys())}\n")
        #         for k in input_batch.in_graphs:
        #             v = input_batch.in_graphs[k]
        #             if hasattr(v, 'shape'):
        #                 f.write(f"  {k}: shape={v.shape}\n")
        #             else:
        #                 f.write(f"  {k}: type={type(v)}\n")
        #
        #         # OOV Dict repr
        #         f.write(f"oov_dict: {input_batch.oov_dict}\n")
        #
        #         f.write("\n=== DEBUG: Expanded Instances ===\n")
        #         f.write(f"instances: len={len(input_batch.instances)}\n")
        #
        #         for i, inst in enumerate(input_batch.instances[:3]):  # Show only first 3
        #             f.write(f"  Instance {i}:\n")
        #             if isinstance(inst, list):
        #                 f.write(f"    list of len={len(inst)}\n")
        #                 for j, seq in enumerate(inst):
        #                     f.write(f"      Part {j}:\n")
        #                     if isinstance(seq, Sequence):
        #                         if hasattr(seq, 'graph') and seq.graph:
        #                             f.write(f"        graph keys: {list(seq.graph.keys())}\n")
        #                         else:
        #                             f.write(f"        src: {seq.src}\n")
        #                             f.write(f"        words: {seq.words}\n")
        #                     else:
        #                         f.write(f"        type: {type(seq)} value: {seq}\n")
        #             elif isinstance(inst, Sequence):
        #                 f.write(f"    src: {inst.src}\n")
        #                 f.write(f"    words: {inst.words}\n")
        #             else:
        #                 f.write(f"    type: {type(inst)} value: {inst}\n")
        #
        #         f.write("\n=== DEBUG: OOVDict ===\n")
        #         oov = input_batch.oov_dict
        #         if hasattr(oov, 'word2index'):
        #             f.write(f"  word2index: {list(oov.word2index.items())[:5]}\n")
        #         if hasattr(oov, 'index2word'):
        #             f.write(f"  index2word: {list(oov.index2word.items())[:5]}\n")
        #         if hasattr(oov, 'next_index'):
        #             f.write(f"  next_index: {oov.next_index}\n")
        #         f.write(f"  base_oov_idx: {oov.base_oov_idx}\n")
        #         f.write(f"  ext_vocab_size: {oov.ext_vocab_size}\n")
        #         f.write("\n=== DEBUG: in_graphs Extras ===\n")
        #         f.write(f"  max_num_graph_nodes: {input_batch.in_graphs['max_num_graph_nodes']}\n")
        #
        #         node2edge = input_batch.in_graphs['node2edge']
        #         edge2node = input_batch.in_graphs['edge2node']
        #
        #         f.write(f"  node2edge: type={type(node2edge)}, len={len(node2edge)}\n")
        #         f.write(f"  edge2node: type={type(edge2node)}, len={len(edge2node)}\n")
        #
        #         # Show first graph's matrices
        #         if len(node2edge) > 0:
        #             f.write(f"  node2edge[0]: {node2edge[0]}\n")
        #         if len(edge2node) > 0:
        #             f.write(f"  edge2node[0]: {edge2node[0]}\n")

            x_batch = self.vectorize_input(input_batch, self.config, self.bert_model, training=training, device=self.device)
            # with open("debug_x_batch.txt", "a", encoding="utf-8") as f:
            #     f.write("\n=== DEBUG: x_batch ===\n")
            #     if isinstance(x_batch, dict):
            #         for key, value in x_batch.items():
            #             if hasattr(value, "shape"):
            #                 f.write(f"{key}: shape={value.shape}, dtype={value.dtype}\n")
            #                 if hasattr(value, "device"):
            #                     f.write(f"  device: {value.device}\n")
            #                 # If you want to peek inside:
            #                 try:
            #                     f.write(f"  preview: {value[:3]}\n")
            #                 except Exception:
            #                     pass
            #             elif isinstance(value, (list, tuple)):
            #                 f.write(f"{key}: len={len(value)}\n")
            #                 if len(value) > 0:
            #                     f.write(f"  first item: {value[0]}\n")
            #             else:
            #                 f.write(f"{key}: {value}\n")
            #     else:
            #         f.write(f"x_batch type: {type(x_batch)}\n")
            #         f.write(str(x_batch) + "\n")

            if not x_batch:
                continue  # When there are no examples in the batch

            forcing_ratio = self._set_forcing_ratio(step) if training else 0
            res = self.model.predict(x_batch, step, forcing_ratio=forcing_ratio, rl_ratio=rl_ratio, update=training, out_predictions=out_predictions, mode=mode)

            loss = res['loss']
            metrics = res['metrics']
            self._update_metrics(loss, metrics, x_batch['batch_size'], training=training)

            if training:
                self._n_train_examples += x_batch['batch_size']

            if (verbose > 0) and (step > 0) and (step % verbose == 0):
                summary_str = self.self_report(step, mode)
                self.logger.write_to_file(summary_str)
                print(summary_str)
                print('used_time: {:0.2f}s'.format(time.time() - start_time))

            if mode == 'test' and out_predictions:
                output.extend(res['predictions'])
                gold.extend(x_batch['target_src'])
            # with open("gold_output","a", encoding="utf-8") as f:
            #     f.write(f"this is gold: {str(gold)}\n")
            #     f.write(f"this is output : {str(output)} \n")
        return output, gold

    def self_report(self, step, mode='train'):
        if mode == "train":
            format_str = "[train-{}] step: [{} / {}] | loss = {:0.5f}".format(
                self._epoch, step, self._n_train_batches, self._train_loss.mean())
            format_str += self.metric_to_str(self._train_metrics)
        elif mode == "dev":
            format_str = "[predict-{}] step: [{} / {}] | loss = {:0.5f}".format(
                    self._epoch, step, self._n_dev_batches, self._dev_loss.mean())
            format_str += self.metric_to_str(self._dev_metrics)
        elif mode == "test":
            format_str = "[test] | test_exs = {} | step: [{} / {}]".format(
                    self._n_test_examples, step, self._n_test_batches)
            format_str += self.metric_to_str(self._dev_metrics)
        else:
            raise ValueError('mode = {} not supported.' % mode)
        return format_str

    def plain_metric_to_str(self, metrics):
        format_str = ''
        for k in metrics:
            format_str += ' | {} = {:0.3f}'.format(k.upper(), metrics[k] * 100)
        return format_str

    def metric_to_str(self, metrics):
        format_str = ''
        for k in metrics:
            format_str += ' | {} = {:0.3f}'.format(k.upper(), metrics[k].mean())
        with open("test.txt", "a", encoding="utf-8") as f:
            f.write(format_str + "\n")
        return format_str

    def best_metric_to_str(self, metrics):
        format_str = '\n'
        for k in metrics:
            format_str += '{} = {:0.3f}\n'.format(k.upper(), metrics[k])
        return format_str

    def summary(self):
        start = "\n<<<<<<<<<<<<<<<< MODEL SUMMARY >>>>>>>>>>>>>>>> "
        info = "Best epoch = {}; ".format(self._best_epoch) + self.best_metric_to_str(self._best_metrics)
        end = " <<<<<<<<<<<<<<<< MODEL SUMMARY >>>>>>>>>>>>>>>> "
        return "\n".join([start, info, end])

    def _update_metrics(self, loss, metrics, batch_size, training=True):
        if training:
            if loss:
                self._train_loss.update(loss)
            for k in self._train_metrics:
                if not k in metrics:
                    continue
                self._train_metrics[k].update(metrics[k] * 100, batch_size)
        else:
            #self._dev_loss.update(loss)
            if loss:
                self._dev_loss.update(loss)

            for k in self._dev_metrics:
                if not k in metrics:
                    continue
                self._dev_metrics[k].update(metrics[k] * 100, batch_size)

    def _reset_metrics(self):
        self._train_loss.reset()
        self._dev_loss.reset()

        for k in self._train_metrics:
            self._train_metrics[k].reset()
        for k in self._dev_metrics:
            self._dev_metrics[k].reset()

    def _stop_condition(self, epoch, patience=10):
        """
        Checks have not exceeded max epochs and has not gone patience epochs without improvement.
        """
        no_improvement = epoch >= self._best_epoch + patience
        exceeded_max_epochs = epoch >= self.config['max_epochs']
        return False if exceeded_max_epochs or no_improvement else True

    def _set_forcing_ratio(self, step):
        if self.config['forcing_decay_type']:
            if self.config['forcing_decay_type'] == 'linear':
                forcing_ratio = max(0, self.config['forcing_ratio'] - self.config['forcing_decay'] * step)
            elif self.config['forcing_decay_type'] == 'exp':
                forcing_ratio = self.config['forcing_ratio'] * (self.config['forcing_decay'] ** step)
            elif self.config['forcing_decay_type'] == 'sigmoid':
                forcing_ratio = self.config['forcing_ratio'] * self.config['forcing_decay'] / (
                      self.config['forcing_decay'] + math.exp(step / self.config['forcing_decay']))
            else:
                raise ValueError('Unrecognized forcing_decay_type: ' + self.config['forcing_decay_type'])
        else:
            forcing_ratio = self.config['forcing_ratio']
        return forcing_ratio
