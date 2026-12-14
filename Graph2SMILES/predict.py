import argparse
import json
from pathlib import Path
from benchmark_io import prediction_record, jsonl, sha256, write_json
import logging
import numpy as np
import os
import sys
import torch
from models.graph2seq_series_rel import Graph2SeqSeriesRel
from models.seq2seq import Seq2Seq
from torch.utils.data import DataLoader
from utils import parsing
from utils.data_utils import canonicalize_smiles, load_vocab, S2SDataset, G2SDataset
from utils.train_utils import log_tensor, param_count, set_seed, setup_logger


def get_predict_parser():
    parser = argparse.ArgumentParser("predict")
    parsing.add_common_args(parser)
    parsing.add_preprocess_args(parser)
    parsing.add_train_args(parser)
    parsing.add_predict_args(parser)

    parser.add_argument("--query_manifest", help="Encoded R-only query JSONL bound to the NPZ")
    return parser


def main(args):
    parsing.log_args(args)

    if args.do_score:
        raise ValueError("Use benchmark_score.py with the complete gold manifest; legacy scorer is disabled")
    if args.do_predict and os.path.exists(args.result_file):
        raise FileExistsError(f"Refusing to reuse existing prediction output: {args.result_file}")

    elif args.do_predict and not os.path.exists(args.result_file):
        # os.makedirs(os.path.join("./results", args.data_name), exist_ok=True)

        # initialization ----------------- model
        assert os.path.exists(args.load_from), f"{args.load_from} does not exist!"
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        state = torch.load(args.load_from, map_location="cpu")
        pretrain_args = state["args"]
        pretrain_state_dict = state["state_dict"]

        for attr in ["mpn_type", "rel_pos"]:
            try:
                getattr(pretrain_args, attr)
            except AttributeError:
                setattr(pretrain_args, attr, getattr(args, attr))

        assert args.model == pretrain_args.model, f"Pretrained model is {pretrain_args.model}!"
        if args.model == "s2s":
            model_class = Seq2Seq
            dataset_class = S2SDataset
        elif args.model == "g2s_series_rel":
            model_class = Graph2SeqSeriesRel
            dataset_class = G2SDataset
            args.compute_graph_distance = True
            assert args.compute_graph_distance
        else:
            raise ValueError(f"Model {args.model} not supported!")

        # initialization ----------------- vocab
        if getattr(args, 'vocab_file', None):
            pretrain_args.vocab_file = args.vocab_file
        elif not os.path.isfile(pretrain_args.vocab_file):
            local_vocab = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'vocab_smiles.txt')
            if os.path.isfile(local_vocab):
                pretrain_args.vocab_file = local_vocab
        vocab = load_vocab(pretrain_args.vocab_file)
        vocab_tokens = [k for k, v in sorted(vocab.items(), key=lambda tup: tup[1])]
        if state.get('vocab_sha256') and state['vocab_sha256'] != sha256(pretrain_args.vocab_file):
            raise ValueError('Checkpoint vocabulary hash mismatch')
        if args.query_manifest and not state.get('vocab_sha256'):
            raise ValueError('Benchmark checkpoint must record vocab_sha256')
        if args.task and args.task != pretrain_args.task:
            raise ValueError('Prediction task differs from checkpoint task')

        model = model_class(pretrain_args, vocab)
        model.load_state_dict(pretrain_state_dict)
        logging.info(f"Loaded pretrained state_dict from {args.load_from}")

        model.to(device)
        model.eval()

        logging.info(model)
        logging.info(f"Number of parameters = {param_count(model)}")

        # initialization ----------------- data
        test_dataset = dataset_class(pretrain_args, file=args.test_bin)
        test_dataset.batch(
            batch_type=args.batch_type,
            batch_size=args.predict_batch_size
        )
        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=lambda _batch: _batch[0],
            pin_memory=True
        )

        queries = list(jsonl(args.query_manifest)) if args.query_manifest else None
        export_digest = None
        if queries is not None:
            meta = json.loads(Path(args.test_bin + '.manifest.json').read_text())
            expected = {'role':'R_only_queries', 'npz_sha256':sha256(args.test_bin),
                        'vocab_sha256':sha256(pretrain_args.vocab_file),
                        'query_manifest_sha256':sha256(args.query_manifest)}
            if any(meta.get(k) != v for k,v in expected.items()):
                raise ValueError('Query/NPZ/vocabulary binding mismatch')
            export_digest = meta['export_manifest_sha256']
            if len(queries) != test_dataset.data_size or len({q['query_id'] for q in queries}) != len(queries):
                raise ValueError('Query mapping length/uniqueness mismatch')
            if test_dataset.tgt_token_ids.shape != (len(queries),1) or not np.all(test_dataset.tgt_token_ids == vocab['_EOS']):
                raise ValueError('Benchmark prediction requires EOS-only dummy targets')
        raw_path = args.result_file + '.jsonl'
        meta_path = args.result_file + '.meta.json'
        if any(Path(p).exists() for p in [raw_path,meta_path,args.result_file+'.partial',raw_path+'.partial']):
            raise FileExistsError('Prediction output/partial sidecar already exists')
        Path(args.result_file).parent.mkdir(parents=True, exist_ok=True)
        offset = 0
        with open(args.result_file+'.partial','x') as text_out, open(raw_path+'.partial','x') as raw_out, torch.no_grad():
            for test_idx, test_batch in enumerate(test_loader):
                test_batch.to(device)
                results = model.predict_step(reaction_batch=test_batch, batch_size=test_batch.size,
                    beam_size=args.beam_size, n_best=args.n_best, temperature=args.temperature,
                    min_length=args.predict_min_len, max_length=args.predict_max_len)
                if len(results['predictions']) != test_batch.size:
                    raise ValueError('Decoder returned wrong batch size')
                if len(results['scores']) != test_batch.size:
                    raise ValueError('Decoder returned wrong score batch size')
                for predictions,scores in zip(results['predictions'],results['scores']):
                    if len(predictions)!=len(scores): raise ValueError('Candidate/score mismatch')
                    qid=queries[offset]['query_id'] if queries is not None else f'row-{offset:08d}'
                    candidates=[]
                    for rank,(prediction,score) in enumerate(zip(predictions,scores),1):
                        c=prediction_record(prediction.detach().cpu().tolist(),score.item(),vocab_tokens,vocab['_EOS'],args.predict_max_len)
                        c['raw_rank']=rank;candidates.append(c)
                    raw_out.write(json.dumps({'query_id':qid,'status':'ok','candidates':candidates},allow_nan=False)+'\n')
                    text_out.write(','.join(c['tokenized_smiles'] for c in candidates)+'\n')
                    offset+=1
        if offset != test_dataset.data_size: raise ValueError('Prediction row count mismatch')
        os.replace(args.result_file+'.partial',args.result_file)
        os.replace(raw_path+'.partial',raw_path)
        write_json(meta_path, {'checkpoint_sha256':sha256(args.load_from),
            'vocab_sha256':sha256(pretrain_args.vocab_file), 'npz_sha256':sha256(args.test_bin),
            'query_manifest_sha256':sha256(args.query_manifest) if queries is not None else None,
            'export_manifest_sha256':export_digest,
            'beam_size':args.beam_size,'n_best':args.n_best,'max_length':args.predict_max_len,
            'temperature':args.temperature,'rows':offset,'raw_output_sha256':sha256(raw_path)})


if __name__ == "__main__":
    predict_parser = get_predict_parser()
    args = predict_parser.parse_args()

    # set random seed (just in case)
    set_seed(args.seed)

    # logger setup
    logger = setup_logger(args, warning_off=True)

    torch.set_printoptions(profile="full")
    main(args)
