"""Distributed single-task forward training on the complete frozen QMER cache."""
import gzip
import itertools
import json
import math
import os
import re
import subprocess
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from qmer import WORK, batch, decode, source
from shards import unpack
from synflow.models.diffusion import get_vae_diffusion
from synflow.models.diffusion.schedulers import get_schedule_sampler
from validation import digest, save_json, summarize

SEED = int(os.environ["SYNBRIDGE_TRAIN_SEED"])
assert SEED in (2025, 2026, 2027)
EVAL_SEED = 42
RUN = Path(__file__).resolve().parent / f"seed{SEED}"
CACHE = Path(os.environ.get("SYNBRIDGE_CACHE_DIR", str(WORK / "id_cache_all_rows_v1")))
SUBSET = Path(os.environ.get("SYNBRIDGE_VAL_SUBSET", str(WORK / "eval_v1/val1024.inputs.jsonl")))
VAL_GOLD = Path(os.environ.get("SYNBRIDGE_VAL_GOLD", str(WORK / "eval_v1/val.gold.jsonl.gz")))
VERIFY_DIGEST = os.environ.get("SYNBRIDGE_SKIP_DIGEST", "0") != "1"
ROWS, WORLD, LOCAL, EPOCHS = 2808778, 8, 64, 200
GLOBAL = WORLD * LOCAL
PER_EPOCH = math.ceil(ROWS / GLOBAL)
MAX_STEPS = PER_EPOCH * EPOCHS
RANK = int(os.environ.get("LOCAL_RANK", 0))
DEVICE = torch.device("cuda", RANK)


def rank_rows(epoch, skip):
    paths = sorted((CACHE/"train").glob("*.npz"))
    rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch]))
    rng.shuffle(paths)
    offset = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            offsets = data["offsets"]
            order = rng.permutation(len(offsets)-1)
            first = max(0, skip-offset)
            first += (RANK-offset-first) % WORLD
            if first < len(order):
                atoms = data["atoms"]
                for idx in order[first::WORLD]:
                    yield unpack(atoms[offsets[idx]:offsets[idx+1]])
            offset += len(order)
    assert offset == ROWS


class Objective(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = get_vae_diffusion(cfg.model)
        self.sampler = get_schedule_sampler(cfg.schedule_sampler, self.model)
        self.weights = cfg.train.loss_weights

    def forward(self, data):
        t, _ = self.sampler.sample(len(data["elements"]), DEVICE)
        parts = self.model.get_loss(data, t, mode="forward")
        return sum(self.weights[k]*v for k,v in parts.items())


def atomic_save(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def checkpoint(net, opt, sched, step, best, identity, monitor):
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state().cpu())
    states = [None]*WORLD if RANK == 0 else None
    dist.gather_object(rng, states, dst=0)
    if RANK == 0:
        atomic_save(RUN/"latest.pt", dict(model=net.model.state_dict(), optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(), rng=states, step=step, best=best, identity=identity, monitor=monitor))
    dist.barrier()


def restore(net, opt, sched, identity, path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["identity"] == identity
    net.model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"][RANK][0])
    torch.cuda.set_rng_state(state["rng"][RANK][1])
    return state["step"], state["best"], state.get("monitor")


def val_rows():
    for path in sorted((CACHE/"val").glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            offsets, atoms, ids = data["offsets"], data["atoms"], data["source_row"]
            for idx in np.flatnonzero(ids % WORLD == RANK):
                yield unpack(atoms[offsets[idx]:offsets[idx+1]])


def assess_loss(net):
    # Conditional diffusion training objective, with the same random draws at every epoch.
    net.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=DEVICE)
    stream = val_rows()
    with torch.random.fork_rng(devices=[RANK]), torch.inference_mode():
        torch.random.default_generator.manual_seed(54123 + RANK)
        torch.cuda.manual_seed(54123 + RANK)
        while xs := list(itertools.islice(stream, LOCAL)):
            inputs = {k:v.to(DEVICE) for k,v in batch(xs).items()}
            totals[0] += net(inputs).double() * len(xs)
            totals[1] += len(xs)
    dist.all_reduce(totals)
    weighted, count = totals.tolist()
    assert count == 351080 and math.isfinite(weighted)
    net.train()
    return weighted/count


def advance_monitor(previous, epoch, loss):
    if not math.isfinite(loss):
        raise ValueError("Non-finite validation loss")
    if previous is None or loss < previous["best_val_loss"]:
        return dict(epoch=epoch, val_loss=loss, best_val_loss=loss, best_epoch=epoch, stale_epochs=0)
    assert epoch == previous["epoch"] + 1
    return dict(epoch=epoch, val_loss=loss, best_val_loss=previous["best_val_loss"],
                best_epoch=previous["best_epoch"], stale_epochs=previous["stale_epochs"]+1)


def record_loss(net, epoch, previous, identity):
    loss = assess_loss(net)
    status = advance_monitor(previous, epoch, loss)
    if RANK == 0:
        if status["best_epoch"] == epoch:
            atomic_save(RUN/"best_val_loss.pt", dict(**status, model=net.model.state_dict(), identity=identity))
        path = RUN/"validation"/f"epoch{epoch:03}.metrics.json"
        metrics = json.loads(path.read_text())
        pattern = re.compile(r"\{'step': (\d+), 'epoch': " + str(epoch) + r", 'epoch_rows': \d+, 'batch': (\d+), 'loss': ([-+.\deE]+),")
        logged = {int(step): (int(n),float(v)) for step,n,v in pattern.findall((RUN/"training.log").read_text(errors="replace"))}
        expected = {s for s in range((epoch-1)*PER_EPOCH+1, epoch*PER_EPOCH+1)
                    if s in (1,10) or s%100==0 or s==epoch*PER_EPOCH}
        assert logged.keys() == expected
        metrics.update(train_logged_batches=len(logged),
                       train_loss_logged=sum(n*v for n,v in logged.values())/sum(n for n,v in logged.values()))
        metrics.update(status, val_loss_rows=351080, patience=10)
        save_json(path,metrics)
        save_json(RUN/"val_loss_status.json",metrics)
        print("VALIDATION LOSS",status,flush=True)
    dist.barrier()
    return status


def validate(net, examples, gold, epoch, directory="validation"):
    ids, inputs = examples
    draws = {i: [] for i in ids}
    net.eval()
    with torch.random.fork_rng(devices=[RANK]), torch.inference_mode():
        for rep in range(10):
            torch.cuda.manual_seed(EVAL_SEED + rep*WORLD + RANK)
            torch.random.default_generator.manual_seed(EVAL_SEED + rep*WORLD + RANK)
            for start in range(0,len(ids),LOCAL):
                data = {k:v.to(DEVICE) for k,v in batch(inputs[start:start+LOCAL]).items()}
                pred = net.model.sample(data, mode="forward", sample_steps=100)
                fields = [pred[k].cpu() for k in ("elements","masks","bonds","aromas","charges")]
                for rid, sample in zip(ids[start:start+LOCAL], zip(*fields,strict=True),strict=True):
                    draws[rid].append(decode(*sample))
    groups = [None]*WORLD if RANK==0 else None
    dist.gather_object(draws,groups,dst=0)
    net.train()
    value = torch.zeros(1,dtype=torch.float64,device=DEVICE)
    if RANK == 0:
        merged = {k:v for group in groups for k,v in group.items()}
        stats = summarize(merged,gold)
        assert stats["queries"]==1024 and stats["draws"]==10240
        dest = RUN/directory
        dest.mkdir(exist_ok=True)
        save_json(dest/f"epoch{epoch:03}.draws.json",merged)
        save_json(dest/f"epoch{epoch:03}.metrics.json",stats)
        value.fill_(stats["metrics"][10]["macro_recall"])
    dist.broadcast(value,src=0)
    return value.item()


def probe(net,examples,gold,label):
    from synflow.models.diffusion.utils import prepare_source_graph
    ids, xs = examples[0][:8], examples[1][:8]
    inputs={k:v.to(DEVICE) for k,v in batch(xs).items()}
    net.eval()
    with torch.random.fork_rng(devices=[RANK]), torch.inference_mode():
        torch.random.default_generator.manual_seed(318+RANK)
        torch.cuda.manual_seed(318+RANK)
        src=prepare_source_graph(inputs,mode="forward")
        logits=net.model.encode_decode(src,src,torch.full((len(xs),),0.001,device=DEVICE))["bond_outputs"]
        probs=logits.softmax(-1)[...,1:].sum(-1)
        mask=~src["padding_masks"]
        pairs=(mask[:,:,None] & mask[:,None,:]).triu(1)
        initial=src["bonds"]
        records={}
        for j,rid in enumerate(ids):
            row={"draws":[]}
            for name,sel in (("R_bond",initial[j]>0),("R_nonbond",initial[j]==0)):
                values=probs[j][pairs[j]&sel]
                row[name]={"count":values.numel(),"sum":values.double().sum().item()}
            records[rid]=row
        for rep in range(10):
            torch.random.default_generator.manual_seed(42+8*rep+RANK)
            torch.cuda.manual_seed(42+8*rep+RANK)
            pred=net.model.sample(inputs,mode="forward",sample_steps=100)
            fields=[pred[k].cpu() for k in ("elements","masks","bonds","aromas","charges")]
            for rid,args in zip(ids,zip(*fields,strict=True),strict=True):
                records[rid]["draws"].append(decode(*args))
    groups=[None]*WORLD if RANK==0 else None
    dist.gather_object(records,groups,dst=0)
    if RANK==0:
        rows={rid:r for group in groups for rid,r in group.items()}
        stats=summarize({rid:r["draws"] for rid,r in rows.items()},{rid:gold[rid] for rid in rows})
        assert stats["queries"]==64 and stats["draws"]==640
        for key in ("R_bond","R_nonbond"):
            stats["p_bond_given_"+key]=sum(r[key]["sum"] for r in rows.values())/sum(r[key]["count"] for r in rows.values())
        dest=RUN/"probes"
        dest.mkdir(exist_ok=True)
        save_json(dest/(label+".rows.json"),rows)
        save_json(dest/(label+".json"),stats)
    net.train()
    dist.barrier()


def main():
    torch.cuda.set_device(RANK)
    dist.init_process_group("nccl",timeout=timedelta(minutes=15))
    assert dist.get_world_size()==WORLD and RANK==dist.get_rank()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("medium")
    torch.manual_seed(SEED)
    cfg = OmegaConf.load(WORK/"configs/difm_forward_uspto50k.yaml")
    assert cfg.model.mol_encoder.nlayer==6
    assert cfg.model.vae_decoder.nlayer==12
    cfg.model.flow.sigma.max=1.0
    cfg.train.seed=SEED
    cfg.train.batch_size=GLOBAL
    cfg.train.devices=WORLD
    cfg.train.val_freq=PER_EPOCH
    assert cfg.model.merge_encoder.nlayer==6 and cfg.train.optimizer.lr==1e-4
    assert cfg.train.scheduler.T_max==400000 and cfg.train.scheduler.warmup_steps==2000
    assert json.loads((CACHE/"summary.json").read_text())["train"]["stored"]==ROWS
    if VERIFY_DIGEST:
        assert digest(SUBSET)=="a8608a19cd254b18bed83afab56f9dc4023152a67ac042572d20ffb129fe3ef6"
    rows=[json.loads(line) for line in SUBSET.read_text().splitlines()]
    ids={r["R_id"] for r in rows}
    my_rows=rows[RANK::WORLD]
    examples=([r["R_id"] for r in my_rows],[source(r["R"]) for r in my_rows])
    gold={}
    if RANK==0:
        path=VAL_GOLD
        if VERIFY_DIGEST:
            assert digest(path)=="210c8a280da683db736bf4926e4ba773d057b998a22619231db2688ad1969880"
        with gzip.open(path,"rt") as f:
            gold={r["R_id"]:set(r["products"]) for r in map(json.loads,f) if r["R_id"] in ids}
        assert set(gold)==ids and len(ids)==1024
    net=Objective(cfg).to(DEVICE)
    assert sum(p.numel() for p in net.parameters())==19782507
    ddp=DistributedDataParallel(net,device_ids=[RANK],static_graph=True,gradient_as_bucket_view=True)
    torch.manual_seed(SEED+RANK)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg.train.optimizer.lr,weight_decay=0)
    warm=torch.optim.lr_scheduler.LinearLR(opt,start_factor=1e-4,total_iters=cfg.train.scheduler.warmup_steps)
    cosine=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg.train.scheduler.T_max-cfg.train.scheduler.warmup_steps,eta_min=1e-6)
    sched=torch.optim.lr_scheduler.ChainedScheduler([warm,cosine])
    try:
        commit=subprocess.check_output(["git","-C",str(WORK),"rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit="9120fefd3ba9e5e9671d1deb5bbd070f52981754"
    identity=dict(commit=commit,config=OmegaConf.to_container(cfg,resolve=True),seed=SEED,
                  cache=digest(CACHE/"identity.json") if (CACHE/"identity.json").is_file() else "",
                  subset=digest(SUBSET) if SUBSET.is_file() else "",script=digest(Path(__file__)),
                  world=WORLD,physical_batch=LOCAL,epochs=EPOCHS)
    baseline_path = Path(__file__).resolve().parent / "resolved.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text())
        baseline["config"]["train"]["seed"] = SEED
        for key in ("commit", "config", "world", "physical_batch", "epochs"):
            assert identity[key] == baseline[key], key
    if RANK==0:
        save_json(RUN/"resolved.json",identity)
    if (RUN/"latest.pt").exists():
        step,best,monitor=restore(net,opt,sched,identity,RUN/"latest.pt")
    else:
        step, best, monitor = 0, -1., None
    assert warm.last_epoch == cosine.last_epoch == step
    if RANK == 0:
        print("Training start", SEED, step, opt.param_groups[0]["lr"], monitor, flush=True)
    if monitor and monitor["stale_epochs"] >= 10:
        dist.destroy_process_group()
        return
    start_step=step
    start=time.monotonic()
    for epoch in range(step//PER_EPOCH,EPOCHS):
        done=step%PER_EPOCH
        stream=rank_rows(epoch,done*GLOBAL)
        for idx in range(done,PER_EPOCH):
            n=min(GLOBAL,ROWS-idx*GLOBAL)
            local_n=(n+WORLD-1-RANK)//WORLD
            xs=list(itertools.islice(stream,local_n))
            assert len(xs)==local_n
            data={k:v.to(DEVICE) for k,v in batch(xs).items()}
            opt.zero_grad(set_to_none=True)
            loss=ddp(data)*(WORLD*local_n/n)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            opt.step()
            sched.step()
            step+=1
            if step in (1,10) or step%100==0 or idx+1==PER_EPOCH:
                avg=loss.detach().clone()
                dist.all_reduce(avg)
                if RANK==0:
                    status=dict(step=step,epoch=epoch+1,epoch_rows=min((idx+1)*GLOBAL,ROWS),
                                batch=n,loss=avg.item()/WORLD,norm=norm.item(),next_lr=opt.param_groups[0]["lr"],
                                elapsed_seconds=time.monotonic()-start,process_start_step=start_step,
                                peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                    save_json(RUN/"progress.json",status)
                    print(status,flush=True)
            if idx+1==PER_EPOCH:
                probe(net,examples,gold,f"step{step:05}")
            if idx+1==PER_EPOCH:
                assert next(stream,None) is None
                score=validate(net,examples,gold,epoch+1)
                if score>best:
                    best=score
                    if RANK==0:
                        atomic_save(RUN/"best.pt",dict(epoch=epoch+1,score=best,model=net.model.state_dict(),identity=identity))
                monitor=record_loss(net,epoch+1,monitor,identity)
            if step%1000==0 or idx+1==PER_EPOCH:
                checkpoint(net,opt,sched,step,best,identity,monitor)
                if monitor and monitor["stale_epochs"]>=10:
                    if RANK==0:
                        print("EARLY STOP",monitor,flush=True)
                    dist.destroy_process_group()
                    return
    assert step == MAX_STEPS == 1097200
    dist.destroy_process_group()


if __name__=="__main__":
    main()
