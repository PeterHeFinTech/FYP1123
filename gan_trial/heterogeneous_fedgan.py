"""Federated union-schema generator with private, schema-specific discriminators.

The raw-data split is a public-data simulation harness, not a deployment protocol.
The coordinator below receives summaries and G updates, never local D updates.
"""
import argparse
import hashlib
import json
from itertools import combinations
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.nn import functional as F
from fedavg_gan import Codec, LABEL, metadata, networks, receive, average

ROOT = Path(__file__).resolve().parent


def default_schemas(columns, mode="overlap"):
    common = {"activity_year", "loan_amount", "income", "loan_type", "loan_purpose"}
    property_fields = {"state_code", "county_code", "census_tract", "derived_msa-md",
        "property_value", "derived_dwelling_category", "construction_method", "occupancy_type",
        "manufactured_home_secured_property_type", "manufactured_home_land_property_interest",
        "total_units", "multifamily_affordable_units", "ffiec_msa_md_median_family_income"}
    groups = {"applicant": [], "loan_and_action": [], "property": []}
    for c in columns:
        if c == LABEL or c in common:
            continue
        group = ("property" if c in property_fields or c.startswith("tract_") else
                 "applicant" if c.startswith(("applicant_", "co-applicant_")) or
                 c in {"derived_race", "derived_ethnicity", "derived_sex"} else "loan_and_action")
        groups[group].append(c)
    memberships = [("applicant", "loan_and_action"), ("loan_and_action", "property"),
                   ("applicant", "property")] if mode == "overlap" else [(k,) for k in groups]
    schemas = []
    for members in memberships:
        owned = common | {c for k in members for c in groups[k]}
        schemas.append([c for c in columns if c in owned and c != LABEL])
    return schemas


def union_codec(summaries):
    codec = Codec.__new__(Codec)
    codec.cols = list(dict.fromkeys(c for summary in summaries for c in summary))
    codec.spec, codec.width = [], 0
    for c in codec.cols:
        entries = [s[c] for s in summaries if c in s]
        if len({e["numeric"] for e in entries}) != 1:
            raise ValueError(f"Incompatible field type: {c}")
        count = sum(e["count"] for e in entries)
        numeric = entries[0]["numeric"] and count > 0
        states = sorted(set().union(*(e["states"] for e in entries)))
        mean = sum(e["total"] for e in entries) / max(count, 1)
        variance = max(sum(e["squares"] for e in entries) / max(count, 1) - mean**2, 0)
        codec.spec.append((c, codec.width, numeric, mean, max(variance**.5, .01), states))
        codec.width += int(numeric) + len(states)
    return codec


def projection(codec, columns):
    local = Codec.__new__(Codec)
    local.cols, local.spec, local.width, indices = [], [], 0, []
    for c, start, numeric, mean, sd, states in codec.spec:
        if c in columns:
            width = int(numeric) + len(states)
            local.cols.append(c)
            local.spec.append((c, local.width, numeric, mean, sd, states))
            indices.extend(range(start, start+width))
            local.width += width
    if set(local.cols) != set(columns) or not local.cols:
        raise ValueError("Empty or unrecognized schema")
    return local, np.array(indices)


def aggregate_generator(states, counts, masks):
    """Trunk: sample-weighted FedAvg. Output rows: normalize over owners only."""
    weights = np.asarray(counts, dtype=float)
    weights /= weights.sum()
    result = average(states, weights)
    ownership = np.asarray(masks, dtype=float) * weights[:, None]
    if (ownership.sum(0) == 0).any():
        raise ValueError("Every generated field must have a data owner")
    ownership /= ownership.sum(0)
    for key in ("4.weight", "4.bias"):
        result[key] = sum(state[key] * ownership[i].reshape((-1,) + (1,)*(state[key].ndim-1))
                          for i, state in enumerate(states)).astype(states[0][key].dtype)
    return result



class LocalObjective:
    """Conditional distribution matching. All targets remain inside each client."""
    def __init__(self, codec):
        self.num = [i for c,i,n,m,s,t in codec.spec if n]
        self.valid = [i+1+t.index("VALUE") for c,i,n,m,s,t in codec.spec if n]
        self.shared = [j for c,i,n,m,s,t in codec.spec if c in
                       {"loan_type","loan_purpose","income","loan_amount"}
                       for j in range(i,i+int(n)+len(t))]
        self.count = len(codec.spec)+len(self.num)

    def __call__(self, real, fake, codes):
        losses=[]
        for label in codes.unique():
            r,f=real[codes==label],fake[codes==label]
            a,b=r[:,self.num],f[:,self.num]
            marginal=((r.mean(0)-f.mean(0)).abs().sum()+
                      (a.std(0,unbiased=False)-b.std(0,unbiased=False)).abs().sum())/self.count
            # Mask inactive values and bound the influence of tails on training only.
            a=3*torch.tanh(a/3)*r[:,self.valid]
            b=3*torch.tanh(b/3)*f[:,self.valid]
            w=(a.sort(0).values-b.sort(0).values).abs().mean()
            x,y=r[:,self.shared],f[:,self.shared]
            proj=F.normalize(torch.randn(x.size(1),64),dim=0)
            joint=((x@proj).sort(0).values-(y@proj).sort(0).values).abs().mean()
            losses.append(marginal+1.5*w+3*joint)
        return torch.stack(losses).mean()


def worker(pipe, path, checkpoint_path, seed, hidden, marginal_weight, resume):
    try:
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if LABEL not in frame or frame.empty:
            raise ValueError("Each party needs nonempty data and local outcome labels")
        pipe.send(dict(metadata=metadata(frame), labels=frame[LABEL].value_counts().to_dict(), rows=len(frame)))
        codec, labels = pipe.recv()
        local, indices = projection(codec, frame.columns.drop(LABEL))
        encoded = local.encode(frame)
        codes = torch.tensor(pd.Categorical(frame[LABEL], categories=labels).codes.astype("int64"))
        generator, _ = networks(codec.width, len(labels), hidden)
        _, discriminator = networks(local.width, len(labels), hidden, spectral=True)
        objective = LocalObjective(local)
        discriminator.load_state_dict(torch.load(resume/checkpoint_path.name,map_location="cpu",weights_only=True))
        d_opt = torch.optim.Adam(discriminator.parameters(), lr=5e-5, betas=(.5, .9))
        while True:
            message = pipe.recv()
            if message is None:
                break
            g_state, steps = message
            generator.load_state_dict({k:torch.from_numpy(v) for k,v in g_state.items()})
            g_opt = torch.optim.Adam(generator.parameters(), lr=5e-5, betas=(.5, .9))
            discriminator.train()
            for _ in range(steps):
                batch = rng.integers(len(frame), size=256)
                real, outcomes = encoded[batch], codes[batch]
                condition = F.one_hot(outcomes, len(labels)).float()
                discriminator.requires_grad_(True)
                discriminator.train()
                fake = local.activate(generator(torch.cat([torch.randn(256, 64), condition], 1))[:, indices])
                d_loss = F.softplus(-discriminator(torch.cat([real, condition], 1))).mean()
                d_loss += F.softplus(discriminator(torch.cat([fake.detach(), condition], 1))).mean()
                d_opt.zero_grad()
                d_loss.backward()
                d_opt.step()
                discriminator.requires_grad_(False)
                discriminator.eval()  # Freeze spectral-norm buffers during G's step, too.
                fake = local.activate(generator(torch.cat([torch.randn(256, 64), condition], 1))[:, indices])
                g_loss = F.softplus(-discriminator(torch.cat([fake, condition], 1))).mean()
                g_loss += marginal_weight * objective(real, fake, outcomes)
                if not torch.isfinite(g_loss + d_loss):
                    raise RuntimeError("Nonfinite training loss")
                g_opt.zero_grad()
                g_loss.backward()
                g_opt.step()
            pipe.send(dict(generator={k: v.detach().numpy().copy() for k,v in generator.state_dict().items()},
                           g_loss=g_loss.item(), d_loss=d_loss.item()))
        torch.save(discriminator.state_dict(), checkpoint_path)
    except Exception as error:
        pipe.send(dict(error=repr(error)))
    finally:
        pipe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT/"data/raw/hmda_2024_delaware.csv")
    parser.add_argument("--party-csvs", type=Path, nargs="+", help="Actual local CSVs; bypass simulation split")
    parser.add_argument("--schema-json", type=Path, help="Simulation: JSON list of field lists (exclude action_taken)")
    parser.add_argument("--schema-mode", choices=["overlap", "sparse", "full"], default="overlap")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--local-steps", type=int, default=20)
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--marginal-weight", type=float, default=2.5)
    parser.add_argument("--resume", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rounds, args.local_steps, args.rows, args.hidden) < 1 or not np.isfinite(args.marginal_weight) or args.marginal_weight < 0:
        parser.error("Invalid training settings")
    if args.party_csvs and args.schema_json:
        parser.error("--schema-json applies only to simulated partitions")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.party_csvs:
        paths = args.party_csvs
    else:
        raw = pd.read_csv(args.raw, dtype=str, keep_default_na=False)
        train, heldout = train_test_split(raw, test_size=.2, random_state=42, stratify=raw[LABEL])
        schemas = (json.loads(args.schema_json.read_text()) if args.schema_json else
                   [list(raw.columns.drop(LABEL))]*3 if args.schema_mode == "full" else
                   default_schemas(raw.columns, args.schema_mode))
        if not schemas or any(not s or len(s) != len(set(s)) or LABEL in s for s in schemas):
            raise ValueError("Schemas must be nonempty lists of unique predictor fields")
        if set().union(*map(set, schemas)) != set(raw.columns.drop(LABEL)):
            raise ValueError("Schema union must cover exactly all input predictor fields")
        assignments = train.lei.map(lambda v: int(hashlib.sha256(v.encode()).hexdigest(),16) % len(schemas))
        heldout.to_csv(args.out/"heldout.csv", index=False)
        paths = []
        for i, columns in enumerate(schemas):
            path = args.out/f"party_{i}_train.csv"
            train.loc[assignments.eq(i), columns+[LABEL]].to_csv(path,index=False)
            paths.append(path)
        del raw, train, heldout
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    context = mp.get_context("spawn")
    pipes, processes = [], []
    started = time.monotonic()
    try:
        for i, path in enumerate(paths):
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(child, path, args.out/f"party_{i}_discriminator.pt", args.seed+i+1, args.hidden, args.marginal_weight, args.resume))
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        summaries = [receive(pipe) for pipe in pipes]
        codec = union_codec([s["metadata"] for s in summaries])
        labels = sorted(set().union(*(s["labels"] for s in summaries)))
        schemas = [list(s["metadata"]) for s in summaries]
        masks = []
        for pipe, columns in zip(pipes, schemas):
            pipe.send((codec, labels))
            _, indices = projection(codec, columns)
            mask = np.zeros(codec.width, dtype=bool)
            mask[indices] = True
            masks.append(mask)
        generator, _ = networks(codec.width, len(labels), args.hidden)
        saved=torch.load(args.resume/"checkpoint.pt",weights_only=False,map_location="cpu")
        assert saved["labels"]==labels and len(saved["codec"].spec)==len(codec.spec)
        for a,b in zip(saved["codec"].spec,codec.spec):
            assert a[:3]==b[:3] and a[5]==b[5] and np.allclose(a[3:5],b[3:5]), a[0]
        generator.load_state_dict(saved["generator"])
        counts = [s["rows"] for s in summaries]
        history = []
        for r in range(args.rounds):
            for pipe in pipes:
                pipe.send(({k:v.detach().numpy() for k,v in generator.state_dict().items()}, args.local_steps))
            updates = [receive(pipe) for pipe in pipes]
            state = aggregate_generator([u["generator"] for u in updates], counts, masks)
            generator.load_state_dict({k: torch.from_numpy(v) for k,v in state.items()})
            history.extend(dict(round=r+1,client=i,g_loss=u["g_loss"],d_loss=u["d_loss"]) for i,u in enumerate(updates))
            pd.DataFrame(history).to_csv(args.out/"loss.csv",index=False)
            if (r+1)%10 == 0 or r == 0:
                print(f"round {r+1}/{args.rounds}",flush=True)
        label_counts = np.array([sum(s["labels"].get(label,0) for s in summaries) for label in labels])
        codes = np.random.default_rng(args.seed).choice(len(labels), args.rows, p=label_counts/label_counts.sum())
        generated = []
        generator.eval()
        with torch.no_grad():
            for start in range(0,args.rows,256):
                batch = codes[start:start+256]
                condition = F.one_hot(torch.tensor(batch),len(labels)).float()
                result = codec.decode(codec.activate(generator(torch.cat([torch.randn(len(batch),64),condition],1))).numpy())
                result[LABEL] = np.array(labels)[batch]
                generated.append(result)
        pd.concat(generated,ignore_index=True).to_csv(args.out/"synthetic.csv",index=False)
        torch.save(dict(generator=generator.state_dict(),codec=codec,labels=labels),args.out/"checkpoint.pt")
        pair_coverage = sum(any({a,b} <= set(fields) for fields in schemas) for a,b in combinations(codec.cols,2))
        support = {field: {label: sum(s["labels"].get(label,0) for s in summaries if field in s["metadata"])
                           for label in labels} for field in codec.cols}
        report = dict(coobserved_predictor_pairs=pair_coverage,
            total_predictor_pairs=len(codec.cols)*(len(codec.cols)-1)//2,
            field_outcome_owner_rows=support, architecture="Union-schema G FedAvg with owner-normalized output rows; persistent local schema-specific D",
            settings={k:str(v) if isinstance(v,Path) else [str(p) for p in v] if k=="party_csvs" and v else v for k,v in vars(args).items()},
            elapsed_seconds=time.monotonic()-started,device="cpu",width=codec.width,generated_columns=codec.cols+[LABEL],
            partitions=[dict(client=i,rows=s["rows"],outcomes=s["labels"],fields=schemas[i],encoded_width=int(masks[i].sum())) for i,s in enumerate(summaries)],
            assumptions=["Field names, units, categories and outcome meanings are mapped to a common dictionary",
                "Each generated field is observed at one or more clients; each client has local outcome labels",
                "Synchronous clients share field vocabularies, numeric moments, label counts and generator weights",
                "Simulation assigns disjoint institution groups to clients, with different application rows and schemas",
                "Combining owners assumes their observed distributions are relevant to the intended synthetic population",
                "Local observed marginals do not uniquely identify the full joint distribution, even with overlapping pairs",
                "No row alignment, private-record joining, or cross-party activations are used",
                "Process simulation on one host; no secure aggregation or differential privacy guarantee"],
            preprocessing="Training-only owner summaries; inherited HMDA numeric formatting; loan_term remains categorical")
        (args.out/"report.json").write_text(json.dumps(report,indent=2))
        print(f"Saved {args.out/'synthetic.csv'} ({args.rows} rows, {len(codec.cols)+1} columns)",flush=True)
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError,EOFError):
                pass
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
        for pipe in pipes:
            pipe.close()


if __name__ == "__main__":
    main()
