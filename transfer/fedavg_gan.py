"""Horizontal conditional GAN with independent local workers and FedAvg."""
import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from two_party_quality_candidate import Codec, LABEL, NUM

ROOT = Path(__file__).resolve().parent
NUMERIC = set(NUM) | {
    "loan_to_value_ratio", "rate_spread", "lender_credits",
    "prepayment_penalty_term", "intro_rate_period", "multifamily_affordable_units",
    "ffiec_msa_md_median_family_income",
}


def networks(width, classes, hidden=256, spectral=False):
    generator = nn.Sequential(nn.Linear(64 + classes, hidden), nn.ReLU(),
                              nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, width))
    discriminator = nn.Sequential(nn.Linear(width + classes, hidden), nn.LeakyReLU(.2),
                                  nn.Linear(hidden, 128), nn.LeakyReLU(.2), nn.Linear(128, 1))
    if spectral:
        for layer in discriminator:
            if isinstance(layer, nn.Linear):
                nn.utils.parametrizations.spectral_norm(layer)
    return generator, discriminator


def metadata(frame):
    result = {}
    for column in frame.columns.drop(LABEL):
        numeric = column in NUMERIC or column.startswith("tract_")
        values = pd.to_numeric(frame[column], errors="coerce")
        tokens = np.where(values.notna(), "VALUE", frame[column]) if numeric else frame[column]
        log_values = (np.sign(values) * np.log1p(abs(values))).dropna()
        result[column] = dict(numeric=numeric, states=sorted(set(tokens)),
                              count=len(log_values), total=float(log_values.sum()),
                              squares=float((log_values ** 2).sum()))
    return result


def merge_codec(summaries):
    # Only per-column vocabularies and moments reach the server.
    codec = Codec.__new__(Codec)
    codec.cols = list(summaries[0])
    codec.spec, codec.width = [], 0
    for column in codec.cols:
        entries = [summary[column] for summary in summaries]
        count = sum(e["count"] for e in entries)
        numeric = entries[0]["numeric"] and count > 0
        states = sorted(set().union(*(e["states"] for e in entries)))
        mean = sum(e["total"] for e in entries) / max(count, 1)
        variance = max(sum(e["squares"] for e in entries) / max(count, 1) - mean ** 2, 0)
        if entries[0]["numeric"] and not count:
            numeric = False
        codec.spec.append((column, codec.width, numeric, mean, max(variance ** .5, .01), states))
        codec.width += len(states) + int(numeric)
    return codec


def average(states, weights):
    return {key: (states[0][key].copy() if key.endswith(("._u", "._v"))
                  else sum(state[key] * weight for state, weight in zip(states, weights)))
            for key in states[0]}


def worker(pipe, path, seed, hidden, spectral, marginal_weight):
    try:
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        pipe.send(dict(metadata=metadata(frame), labels=frame[LABEL].value_counts().to_dict(),
                       rows=len(frame)))
        codec, labels = pipe.recv()
        encoded = codec.encode(frame)
        codes = torch.tensor(pd.Categorical(frame[LABEL], categories=labels).codes.astype("int64"))
        generator, discriminator = networks(codec.width, len(labels), hidden, spectral)
        while True:
            message = pipe.recv()
            if message is None:
                break
            g_state, d_state, steps = message
            generator.load_state_dict(g_state)
            discriminator.load_state_dict(d_state)
            # Reset Adam state when installing aggregated weights.
            g_opt = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(.5, .9))
            d_opt = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(.5, .9))
            for _ in range(steps):
                indices = rng.integers(len(frame), size=256)
                real = encoded[indices]
                condition = F.one_hot(codes[indices], len(labels)).float()
                discriminator.requires_grad_(True)
                fake = codec.activate(generator(torch.cat([torch.randn(256, 64), condition], 1)))
                d_loss = F.softplus(-discriminator(torch.cat([real, condition], 1))).mean()
                d_loss += F.softplus(discriminator(torch.cat([fake.detach(), condition], 1))).mean()
                d_opt.zero_grad()
                d_loss.backward()
                d_opt.step()
                discriminator.requires_grad_(False)
                fake = codec.activate(generator(torch.cat([torch.randn(256, 64), condition], 1)))
                g_loss = F.softplus(-discriminator(torch.cat([fake, condition], 1))).mean()
                if marginal_weight:
                    penalties = []
                    for label in codes[indices].unique():
                        selected = codes[indices].eq(label)
                        for _, start, numeric, _, _, states in codec.spec:
                            stop = start + len(states) + int(numeric)
                            target = real[selected, start:stop]
                            sample = fake[selected, start:stop]
                            penalties.append((target.mean(0)-sample.mean(0)).abs().sum())
                            if numeric:
                                penalties.append((target[:, 0].std(unbiased=False)-sample[:, 0].std(unbiased=False)).abs())
                    g_loss = g_loss + marginal_weight * torch.stack(penalties).mean()
                g_opt.zero_grad()
                g_loss.backward()
                g_opt.step()
            pipe.send(dict(generator={k: v.detach().numpy().copy() for k, v in generator.state_dict().items()},
                           discriminator={k: v.detach().numpy().copy() for k, v in discriminator.state_dict().items()},
                           g_loss=g_loss.item(), d_loss=d_loss.item()))
    except Exception as error:
        pipe.send(dict(error=repr(error)))
    finally:
        pipe.close()


def receive(pipe):
    message = pipe.recv()
    if isinstance(message, dict) and "error" in message:
        raise RuntimeError(message["error"])
    return message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT/"data/raw/hmda_2024_delaware.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-steps", type=int, default=20)
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--spectral", action="store_true")
    parser.add_argument("--marginal-weight", type=float, default=0)
    args = parser.parse_args()
    if args.hidden < 1 or not np.isfinite(args.marginal_weight) or args.marginal_weight < 0:
        parser.error("invalid hidden size or marginal weight")
    if min(args.clients, args.rounds, args.local_steps, args.rows) < 1:
        parser.error("counts must be positive")
    raw = pd.read_csv(args.raw, dtype=str, keep_default_na=False)
    if raw.empty or not {LABEL, "lei"} <= set(raw):
        parser.error("input needs nonempty HMDA data with action_taken and lei")
    train, heldout = train_test_split(raw, test_size=.2, random_state=42, stratify=raw[LABEL])
    assignments = train.lei.map(lambda value: int(hashlib.sha256(value.encode()).hexdigest(), 16) % args.clients)
    if assignments.nunique() != args.clients:
        parser.error("an institution group is empty; reduce clients")
    args.out.mkdir(parents=True, exist_ok=False)
    heldout.to_csv(args.out/"heldout.csv", index=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    context = mp.get_context("spawn")
    pipes, processes, partition_info = [], [], []
    started = time.monotonic()
    try:
        for client in range(args.clients):
            local = train[assignments.eq(client)]
            path = args.out/f"party_{client}_train.csv"
            local.to_csv(path, index=False)
            partition_info.append(dict(client=client, rows=len(local), institutions=local.lei.nunique(),
                                       outcomes=local[LABEL].value_counts().to_dict()))
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(child, path, args.seed+client+1, args.hidden, args.spectral, args.marginal_weight))
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        # From here the coordinator uses summaries and model weights.
        del raw, train, heldout, local
        summaries = [receive(pipe) for pipe in pipes]
        codec = merge_codec([item["metadata"] for item in summaries])
        labels = sorted(set().union(*(item["labels"] for item in summaries)))
        for pipe in pipes:
            pipe.send((codec, labels))
        generator, discriminator = networks(codec.width, len(labels), args.hidden, args.spectral)
        weights = np.array([item["rows"] for item in summaries], dtype=float)
        weights /= weights.sum()
        history = []
        for round_number in range(args.rounds):
            payload = (generator.state_dict(), discriminator.state_dict(), args.local_steps)
            for pipe in pipes:
                pipe.send(payload)
            updates = [receive(pipe) for pipe in pipes]
            for name, network in (("generator", generator), ("discriminator", discriminator)):
                state = average([update[name] for update in updates], weights)
                network.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()})
            for client, update in enumerate(updates):
                history.append(dict(round=round_number+1, client=client,
                                    g_loss=update["g_loss"], d_loss=update["d_loss"]))
            pd.DataFrame(history).to_csv(args.out/"loss.csv", index=False)
            print(f"round {round_number+1}/{args.rounds}", flush=True)
        rng = np.random.default_rng(args.seed)
        counts = np.array([sum(item["labels"].get(label, 0) for item in summaries) for label in labels])
        codes = rng.choice(len(labels), args.rows, p=counts/counts.sum())
        generated = []
        with torch.no_grad():
            for start in range(0, args.rows, 256):
                batch = codes[start:start+256]
                condition = F.one_hot(torch.tensor(batch), len(labels)).float()
                output = generator(torch.cat([torch.randn(len(batch), 64), condition], 1))
                result = codec.decode(codec.activate(output).numpy())
                result[LABEL] = np.array(labels)[batch]
                generated.append(result)
        pd.concat(generated, ignore_index=True).to_csv(args.out/"synthetic.csv", index=False)
        torch.save(dict(generator=generator.state_dict(), discriminator=discriminator.state_dict(),
                        codec=codec, labels=labels), args.out/"checkpoint.pt")
        report = dict(architecture="Horizontal conditional GAN with FedAvg of G and D",
                      **{key: str(value) if isinstance(value, Path) else value for key,value in vars(args).items()},
                      elapsed_seconds=time.monotonic()-started, device="cpu",
                      partitions=partition_info, width=codec.width,
                      aggregation_weights=weights.tolist(),
                      assumptions=["Common field definitions and full feature availability at every client",
                                   "Local outcome labels available",
                                   "Trusted coordinator receives vocabularies, moments, counts and model updates",
                                   "All clients participate synchronously each round",
                                   "Public-data simulation groups institutions into clients using deterministic hashing",
                                   "Application overlap and row alignment are not required",
                                   "No differential privacy or secure aggregation"],
                      preprocessing="Train-only vocabulary union and aggregate log-value moments; loan term categorical",
                      optimizer="Adam reset each round; sample-weighted G and D averaging")
        (args.out/"report.json").write_text(json.dumps(report, indent=2))
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError):
                pass
            pipe.close()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()


if __name__ == "__main__":
    main()
