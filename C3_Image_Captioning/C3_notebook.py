# %% [markdown]
# # Task C3 — Image Captioning with a CNN Encoder and an LSTM Decoder
# AI-101 ML Assignment, Pool C (sequence-to-sequence, image → text).
#
# * **Encoder:** frozen ImageNet-pretrained EfficientNet-B0; features are extracted once and cached.
# * **Model 1:** "merge" architecture — image vector → dense layer; caption prefix → embedding → LSTM;
#   the two are added and passed through a dense layer to a softmax over the vocabulary.
# * **Model 2 (variation):** soft attention over the 7×7 spatial feature map (Show, Attend and Tell).
# * **Decoding:** greedy vs. beam search (k = 3 and k = 5). Metric: corpus BLEU-1…4 against all five references.
#
# Hardware note: this notebook was run on a **CPU-only** cloud machine (2 vCPUs, no GPU), so the model
# sizes and epoch counts were chosen to keep training to a few minutes per model.

# %%
import os, re, time, json, math, random, platform, warnings
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms as T
from efficientnet_pytorch import EfficientNet
import nltk
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count())
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA, FIG = "data", "figures"
IMG_DIR = f"{DATA}/Flicker8k_Dataset"
sns.set_theme(style="whitegrid", context="paper")
print("Python", platform.python_version(), "| torch", torch.__version__, "| nltk", nltk.__version__,
      "| device", DEV, "| CPU threads", torch.get_num_threads(), "| seed", SEED)

# %% [markdown]
# ## 3. Dataset: Flickr8k — 8,091 images × 5 captions

# %%
caps = {}
with open(f"{DATA}/Flickr8k.token.txt") as f:
    for line in f:
        key, cap = line.rstrip("\n").split("\t")
        img = key.split("#")[0]
        caps.setdefault(img, []).append(cap)
available = set(os.listdir(IMG_DIR))
caps = {k: v for k, v in caps.items() if k in available}
print("images with captions:", len(caps), "| captions:", sum(len(v) for v in caps.values()))
print("captions per image:", Counter(len(v) for v in caps.values()))

# %% [markdown]
# ### Split by image (6,000 / 1,000 / 1,091)
# I use the official Flickr8k train (6,000) and dev (1,000) image lists; all remaining 1,091 images
# (the official 1,000 test images plus 91 unlisted ones) form the test set. Because the split is by
# image, all five captions of an image are always in the same set.

# %%
read = lambda p: [l.strip() for l in open(p) if l.strip()]
train_imgs = [i for i in read(f"{DATA}/Flickr_8k.trainImages.txt") if i in caps]
val_imgs = [i for i in read(f"{DATA}/Flickr_8k.devImages.txt") if i in caps]
test_imgs = sorted(set(caps) - set(train_imgs) - set(val_imgs))
print(len(train_imgs), len(val_imgs), len(test_imgs))
assert not (set(train_imgs) & set(test_imgs)) and not (set(val_imgs) & set(test_imgs))

# %% [markdown]
# ## 4. Statistics and preprocessing
# Lower-case, strip punctuation and numbers, keep alphabetic tokens, add `<start>` / `<end>`.
# The vocabulary is built from **training captions only** with a minimum frequency of 5.

# %%
def clean(c):
    c = c.lower()
    c = re.sub(r"[^a-z ]", " ", c)
    return [w for w in c.split() if len(w) > 1 or w == "a"]

tok = {k: [clean(c) for c in v] for k, v in caps.items()}
train_tokens = [t for i in train_imgs for t in tok[i]]
lens = np.array([len(t) for t in train_tokens])
freq = Counter(w for t in train_tokens for w in t)
MIN_FREQ = 5
vocab_words = sorted([w for w, c in freq.items() if c >= MIN_FREQ])
itos = ["<pad>", "<start>", "<end>", "<unk>"] + vocab_words
stoi = {w: i for i, w in enumerate(itos)}
PAD, START, END, UNK = 0, 1, 2, 3
V = len(itos)
print(f"caption length (train, words): mean {lens.mean():.2f}, median {np.median(lens):.0f}, "
      f"95th pct {np.percentile(lens, 95):.0f}, max {lens.max()}")
print("vocabulary before threshold:", len(freq), "| after min_freq=5:", len(vocab_words), "| with special tokens:", V)
test_tokens = [w for i in test_imgs for t in tok[i] for w in t]
oov = np.mean([w not in stoi for w in test_tokens])
print(f"test OOV token rate w.r.t. training vocabulary: {oov:.4f}")
print("top-15 words:", freq.most_common(15))

# %%
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
axes[0].hist(lens, bins=range(1, 36), color="#4C72B0")
axes[0].set_xlabel("Caption length (words)"); axes[0].set_ylabel("Captions"); axes[0].set_title("Caption length (train)", fontsize=8)
top = freq.most_common(20)
axes[1].bar([w for w, _ in top], [c for _, c in top], color="#55A868")
axes[1].tick_params(axis="x", rotation=70, labelsize=6); axes[1].set_title("20 most frequent words (train)", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/caption_stats.png", dpi=200); plt.show()

# %% [markdown]
# ## 5. Encoder: frozen EfficientNet-B0, features cached
# Each image is resized to 224×224 and normalised with ImageNet statistics. I store the 7×7×1280
# feature map (for the attention model, float16) and its global average (1280-d, for the merge model).
# Weights: `efficientnet-b0-355c32eb.pth` from the `efficientnet_pytorch` package (ImageNet).
# The features are cached in `data/`. In the first run, extraction of all 8,091 images took about 20 minutes on the
# 2-vCPU machine (while another notebook was also running), so the timing line below is only printed when the cache is built.

# %%
FEAT_MAP, FEAT_VEC = f"{DATA}/effb0_maps.npy", f"{DATA}/effb0_vecs.npy"
all_imgs = sorted(caps)
img_index = {k: i for i, k in enumerate(all_imgs)}
if not os.path.exists(FEAT_MAP):
    weights = f"{DATA}/efficientnet-b0-355c32eb.pth"
    cnn = EfficientNet.from_name("efficientnet-b0")
    cnn.load_state_dict(torch.load(weights, map_location="cpu")); cnn.eval().to(DEV)
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    maps = np.lib.format.open_memmap(FEAT_MAP, mode="w+", dtype=np.float16, shape=(len(all_imgs), 49, 1280))
    vecs = np.zeros((len(all_imgs), 1280), dtype=np.float32)
    t0, B = time.time(), 32
    with torch.no_grad():
        for s in range(0, len(all_imgs), B):
            batch = torch.stack([tf(Image.open(f"{IMG_DIR}/{n}").convert("RGB")) for n in all_imgs[s:s + B]]).to(DEV)
            fm = cnn.extract_features(batch)                    # (B, 1280, 7, 7)
            vecs[s:s + B] = fm.mean(dim=(2, 3)).cpu().numpy()
            maps[s:s + B] = fm.flatten(2).transpose(1, 2).cpu().numpy().astype(np.float16)
    maps.flush(); np.save(FEAT_VEC, vecs)
    print(f"feature extraction: {time.time() - t0:.0f}s for {len(all_imgs)} images")
maps = np.load(FEAT_MAP, mmap_mode="r")
vecs = np.load(FEAT_VEC)
print("feature map", maps.shape, "| pooled", vecs.shape)

# %% [markdown]
# ## 5.x Data loaders (teacher forcing)
# Each training example is one (image, caption) pair. Input = `<start> w1 … wn`, target = `w1 … wn <end>`.
# Captions longer than 30 words are truncated (> 99% are shorter).

# %%
MAXLEN = 30
def encode(t):
    ids = [stoi.get(w, UNK) for w in t[:MAXLEN]]
    return [START] + ids + [END]

def make_pairs(imgs):
    return [(img_index[i], encode(t)) for i in imgs for t in tok[i]]

train_pairs, val_pairs = make_pairs(train_imgs), make_pairs(val_imgs)
print("train pairs", len(train_pairs), "| val pairs", len(val_pairs))
maps_t = torch.from_numpy(np.ascontiguousarray(maps))     # float16, kept in RAM (~1 GB)
vecs_t = torch.from_numpy(vecs)

def batches(pairs, bs, shuffle):
    # bucketing: shuffle, sort by length inside blocks of 50 batches, then shuffle the batch order.
    # This cuts padding (and the number of decoder steps per batch) without changing what is learned.
    if shuffle:
        order = np.random.permutation(len(pairs))
        block = bs * 50
        order = np.concatenate([sorted(order[s:s + block], key=lambda j: len(pairs[j][1]))
                                for s in range(0, len(order), block)])
        starts = np.random.permutation(np.arange(0, len(pairs), bs))
    else:
        order = np.argsort([len(c) for _, c in pairs], kind="stable")
        starts = np.arange(0, len(pairs), bs)
    for s in starts:
        chunk = [pairs[j] for j in order[s:s + bs]]
        L = max(len(c) for _, c in chunk)
        seq = torch.full((len(chunk), L), PAD, dtype=torch.long)
        for r, (_, c) in enumerate(chunk):
            seq[r, :len(c)] = torch.tensor(c)
        idx = torch.tensor([i for i, _ in chunk])
        yield idx, seq[:, :-1], seq[:, 1:]

# %% [markdown]
# ## Models

# %%
class MergeCaptioner(nn.Module):
    """Model 1: merge architecture (image and language combined after the LSTM)."""
    def __init__(self, V, feat_dim=1280, emb=256, hid=256, drop=0.5):
        super().__init__()
        self.img = nn.Sequential(nn.Dropout(drop), nn.Linear(feat_dim, hid), nn.ReLU())
        self.emb = nn.Embedding(V, emb, padding_idx=PAD)
        self.drop = nn.Dropout(drop)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.fc1 = nn.Linear(hid, hid)
        self.out = nn.Linear(hid, V)
    def forward(self, idx, inp):
        f = self.img(vecs_t[idx].to(DEV))                        # (B, hid)
        h, _ = self.lstm(self.drop(self.emb(inp)))               # (B, T, hid)
        z = F.relu(self.fc1(h + f.unsqueeze(1)))                 # merge: add
        return self.out(z)
    # step interface for decoding
    def init_state(self, idx):
        return {"f": self.img(vecs_t[idx].to(DEV)), "hc": None}
    def step(self, tok_ids, st):
        h, hc = self.lstm(self.emb(tok_ids).unsqueeze(1), st["hc"])
        logp = F.log_softmax(self.out(F.relu(self.fc1(h[:, 0] + st["f"]))), -1)
        return logp, {"f": st["f"], "hc": hc}, None
    @staticmethod
    def reorder(st, ix):
        hc = None if st["hc"] is None else (st["hc"][0][:, ix], st["hc"][1][:, ix])
        return {"f": st["f"][ix], "hc": hc}


class AttentionCaptioner(nn.Module):
    """Model 2: Show, Attend and Tell — additive attention over the 49 spatial locations."""
    def __init__(self, V, feat_dim=1280, proj=512, emb=256, hid=256, att=256, drop=0.5):
        super().__init__()
        # the 1280-d EfficientNet features are first projected to 512-d (keeps CPU training affordable)
        self.proj = nn.Sequential(nn.Linear(feat_dim, proj), nn.ReLU())
        self.enc = nn.Linear(proj, att)
        self.dec = nn.Linear(hid, att)
        self.v = nn.Linear(att, 1)
        self.init_h = nn.Linear(proj, hid); self.init_c = nn.Linear(proj, hid)
        self.f_beta = nn.Linear(hid, proj)                       # gating scalar from the paper
        self.emb = nn.Embedding(V, emb, padding_idx=PAD)
        self.cell = nn.LSTMCell(emb + proj, hid)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(hid, V)
    def attend(self, feats, enc_feats, h):
        e = self.v(torch.tanh(enc_feats + self.dec(h).unsqueeze(1))).squeeze(-1)   # (B, 49)
        a = F.softmax(e, dim=1)
        ctx = (a.unsqueeze(-1) * feats).sum(1) * torch.sigmoid(self.f_beta(h))
        return ctx, a
    def init_state(self, idx):
        feats = self.proj(maps_t[idx].float().to(DEV))           # (B, 49, 512)
        mean = feats.mean(1)
        return {"feats": feats, "enc": self.enc(feats), "h": torch.tanh(self.init_h(mean)), "c": torch.tanh(self.init_c(mean))}
    def step(self, tok_ids, st, train=False):
        ctx, a = self.attend(st["feats"], st["enc"], st["h"])
        h, c = self.cell(torch.cat([self.emb(tok_ids), ctx], -1), (st["h"], st["c"]))
        logits = self.out(self.drop(h) if train else h)
        return (logits if train else F.log_softmax(logits, -1)), {**st, "h": h, "c": c}, a
    def forward(self, idx, inp):
        st = self.init_state(idx); outs, alphas = [], []
        for t in range(inp.size(1)):
            lo, st, a = self.step(inp[:, t], st, train=True)
            outs.append(lo); alphas.append(a)
        self._alphas = torch.stack(alphas, 1)
        return torch.stack(outs, 1)
    @staticmethod
    def reorder(st, ix):
        return {k: v[ix] for k, v in st.items()}

# %% [markdown]
# ## Training loop with early stopping on validation loss
# Adam, lr 5e-4 for both models, batch 128, gradient clipping 5, patience 2 (max 15 / 20 epochs), best checkpoint
# kept in memory and saved to `data/` (checkpoints are git-ignored). The attention model also uses the
# doubly-stochastic attention regulariser (λ = 1) from Xu et al. (2015).

# %%
def run_epoch(model, pairs, opt=None, bs=128, att_reg=0.0):
    train = opt is not None
    model.train(train)
    tot, ntok = 0.0, 0
    with torch.set_grad_enabled(train):
        for idx, inp, tgt in batches(pairs, bs, shuffle=train):
            inp, tgt = inp.to(DEV), tgt.to(DEV)
            logits = model(idx, inp)
            loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), ignore_index=PAD, reduction="sum")
            n = (tgt != PAD).sum().item()
            if train:
                obj = loss / n
                if att_reg and hasattr(model, "_alphas"):
                    mask = (inp != PAD).float().unsqueeze(-1)
                    obj = obj + att_reg * ((1 - (model._alphas * mask).sum(1)) ** 2).mean()
                opt.zero_grad(); obj.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item(); ntok += n
    return tot / ntok

def fit(model, name, epochs, lr, patience=2, att_reg=0.0):
    torch.manual_seed(SEED); np.random.seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, best, best_state, bad = [], 1e9, None, 0
    t_start = time.time()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_pairs, opt, att_reg=att_reg)
        va = run_epoch(model, val_pairs)
        hist.append({"epoch": ep, "train_loss": tr, "val_loss": va})
        print(f"[{name}] epoch {ep:2d}  train {tr:.4f}  val {va:.4f}  ({time.time() - t0:.0f}s)")
        if va < best - 1e-4:
            best, bad = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, f"{DATA}/{name}_best.pt")
        else:
            bad += 1
            if bad >= patience:
                print(f"early stopping after epoch {ep}"); break
    model.load_state_dict(best_state)
    mins = (time.time() - t_start) / 60
    print(f"[{name}] best val loss {best:.4f}; total training time {mins:.1f} min")
    return pd.DataFrame(hist), mins

merge = MergeCaptioner(V).to(DEV)
print("Model 1 parameters:", sum(p.numel() for p in merge.parameters()))
hist_merge, time_merge = fit(merge, "merge", epochs=15, lr=5e-4)

# %%
attn = AttentionCaptioner(V).to(DEV)
print("Model 2 parameters:", sum(p.numel() for p in attn.parameters()))
hist_attn, time_attn = fit(attn, "attention", epochs=20, lr=5e-4, att_reg=1.0)

# %%
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
for ax, h, n in [(axes[0], hist_merge, "Model 1: merge"), (axes[1], hist_attn, "Model 2: attention")]:
    ax.plot(h.epoch, h.train_loss, "o-", ms=3, label="train"); ax.plot(h.epoch, h.val_loss, "s-", ms=3, label="validation")
    ax.set_xlabel("Epoch"); ax.set_title(n, fontsize=8); ax.legend(fontsize=6)
axes[0].set_ylabel("Cross-entropy per token")
plt.tight_layout(); plt.savefig(f"{FIG}/loss_curves.png", dpi=200); plt.show()

# %% [markdown]
# ## Decoding: greedy and beam search
# Beam search keeps the k best partial captions by summed log-probability; finished hypotheses are
# ranked by length-normalised log-probability. Max length 30.

# %%
@torch.no_grad()
def greedy(model, imgs, bs=256):
    model.eval(); res = []
    for s in range(0, len(imgs), bs):
        idx = torch.tensor([img_index[i] for i in imgs[s:s + bs]])
        st = model.init_state(idx)
        tokv = torch.full((len(idx),), START, dtype=torch.long, device=DEV)
        out = torch.zeros(len(idx), MAXLEN, dtype=torch.long)
        for t in range(MAXLEN):
            logp, st, _ = model.step(tokv, st)
            tokv = logp.argmax(-1); out[:, t] = tokv.cpu()
        for row in out.tolist():
            words = []
            for w in row:
                if w == END: break
                words.append(itos[w])
            res.append(words)
    return res

@torch.no_grad()
def beam(model, img, k):
    model.eval()
    idx = torch.tensor([img_index[img]] * k)
    st = model.init_state(idx)
    seqs = [[START]] * 1; scores = torch.zeros(1, device=DEV)
    st = model.reorder(st, torch.tensor([0]))
    tokv = torch.tensor([START], device=DEV)
    finished = []
    for t in range(MAXLEN):
        logp, st, _ = model.step(tokv, st)                       # (n, V)
        cand = (scores.unsqueeze(1) + logp).view(-1)
        top_s, top_i = cand.topk(min(k, cand.numel()))
        prev, nxt = top_i // V, top_i % V
        new_seqs, keep, keep_s = [], [], []
        for s_, p, w in zip(top_s.tolist(), prev.tolist(), nxt.tolist()):
            seq = seqs[p] + [w]
            if w == END:
                finished.append((s_ / (len(seq) - 1), seq))
            else:
                new_seqs.append(seq); keep.append(p); keep_s.append(s_)
        if len(finished) >= k or not new_seqs:
            break
        seqs = new_seqs; scores = torch.tensor(keep_s, device=DEV)
        st = model.reorder(st, torch.tensor(keep)); tokv = torch.tensor([s[-1] for s in seqs], device=DEV)
    if not finished:
        finished = [(scores[0].item() / len(seqs[0]), seqs[0] + [END])]
    best = max(finished, key=lambda x: x[0])[1]
    return [itos[w] for w in best[1:-1]]

refs = [tok[i] for i in test_imgs]
sm = SmoothingFunction().method1
def bleu_scores(hyps):
    return {f"BLEU-{n}": corpus_bleu(refs, hyps, weights=tuple([1 / n] * n + [0] * (4 - n))) for n in range(1, 5)}

# %%
results, outputs, timing = {}, {}, {}
for mname, model in [("Model 1 (merge)", merge), ("Model 2 (attention)", attn)]:
    t0 = time.time(); outputs[(mname, "greedy")] = greedy(model, test_imgs); timing[(mname, "greedy")] = time.time() - t0
    for k in (3, 5):
        t0 = time.time()
        outputs[(mname, f"beam k={k}")] = [beam(model, i, k) for i in test_imgs]
        timing[(mname, f"beam k={k}")] = time.time() - t0
    for dec in ["greedy", "beam k=3", "beam k=5"]:
        h = outputs[(mname, dec)]
        results[(mname, dec)] = {**bleu_scores(h), "distinct words": len({w for c in h for w in c}),
                                 "unique captions": len({" ".join(c) for c in h}),
                                 "avg length": np.mean([len(c) for c in h]),
                                 "decode s": round(timing[(mname, dec)], 1)}
res_df = pd.DataFrame(results).T
res_df.index.names = ["model", "decoding"]
res_df.round(4)

# %%
ref_vocab = {w for r in refs for c in r for w in c}
print("distinct words in the 5,455 human reference captions of the test set:", len(ref_vocab))
print("training vocabulary available to the models:", V - 4)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
plot = res_df["BLEU-4"].unstack()
plot.plot.bar(ax=ax, rot=0, width=0.75)
ax.set_ylabel("Corpus BLEU-4 (test)"); ax.set_xlabel(""); ax.legend(fontsize=6, title=None)
ax.tick_params(axis="x", labelsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/bleu4_bar.png", dpi=200); plt.show()

# %% [markdown]
# ## Error analysis
# Most frequent generated captions (genericity), and six examples — three good and three poor —
# for the best configuration, ranked by sentence-level BLEU-4 (smoothed).

# %%
best_cfg = res_df["BLEU-4"].idxmax()
print("best configuration:", best_cfg)
hyp = outputs[best_cfg]
for cfg in [("Model 1 (merge)", "greedy"), ("Model 1 (merge)", "beam k=5"), best_cfg]:
    cnt = Counter(" ".join(c) for c in outputs[cfg])
    print(f"\n{cfg}: 5 most common captions")
    for c, n in cnt.most_common(5): print(f"  {n:3d} × {c}")

# %%
sb = np.array([sentence_bleu(r, h, smoothing_function=sm) for r, h in zip(refs, hyp)])
order = np.argsort(sb)
good, poor = order[::-1][:3], order[:3]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
for ax, j, tag in zip(axes.ravel(), list(good) + list(poor), ["good"] * 3 + ["poor"] * 3):
    ax.imshow(Image.open(f"{IMG_DIR}/{test_imgs[j]}")); ax.axis("off")
    ax.set_title(f"[{tag}, BLEU-4={sb[j]:.2f}]\nM: {' '.join(hyp[j])}\nR: {' '.join(refs[j][0])}", fontsize=5.5, loc="left")
plt.tight_layout(); plt.savefig(f"{FIG}/examples.png", dpi=200); plt.show()
for j in list(good) + list(poor):
    print(test_imgs[j], "| model:", " ".join(hyp[j]))
    for r in refs[j]: print("      ref:", " ".join(r))

# %% [markdown]
# ### Counting, colour, action and gender errors
# A simple automatic check on the test set for the best configuration: if the generated caption uses a
# colour / number / gendered word, is that word supported by **at least one** of the five references?

# %%
groups = {
    "colour": {"black", "white", "brown", "red", "blue", "green", "yellow", "orange", "pink", "purple", "grey", "gray"},
    "number": {"two", "three", "four", "five", "group", "several", "many"},
    "gender": {"man", "woman", "boy", "girl", "men", "women", "boys", "girls", "lady", "guy"},
}
rows = []
for g, words in groups.items():
    used = unsupported = 0
    for h, r in zip(hyp, refs):
        rw = {w for c in r for w in c}
        for w in set(h) & words:
            used += 1; unsupported += w not in rw
    rows.append({"word group": g, "uses in captions": used, "not in any reference": unsupported,
                 "unsupported %": round(100 * unsupported / max(used, 1), 1)})
err_df = pd.DataFrame(rows).set_index("word group")
err_df

# %%
# gender words: how often does the model say "man" when the references describe a woman/girl, and vice versa?
male, female = {"man", "boy", "men", "boys", "guy"}, {"woman", "girl", "women", "girls", "lady"}
m2f = sum(bool(set(h) & male) and not any(set(c) & male for c in r) and any(set(c) & female for c in r) for h, r in zip(hyp, refs))
f2m = sum(bool(set(h) & female) and not any(set(c) & female for c in r) and any(set(c) & male for c in r) for h, r in zip(hyp, refs))
print("captions saying male when all references that mention gender say female:", m2f)
print("captions saying female when references say male:", f2m)
print("male-word captions:", sum(bool(set(h) & male) for h in hyp), "| female-word captions:", sum(bool(set(h) & female) for h in hyp))

# %% [markdown]
# ### Attention maps (Model 2) for two test images

# %%
@torch.no_grad()
def greedy_with_alpha(img):
    attn.eval(); st = attn.init_state(torch.tensor([img_index[img]]))
    tokv = torch.tensor([START], device=DEV); words, al = [], []
    for _ in range(MAXLEN):
        logp, st, a = attn.step(tokv, st); tokv = logp.argmax(-1)
        if tokv.item() == END: break
        words.append(itos[tokv.item()]); al.append(a[0].view(7, 7).cpu().numpy())
    return words, al

fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.8))
for r, j in enumerate(good[:2]):
    img = test_imgs[j]; words, al = greedy_with_alpha(img)
    im = np.asarray(Image.open(f"{IMG_DIR}/{img}").convert("RGB").resize((224, 224)))
    for c in range(6):
        ax = axes[r, c]; ax.axis("off")
        if c < len(words):
            ax.imshow(im); ax.imshow(np.kron(al[c], np.ones((32, 32))), alpha=0.55, cmap="jet")
            ax.set_title(words[c], fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/attention_maps.png", dpi=200); plt.show()

# %%
print(f"Training time on CPU: Model 1 {time_merge:.1f} min, Model 2 {time_attn:.1f} min")
