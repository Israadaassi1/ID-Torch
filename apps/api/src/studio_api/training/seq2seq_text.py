"""Token handling and greedy decoding for encoder-decoder models, as source.

The trainer and the prediction script both splice it in (neither can import
studio_api), so a model is served with the tokens it was trained on. The model
takes one row of src_len + tgt_len ids and answers (tgt_len, vocabulary).
"""

SEQ2SEQ_SOURCE = r'''
PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>")


def tokenize(text):
    # Words and single punctuation marks, in any alphabet.
    return re.findall(r"\w+|[^\w\s]", text.lower())


def encode_ids(tokens, vocab):
    return [vocab.get(tok, UNK) for tok in tokens]


def pad(ids, length):
    return ids[:length] + [PAD] * (length - len(ids))


def greedy_decode(model, source, tgt_len, words):
    """The model's own answer: each word chosen from those it has given so far.
    `source` is (batch, src_len); `words` is the size of the target vocabulary."""
    target = torch.full((len(source), tgt_len), PAD, dtype=torch.long, device=source.device)
    target[:, 0] = BOS
    answer = target.clone()
    answer[:, 0] = PAD
    done = torch.zeros(len(source), dtype=torch.bool, device=source.device)
    for step in range(tgt_len):
        scores = model(torch.cat([source, target], dim=1))[:, step, :words].clone()
        scores[:, [PAD, UNK, BOS]] = float("-inf")
        chosen = scores.argmax(dim=-1).masked_fill(done, PAD)
        answer[:, step] = chosen
        done = done | (chosen == EOS)
        if done.all():
            break
        if step + 1 < tgt_len:
            target[:, step + 1] = chosen
    return answer


def until_eos(ids):
    words = []
    for i in ids:
        if i in (EOS, PAD):
            break
        words.append(i)
    return words
'''
