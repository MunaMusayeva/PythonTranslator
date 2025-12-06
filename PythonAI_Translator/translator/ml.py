import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

pair_data = [
    ("i live here", "men burada yasayiram"),
    ("you are strong", "sen guclusen"),
    ("you live here", "sen burada yashayirsan"),
    ("you play game", "sen oyun oynayirsan"),
    ("you love here", "sen burani sevirsen"),
    ("she lives strong", "o guclu yashayir"),
    ("she is strong", "o gucludur"),
    ("i love programming", "men proqramlasdirmagi sevirəm"),
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

src_word2idx, src_idx2word = {}, {}
tgt_word2idx, tgt_idx2word = {}, {}

SRC_VOCAB_SIZE = 0
TGT_VOCAB_SIZE = 0
PAD_IDX = 0
SOS_IDX = 0
EOS_IDX = 0
max_src_len = 0
max_tgt_len = 0
model = None

def build_vocab(sentences):
    word2idx = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
    idx2word = {idx: w for w, idx in word2idx.items()}
    idx = 4
    for sent in sentences:
        for w in sent.split():
            if w not in word2idx:
                word2idx[w] = idx
                idx2word[idx] = w
                idx += 1
    return word2idx, idx2word


def encode_src(sentence: str):
    return [src_word2idx.get(w, src_word2idx["<unk>"]) for w in sentence.split()]


def encode_tgt(sentence: str):
    ids = [SOS_IDX]
    ids += [tgt_word2idx.get(w, tgt_word2idx["<unk>"]) for w in sentence.split()]
    ids.append(EOS_IDX)
    return ids


def pad_seq(seq, max_len, pad_value=0):
    return seq + [pad_value] * (max_len - len(seq))


class ToyDataset(Dataset):
    def __init__(self, pairs, max_src, max_tgt):
        self.data = []
        for src, tgt in pairs:
            src_ids = encode_src(src)
            tgt_ids = encode_tgt(tgt)

            src_padded = pad_seq(src_ids, max_src, pad_value=src_word2idx["<pad>"])
            tgt_padded = pad_seq(tgt_ids, max_tgt, pad_value=PAD_IDX)

            self.data.append(
                (
                    torch.tensor(src_padded, dtype=torch.long),
                    torch.tensor(tgt_padded, dtype=torch.long),
                )
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)

    def forward(self, src):
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        return hidden


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear(hid_dim, output_dim)

    def forward(self, input_token, hidden):
        input_token = input_token.unsqueeze(1)
        embedded = self.embedding(input_token)
        output, hidden = self.rnn(embedded, hidden)
        logits = self.fc_out(output.squeeze(1))
        return logits, hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = TGT_VOCAB_SIZE

        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)

        hidden = self.encoder(src)
        input_token = tgt[:, 0]  # <sos>

        for t in range(1, tgt_len):
            output, hidden = self.decoder(input_token, hidden)
            outputs[:, t] = output

            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)

            input_token = tgt[:, t] if teacher_force else top1

        return outputs

def train_model(epochs: int = 200, lr: float = 0.01):
    global src_word2idx, src_idx2word, tgt_word2idx, tgt_idx2word
    global SRC_VOCAB_SIZE, TGT_VOCAB_SIZE
    global PAD_IDX, SOS_IDX, EOS_IDX
    global max_src_len, max_tgt_len
    global model

    src_sentences = [s.lower() for s, _ in pair_data]
    tgt_sentences = [t.lower() for _, t in pair_data]

    src_word2idx, src_idx2word = build_vocab(src_sentences)
    tgt_word2idx, tgt_idx2word = build_vocab(tgt_sentences)

    SRC_VOCAB_SIZE = len(src_word2idx)
    TGT_VOCAB_SIZE = len(tgt_word2idx)

    PAD_IDX = tgt_word2idx["<pad>"]
    SOS_IDX = tgt_word2idx["<sos>"]
    EOS_IDX = tgt_word2idx["<eos>"]

    tmp_src = [s.split() for s in src_sentences]
    tmp_tgt = [t.split() for t in tgt_sentences]
    max_src_len = max(len(s) for s in tmp_src)
    max_tgt_len = max(len(t) + 2 for t in tmp_tgt)  # <sos>, <eos>

    dataset = ToyDataset(
        [(s.lower(), t.lower()) for s, t in pair_data],
        max_src_len,
        max_tgt_len,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    EMB_DIM = 32
    HID_DIM = 64

    encoder = Encoder(SRC_VOCAB_SIZE, EMB_DIM, HID_DIM)
    decoder = Decoder(TGT_VOCAB_SIZE, EMB_DIM, HID_DIM)
    model = Seq2Seq(encoder, decoder, device).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for src_batch, tgt_batch in loader:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)

            optimizer.zero_grad()
            output = model(src_batch, tgt_batch, teacher_forcing_ratio=0.7)

            output_dim = output.shape[-1]
            output = output[:, 1:].reshape(-1, output_dim)
            tgt = tgt_batch[:, 1:].reshape(-1)

            loss = criterion(output, tgt)
            loss.backward()
            optimizer.step()


train_model(epochs=200)

def translate_sentence(sentence: str, max_len: int = 20) -> str:
    sentence = sentence.lower().strip()
    if not sentence or model is None:
        return ""

    model.eval()
    with torch.no_grad():
        src_ids = encode_src(sentence)
        src_padded = pad_seq(src_ids, max_src_len, pad_value=src_word2idx["<pad>"])
        src_tensor = torch.tensor(src_padded, dtype=torch.long).unsqueeze(0).to(device)

        hidden = model.encoder(src_tensor)
        input_token = torch.tensor([SOS_IDX], dtype=torch.long).to(device)

        result_indices = []
        for _ in range(max_len):
            output, hidden = model.decoder(input_token, hidden)
            top1 = output.argmax(1)
            if top1.item() == EOS_IDX:
                break
            result_indices.append(top1.item())
            input_token = top1

    words = [tgt_idx2word[i] for i in result_indices]
    return " ".join(words)

def add_training_example(en_sentence: str, az_sentence: str):
    en_sentence = en_sentence.lower().strip()
    az_sentence = az_sentence.lower().strip()
    if not en_sentence or not az_sentence:
        return
    pair_data.append((en_sentence, az_sentence))
    train_model(epochs=150)
