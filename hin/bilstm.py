import torch
import torch.nn as nn
import numpy as np
import math

device = "cuda" if torch.cuda.is_available() else "cpu"


# ===================================================
#  1️⃣  Single LSTM Cell (same as before)
# ===================================================
class LSTMCell:
    def __init__(self, input_dim, hidden_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        limit = np.sqrt(1.0 / hidden_dim)
        combined_dim = input_dim + hidden_dim

        self.W_f = torch.tensor(np.random.uniform(-limit, limit, (hidden_dim, combined_dim)),
                                dtype=torch.float32, requires_grad=True, device=device)
        self.b_f = torch.zeros(hidden_dim, requires_grad=True, device=device)

        self.W_i = torch.tensor(np.random.uniform(-limit, limit, (hidden_dim, combined_dim)),
                                dtype=torch.float32, requires_grad=True, device=device)
        self.b_i = torch.zeros(hidden_dim, requires_grad=True, device=device)

        self.W_c = torch.tensor(np.random.uniform(-limit, limit, (hidden_dim, combined_dim)),
                                dtype=torch.float32, requires_grad=True, device=device)
        self.b_c = torch.zeros(hidden_dim, requires_grad=True, device=device)

        self.W_o = torch.tensor(np.random.uniform(-limit, limit, (hidden_dim, combined_dim)),
                                dtype=torch.float32, requires_grad=True, device=device)
        self.b_o = torch.zeros(hidden_dim, requires_grad=True, device=device)

    def forward(self, x, h_prev, c_prev):
        x_cat = torch.cat((h_prev, x), dim=0)
        f_t = torch.sigmoid(self.W_f @ x_cat + self.b_f)
        i_t = torch.sigmoid(self.W_i @ x_cat + self.b_i)
        c_hat_t = torch.tanh(self.W_c @ x_cat + self.b_c)
        c_t = f_t * c_prev + i_t * c_hat_t
        o_t = torch.sigmoid(self.W_o @ x_cat + self.b_o)
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


# ===================================================
#  2️⃣  Encoder using BiLSTM (Forward + Backward)
# ===================================================
class BiLSTMEncoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, vocab_size):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Embedding
        self.embeddings = torch.tensor(
            np.random.uniform(-0.1, 0.1, (vocab_size, emb_dim)),
            dtype=torch.float32, requires_grad=True, device=device
        )

        # Forward and backward LSTMs
        self.lstm_fwd = LSTMCell(emb_dim, hidden_dim)
        self.lstm_bwd = LSTMCell(emb_dim, hidden_dim)

        # Parameters
        self.parameters_list = [
            self.embeddings,
            # forward
            self.lstm_fwd.W_f, self.lstm_fwd.W_i, self.lstm_fwd.W_c, self.lstm_fwd.W_o,
            self.lstm_fwd.b_f, self.lstm_fwd.b_i, self.lstm_fwd.b_c, self.lstm_fwd.b_o,
            # backward
            self.lstm_bwd.W_f, self.lstm_bwd.W_i, self.lstm_bwd.W_c, self.lstm_bwd.W_o,
            self.lstm_bwd.b_f, self.lstm_bwd.b_i, self.lstm_bwd.b_c, self.lstm_bwd.b_o,
        ]

    def forward(self, src_seq):
        seq_len = len(src_seq)
        h_f, c_f = torch.zeros(self.hidden_dim, device=device), torch.zeros(self.hidden_dim, device=device)
        h_b, c_b = torch.zeros(self.hidden_dim, device=device), torch.zeros(self.hidden_dim, device=device)

        outputs_f, outputs_b = [], []

        # Forward direction
        for token in src_seq:
            x_t = self.embeddings[token]
            h_f, c_f = self.lstm_fwd.forward(x_t, h_f, c_f)
            outputs_f.append(h_f)

        # Backward direction
        for token in reversed(src_seq):
            x_t = self.embeddings[token]
            h_b, c_b = self.lstm_bwd.forward(x_t, h_b, c_b)
            outputs_b.append(h_b)
        outputs_b.reverse()

        # Concatenate forward & backward
        outputs = [torch.cat((outputs_f[t], outputs_b[t]), dim=0) for t in range(seq_len)]

        # Final context = concatenated last forward + backward
        context = torch.cat((h_f, h_b), dim=0)
        return torch.stack(outputs), context


# ===================================================
#  3️⃣  Decoder using Unidirectional LSTM
# ===================================================
class LSTMDecoder(nn.Module):
    def __init__(self, emb_dim, hidden_dim, output_dim, vocab_size):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.embeddings = torch.tensor(
            np.random.uniform(-0.1, 0.1, (vocab_size, emb_dim)),
            dtype=torch.float32, requires_grad=True, device=device
        )

        self.lstm = LSTMCell(emb_dim, hidden_dim)

        # Output projection
        limit = np.sqrt(1.0 / hidden_dim)
        self.W_out = torch.tensor(
            np.random.uniform(-limit, limit, (output_dim, hidden_dim)),
            dtype=torch.float32, requires_grad=True, device=device
        )
        self.b_out = torch.zeros(output_dim, requires_grad=True, device=device)

        self.parameters_list = [
            self.embeddings,
            self.lstm.W_f, self.lstm.W_i, self.lstm.W_c, self.lstm.W_o,
            self.lstm.b_f, self.lstm.b_i, self.lstm.b_c, self.lstm.b_o,
            self.W_out, self.b_out
        ]

    def forward(self, tgt_seq, context):
        h_t = context[:self.hidden_dim]  # use forward half
        c_t = torch.zeros_like(h_t, device=device)
        outputs = []
        for token in tgt_seq:
            x_t = self.embeddings[token]
            h_t, c_t = self.lstm.forward(x_t, h_t, c_t)
            o_t = h_t @ self.W_out.T + self.b_out
            outputs.append(torch.log_softmax(o_t, dim=0))
        return torch.stack(outputs)


# ===================================================
#  4️⃣  Seq2Seq Model
# ===================================================
class Seq2Seq(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, src_vocab, tgt_vocab):
        super().__init__()
        self.encoder = BiLSTMEncoder(input_dim, emb_dim, hidden_dim, src_vocab)
        self.decoder = LSTMDecoder(emb_dim, hidden_dim, tgt_vocab, tgt_vocab)

    def forward(self, src_seq, tgt_seq):
        encoder_outputs, context = self.encoder(src_seq)
        outputs = self.decoder(tgt_seq, context)
        return outputs


# ===================================================
#  5️⃣  Example Usage
# ===================================================
src_vocab_size = 100  # English characters
tgt_vocab_size = 120  # Hindi characters
emb_dim = 64
hidden_dim = 32

model = Seq2Seq(input_dim=src_vocab_size, emb_dim=emb_dim, hidden_dim=hidden_dim,
                src_vocab=src_vocab_size, tgt_vocab=tgt_vocab_size).to(device)

# Example fake sequence
src_seq = torch.tensor([3, 7, 10, 15, 8], dtype=torch.long).to(device)
tgt_seq = torch.tensor([4, 9, 12, 18, 20], dtype=torch.long).to(device)

output = model(src_seq, tgt_seq)
print("Output shape:", output.shape)  # (seq_len, tgt_vocab)
