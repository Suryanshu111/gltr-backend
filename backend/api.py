# api.py
import numpy as np
import torch
import time
from typing import List, Tuple

from transformers import (
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    BertTokenizer,
    BertForMaskedLM,
)

from .class_register import register_api


class AbstractLanguageChecker:
    """
    Abstract Class that defines the Backend API of GLTR.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def check_probabilities(self, in_text: str, topk: int = 40):
        raise NotImplementedError

    def postprocess(self, token: str) -> str:
        raise NotImplementedError


def top_k_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Keep only top-k logits (per row if logits is 2D).
    """
    if k == 0:
        return logits
    if logits.dim() == 1:
        values, _ = torch.topk(logits, k)
        min_value = values[-1]
        return torch.where(logits < min_value, torch.tensor(-1e10, dtype=logits.dtype, device=logits.device), logits)
    else:
        values, _ = torch.topk(logits, k)
        min_values = values[:, -1].unsqueeze(-1)  # [batch, 1]
        return torch.where(logits < min_values, torch.ones_like(logits) * -1e10, logits)


@register_api(name="gpt-2-small")
class LM(AbstractLanguageChecker):
    def __init__(self, model_name_or_path="gpt2"):
        super(LM, self).__init__()
        # Use fast tokenizer for speed
        self.enc = GPT2TokenizerFast.from_pretrained(model_name_or_path)
        self.model = GPT2LMHeadModel.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

        # choose BOS if available else EOS
        bos_id = self.enc.bos_token_id if self.enc.bos_token_id is not None else self.enc.eos_token_id
        self.start_token = torch.tensor([[bos_id]], dtype=torch.long, device=self.device)  # shape [1,1]

        print(f"Loaded GPT-2 model! on {self.device}")

    def check_probabilities(self, in_text: str, topk: int = 40):
        """
        Returns payload with keys:
        - bpe_strings: list[str]
        - real_topk: list[(rank, prob)]
        - pred_topk: list[list[(token_str, prob)]]
        """
        # tokenize (no special tokens, we add BOS ourselves)
        encoded = self.enc(in_text, return_tensors="pt", add_special_tokens=False)
        input_ids_no_bos = encoded["input_ids"].to(self.device)  # [1, seq]
        # concat BOS at left
        input_ids = torch.cat([self.start_token, input_ids_no_bos], dim=1)  # [1, L]

        with torch.no_grad():
            outputs = self.model(input_ids)  # ModelOutput
            logits_all = outputs.logits  # [1, L, V]

        # We use logits for positions 0..L-2 to predict tokens 1..L-1
        logits = logits_all[:, :-1, :]  # [1, L-1, V]
        logits = logits.squeeze(0)  # [L-1, V]
        probs = torch.softmax(logits, dim=-1)  # [L-1, V]

        # targets (actual next tokens)
        y = input_ids[:, 1:].squeeze(0)  # [L-1] (values on device)

        # sorted predictions (descending)
        sorted_preds = torch.argsort(probs, dim=-1, descending=True).cpu()  # [L-1, V] on cpu

        # compute rank (position) of true token in sorted preds
        real_topk_pos: List[int] = []
        for i in range(y.shape[0]):
            true_id = int(y[i].item())
            row = sorted_preds[i]
            where = (row == true_id).nonzero(as_tuple=False)
            if where.numel() == 0:
                # not found (shouldn't happen), give big rank
                real_topk_pos.append(10**9)
            else:
                real_topk_pos.append(int(where[0].item()))

        # probability of true tokens
        idxs = torch.arange(0, y.shape[0], device=probs.device)
        real_topk_probs = probs[idxs, y.to(probs.device)].cpu().numpy().round(5).tolist()
        real_topk = list(zip(real_topk_pos, real_topk_probs))

        # tokens (include the BOS token so indices line up visually)
        bpe_ids = input_ids.squeeze(0).cpu().tolist()  # list of ids
        bpe_strings = self.enc.convert_ids_to_tokens(bpe_ids)
        bpe_strings = [self.postprocess(t) for t in bpe_strings]

        # top-k predicted tokens and their probs for each position
        topk_vals, topk_inds = torch.topk(probs, k=min(topk, probs.shape[1]), dim=-1)  # [L-1, K], [L-1, K]
        pred_topk: List[List[Tuple[str, float]]] = []
        for i in range(topk_inds.shape[0]):
            inds_i = topk_inds[i].cpu().tolist()
            vals_i = topk_vals[i].cpu().numpy().tolist()
            toks = self.enc.convert_ids_to_tokens(inds_i)
            pred_topk.append([(self.postprocess(toks[j]), float(vals_i[j])) for j in range(len(toks))])

        payload = {"bpe_strings": bpe_strings, "real_topk": real_topk, "pred_topk": pred_topk}

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return payload

    def sample_unconditional(self, length: int = 100, topk: int = 5, temperature: float = 1.0):
        """
        Simple unconditional sampler starting from BOS.
        """
        context = self.start_token  # [1,1] on device
        output = context

        with torch.no_grad():
            past = None
            for _ in range(length):
                # Use past_key_values for efficiency if available
                outputs = self.model(output, past_key_values=past)
                logits = outputs.logits[:, -1, :] / max(temperature, 1e-8)  # [1, V]
                past = outputs.past_key_values if hasattr(outputs, "past_key_values") else None

                filtered = top_k_logits(logits, k=topk)
                probs = torch.softmax(filtered, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)  # [1,1]
                output = torch.cat((output, next_token), dim=1)

        # drop initial BOS for decoding
        out_ids = output[0].tolist()[1:]
        return self.enc.decode(out_ids)

    def postprocess(self, token: str) -> str:
        # Keep a compact mapping like original; tokens from GPT-2 fast tokenizer
        if token.startswith("Ġ"):
            return "\u0120" + token[1:]
        if token.startswith("Ċ"):
            return "\u010A" + token[1:]
        return token


# If you want to register BERT API, uncomment the decorator
# @register_api(name='BERT')
class BERTLM(AbstractLanguageChecker):
    def __init__(self, model_name_or_path="bert-base-cased"):
        super(BERTLM, self).__init__()
        self.tokenizer = BertTokenizer.from_pretrained(model_name_or_path)
        self.model = BertForMaskedLM.from_pretrained(model_name_or_path)
        self.model.to(self.device)
        self.model.eval()

        # BERT-specific tokens
        self.mask_tok_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
        self.pad_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.pad_token)
        print("Loaded BERT model!")

    def check_probabilities(self, in_text: str, topk: int = 40, max_context: int = 20, batch_size: int = 20):
        """
        For each token, mask it and ask BERT to predict the token.
        This implementation uses sliding windows and batches to be efficient.
        Returns: payload similar to GPT-2.
        """
        # Add special tokens explicitly (CLS/SEP)
        tokenized = self.tokenizer.tokenize(in_text)
        if len(tokenized) == 0:
            return {"bpe_strings": [], "real_topk": [], "pred_topk": []}

        token_ids = self.tokenizer.convert_tokens_to_ids(tokenized)
        # Build full sequence with [CLS] and [SEP]
        full_ids = [self.tokenizer.cls_token_id] + token_ids + [self.tokenizer.sep_token_id]
        seq_len = len(full_ids)

        # Prepare batches of windows where the mask sits in center
        input_batches = []
        target_batches = []

        # Build per-mask position windows
        for mask_index in range(1, seq_len - 1):  # skip CLS(0) and SEP(last)
            # create copy
            window = full_ids.copy()
            # mask the current token
            window[mask_index] = self.mask_tok_id

            # Determine window slice
            left = max(0, mask_index - max_context)
            right = min(seq_len, mask_index + max_context + 1)
            window_slice = window[left:right]

            # pad to length 2*max_context+1 if needed
            needed = (2 * max_context + 1) - len(window_slice)
            if needed > 0:
                # pad on right
                window_slice = window_slice + [self.pad_id] * needed

            input_batches.append(torch.tensor(window_slice, dtype=torch.long, device=self.device).unsqueeze(0))  # [1, Lw]
            target_batches.append(torch.tensor(full_ids[mask_index], dtype=torch.long, device=self.device).unsqueeze(0))

            # batch when enough collected
            if len(input_batches) >= batch_size:
                yield_inputs = torch.cat(input_batches, dim=0)  # [B, Lw]
                yield_targets = torch.cat(target_batches, dim=0)  # [B]
                # process batch
                # NOTE: we'll reuse code below outside this loop
                break

        # Instead of the complex batching above, we'll create all batches in groups:
        all_input_batches = []
        all_target_batches = []
        cur_inputs = []
        cur_targets = []

        for mask_index in range(1, seq_len - 1):
            window = full_ids.copy()
            window[mask_index] = self.mask_tok_id
            left = max(0, mask_index - max_context)
            right = min(seq_len, mask_index + max_context + 1)
            window_slice = window[left:right]
            needed = (2 * max_context + 1) - len(window_slice)
            if needed > 0:
                window_slice = window_slice + [self.pad_id] * needed

            cur_inputs.append(torch.tensor(window_slice, dtype=torch.long, device=self.device).unsqueeze(0))
            cur_targets.append(torch.tensor(full_ids[mask_index], dtype=torch.long, device=self.device).unsqueeze(0))

            if len(cur_inputs) >= batch_size:
                all_input_batches.append(torch.cat(cur_inputs, dim=0))
                all_target_batches.append(torch.cat(cur_targets, dim=0))
                cur_inputs = []
                cur_targets = []

        if len(cur_inputs) > 0:
            all_input_batches.append(torch.cat(cur_inputs, dim=0))
            all_target_batches.append(torch.cat(cur_targets, dim=0))

        real_topk = []
        pred_topk = []
        bpe_strings = [self.postprocess(t) for t in tokenized]

        with torch.no_grad():
            for src_batch, tgt_batch in zip(all_input_batches, all_target_batches):
                outputs = self.model(src_batch)
                logits = outputs.logits  # [B, Lw, V]
                center_idx = max_context  # masked token is placed at center after padding logic
                masked_logits = logits[:, center_idx, :]  # [B, V]
                probs = torch.softmax(masked_logits, dim=-1)  # [B, V]

                # ranks and probs
                sorted_preds = torch.argsort(probs, dim=-1, descending=True).cpu()  # [B, V]
                for i in range(probs.shape[0]):
                    true_id = int(tgt_batch[i].item())
                    row = sorted_preds[i]
                    where = (row == true_id).nonzero(as_tuple=False)
                    rank = int(where[0].item()) if where.numel() > 0 else 10**9
                    prob = float(probs[i, true_id].cpu().item())
                    real_topk.append((rank, round(prob, 5)))

                # topk predictions
                topk_vals, topk_inds = torch.topk(probs, k=min(topk, probs.shape[1]), dim=-1)
                for i in range(topk_inds.shape[0]):
                    inds_i = topk_inds[i].cpu().tolist()
                    vals_i = topk_vals[i].cpu().numpy().tolist()
                    toks = self.tokenizer.convert_ids_to_tokens(inds_i)
                    pred_topk.append([(self.postprocess(toks[j]), float(vals_i[j])) for j in range(len(toks))])

        payload = {"bpe_strings": bpe_strings, "real_topk": real_topk, "pred_topk": pred_topk}
        return payload

    def postprocess(self, token: str) -> str:
        with_space = True
        with_break = token == self.tokenizer.sep_token
        if token.startswith("##"):
            with_space = False
            token = token[2:]
        if with_space:
            token = "\u0120" + token
        if with_break:
            token = "\u010A" + token
        return token


# Small test runner when executed as script
def main():
    raw_text = "In a shocking finding, scientists discovered a herd of unicorns in the Andes Mountains."

    print("Testing GPT-2 LM...")
    lm = LM()
    start = time.time()
    payload = lm.check_probabilities(raw_text, topk=5)
    end = time.time()
    print("{:.2f} Seconds for a check with GPT-2".format(end - start))
    print("bpe_strings (first 20):", payload["bpe_strings"][:20])
    print("real_topk (first 20):", payload["real_topk"][:20])
    print("pred_topk (first 1):", payload["pred_topk"][:1])

    print("\nSampling from GPT-2 (small) ...")
    start = time.time()
    sample = lm.sample_unconditional(length=40, topk=40, temperature=1.0)
    end = time.time()
    print("{:.2f} Seconds for a sample from GPT-2".format(end - start))
    print("SAMPLE:", sample)


if __name__ == "__main__":
    main()
