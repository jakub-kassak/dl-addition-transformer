import torch
from torch.utils.data import IterableDataset, DataLoader
import pytorch_lightning as pl
import random
import math


def decode_batch(x, itos):
    x = x.tolist()
    for i in range(len(x)):
        x[i] = " ".join([f"{itos[i]:<2}" for i in x[i]])
    return x


def construct_addition_batch(
    operands_digits, stoi, random_offsets=False, offset_range=100, explicit_carry=True
):
    """
    Constructs the full sequence and positional encodings given the operands digits.
    operands_digits: List of tensors [ (B, max_len), ... ]
    stoi: dict mapping token to index
    """
    B = operands_digits[0].shape[0]
    max_len = operands_digits[0].shape[1]
    N_Ops = len(operands_digits)

    plus_token = stoi["+"]
    eq_token = stoi["="]
    greater_token = stoi[">"]
    hash_token = stoi["#"]

    # 3. Compute Partial Sums (S0=0, S1=N1, ..., SN=Sum(N1..NN))
    # Each Si is stored LSB-first in scratchpad_segments (length max_len)
    scratchpad_segments = []
    current_sum = torch.zeros((B, max_len), dtype=torch.long)
    scratchpad_segments.append(current_sum.clone())

    for operand in operands_digits:
        carry = torch.zeros(B, dtype=torch.long)
        for i in range(max_len - 1, -1, -1):
            d_acc = current_sum[:, i]
            d_op = operand[:, i]

            total = d_acc + d_op + carry
            carry = total // 10
            if not explicit_carry:
                total %= 10
            current_sum[:, i] = total

        scratchpad_segments.append(current_sum.flip(1))
        current_sum %= 10

    # 4. Construct Full Sequence
    # Input: N1 + N2 + ... + Nk =
    # SP: S0 > S1 > ... > Sn #
    p1_list, p2_list, p3_list, tokens_list = [], [], [], []

    plus = torch.full((B, 1), plus_token, dtype=torch.long)
    eq = torch.full((B, 1), eq_token, dtype=torch.long)
    greater = torch.full((B, 1), greater_token, dtype=torch.long)
    hash_t = torch.full((B, 1), hash_token, dtype=torch.long)

    # -- Input Phase --
    for k in range(N_Ops):
        # Operand Nk gets PosID2 = k+1
        L = operands_digits[k].shape[1]
        tokens_list.append(operands_digits[k])
        p1_list.append(torch.full((B, L), k + 1, dtype=torch.long))
        # PosID1: MSB first uses decreasing IDs. Separator gets 1.
        # Figure 4 shows 4 3 2 1 for 3-digit number + sep.
        # So IDs are (L+1) down to 2, then 1 for separator.
        ids = torch.arange(L, 0, -1).unsqueeze(0).expand(B, -1)
        p2_list.append(ids)
        p3_list.append(torch.full((B, L), 1, dtype=torch.long))

        if k < N_Ops - 1:
            # Separator [+]
            tokens_list.append(plus)
        else:
            # Separator [=]
            tokens_list.append(eq)
        p1_list.append(torch.full((B, 1), k + 2, dtype=torch.long))
        p2_list.append(torch.full((B, 1), L + 1, dtype=torch.long))
        p3_list.append(torch.full((B, 1), 1, dtype=torch.long))

    # -- Scratchpad Phase --
    # S0 gets PosID2 = 1 (couples with N1)
    # S_k gets PosID2 = k+1 (couples with N_{k+1})
    for k, seg in enumerate(scratchpad_segments):
        L = seg.shape[1]
        tokens_list.append(seg)
        p1_list.append(torch.full((B, L), k + 1, dtype=torch.long))
        # PosID1: LSB first uses increasing IDs. 1, 2, ..., L
        ids = torch.arange(1, L + 1).unsqueeze(0).expand(B, -1)
        p2_list.append(ids)
        p3_list.append(torch.full((B, L), 2, dtype=torch.long))

        if k < len(scratchpad_segments) - 1:
            # Separator [>]
            tokens_list.append(greater)
            p1_list.append(torch.full((B, 1), k + 2, dtype=torch.long))
            # Figure 4 shows > gets ID L+1 (4 for 3 digits)
            p2_list.append(torch.full((B, 1), 0, dtype=torch.long))
            p3_list.append(torch.full((B, 1), 2, dtype=torch.long))

    # End Token [#]
    tokens_list.append(hash_t)
    p1_list.append(torch.full((B, 1), N_Ops + 1, dtype=torch.long))  # Final block
    p2_list.append(torch.zeros((B, 1), dtype=torch.long))
    p3_list.append(torch.full((B, 1), 2, dtype=torch.long))

    full_seq = torch.cat(tokens_list, dim=1)
    pos1 = torch.cat(p1_list, dim=1)
    pos2 = torch.cat(p2_list, dim=1)
    pos3 = torch.cat(p3_list, dim=1)

    if random_offsets and offset_range > 0:
        offsets1 = torch.randint(0, offset_range, (B, 1))
        offsets2 = torch.randint(0, offset_range, (B, 1))
        pos1 = pos1 + offsets1
        pos2 = pos2 + offsets2

    return full_seq, pos1, pos2, pos3


def construct_two_operand_batch(operands_digits, stoi, explicit_carry=True):
    """
    Constructs batch for A + B = S format.
    A, B: MSD first (a_L ... a_1).
    S: LSD first (s_1 ... s_{L+1}).
    Pos Encodings returned:
      pos1: Role (1=A, 2=B, 3=S)
      pos2: Significance (10^i -> i)
      pos3: Unused (set to 0 for consistency, or maybe used for segment types if needed)
            Let's use expected conventions:
            Input tokens: pos3=1 ? No, let's strictly follow the new 2D/3D definitions.
            User defined DO+OR as (digit offset, operand).
            DO=pos2, OR=pos1.
            So pos3 is unused for the new encodings, but we keep it compatible.
    """
    B_size = operands_digits[0].shape[0]
    # We assume all operands have same max_len due to padding in generate_batch
    # But usually generate_batch pads to max_len.
    # operands_digits is a list of tensors.

    A = operands_digits[0]  # (B, max_dig)
    B_op = operands_digits[1]  # (B, max_dig)

    # Calculate Sum
    # We need to do the addition logic.
    # Note: A and B are padded with 0s at the front (MSB).
    # We want to iterate LSB first for addition.
    # A and B are (Batch, L). indices 0..L-1.
    # index L-1 is LSB ($10^0$). index 0 is MSB.

    L = A.shape[1]

    # Perform addition
    carry = torch.zeros(B_size, dtype=torch.long)
    s_digits = []

    for i in range(L - 1, -1, -1):
        da = A[:, i]
        db = B_op[:, i]
        total = da + db + carry
        carry = total // 10
        if not explicit_carry:
            total %= 10
        s_digits.append(total)  # LSB first

    # Final carry
    # If explicit_carry is True, the last s_digit might include >9 if it wasn't modulo-ed?
    # No, inside loop we stored `total`.
    # If implicit (not explicit_carry), we did total %= 10.
    # If explicit, `total` can be up to 19+9 (carry)? No carry is max 1. 9+9+1=19.
    # So `total` is in [0, 19].
    # But wait, the loop output `s_digits` are the result digits.
    # Should there be a final carry?
    # "s_1, ..., s_{L+1}". The sequence has length L+1.
    # The L+1-th digit is the final carry.
    s_digits.append(carry)

    # s_digits is [s_1, s_2, ..., s_{L+1}] (Indices 1-based in math, 0-based in list)

    plus_token = stoi["+"]
    eq_token = stoi["="]

    # Construct sequence tensors
    # x = [a_L...a_1, +, b_L...b_1, =, s_1...s_{L+1}]
    # Note: A is [p_L...p_{L-MaxDigits+1}...p_1] but padded?
    # operands_digits from generate_batch are padded at front.
    # so A = [0, 0, ..., a_k, ..., a_1].
    # We just take them as is.

    # Define Tensors list
    seq_list = []
    p1_list = []  # Role
    p2_list = []  # Significance
    p3_list = []  # Legacy/Unused

    # --- Operand A ---
    # Role = 1
    # Significance: index L down to 1?
    # A is (B, L). The generic L matches the tensor width.
    # sigs: L, L-1, ..., 1.
    seq_list.append(A)
    p1_list.append(torch.full((B_size, L), 1, dtype=torch.long))
    p2_list.append(torch.arange(L, 0, -1).unsqueeze(0).expand(B_size, -1))
    p3_list.append(torch.zeros((B_size, L), dtype=torch.long))

    # --- Plus ---
    seq_list.append(torch.full((B_size, 1), plus_token, dtype=torch.long))
    p1_list.append(
        torch.full((B_size, 1), 2, dtype=torch.long)
    )  # Role 0 for sep? Or 1?
    # User said: operand \in {1, 2, 3}. Separators undefined.
    # Let's use 0 for separators.
    p2_list.append(torch.zeros((B_size, 1), dtype=torch.long))
    p3_list.append(torch.zeros((B_size, 1), dtype=torch.long))

    # --- Operand B ---
    # Role = 2
    # Significance: L down to 1
    seq_list.append(B_op)
    p1_list.append(torch.full((B_size, L), 2, dtype=torch.long))
    p2_list.append(torch.arange(L, 0, -1).unsqueeze(0).expand(B_size, -1))
    p3_list.append(torch.zeros((B_size, L), dtype=torch.long))

    # --- Equal ---
    seq_list.append(torch.full((B_size, 1), eq_token, dtype=torch.long))
    p1_list.append(torch.full((B_size, 1), 3, dtype=torch.long))
    p2_list.append(torch.full((B_size, 1), 0, dtype=torch.long))
    p3_list.append(torch.zeros((B_size, 1), dtype=torch.long))

    # --- Result S ---
    # Role = 3
    # Significance: 1 up to L+1
    # s_digits is list of tensors (B,), length L+1
    S = torch.stack(s_digits, dim=1)  # (B, L+1)
    seq_list.append(S)
    p1_list.append(torch.full((B_size, L + 1), 3, dtype=torch.long))
    p2_list.append(torch.arange(1, L + 2).unsqueeze(0).expand(B_size, -1))
    p3_list.append(torch.zeros((B_size, L + 1), dtype=torch.long))

    # Concat
    full_seq = torch.cat(seq_list, dim=1)
    pos1 = torch.cat(p1_list, dim=1)
    pos2 = torch.cat(p2_list, dim=1)
    pos3 = torch.cat(p3_list, dim=1)

    return full_seq, pos1, pos2, pos3


class MultiOperandAdditionDataset(IterableDataset):
    """
    Generates multi-operand addition examples.
    Format: N1 + N2 + ... + Nn = S0 + S1 + ... + Sn = R #
    """

    def __init__(
        self,
        min_digits,
        max_digits,
        batch_size,
        min_operands=2,
        max_operands=5,
        data_mode="variable",  # "padded" or "variable"
        offset_range=100,
        random_offsets=True,
        explicit_carry=True,
        two_operand=False,
    ):
        super().__init__()
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.batch_size = batch_size
        self.min_operands = min_operands
        self.max_operands = max_operands
        self.data_mode = data_mode
        self.offset_range = offset_range
        self.random_offsets = random_offsets
        self.explicit_carry = explicit_carry
        self.two_operand = two_operand

        # Vocab: 0-19 (digits+carry), +, =, >, #
        self.chars = [str(i) for i in range(20)] + ["+", "=", ">", "#"]
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

        self.plus_token = self.stoi["+"]
        self.eq_token = self.stoi["="]
        self.greater_token = self.stoi[">"]
        self.hash_token = self.stoi["#"]

        # Pad token for batching variable lengths
        self.pad_token = -1

    def __iter__(self):
        while True:
            yield self.generate_batch()

    def generate_batch(self):
        B_size = self.batch_size
        N_Ops_max = 0
        N_Dig_max = 0
        batch = []
        sub_batch_size = 8
        for i in range(0, B_size, sub_batch_size):
            B = min(sub_batch_size, B_size - i)
            N_Ops = random.randint(self.min_operands, self.max_operands)
            N_Dig = random.randint(self.min_digits, self.max_digits)
            N_Ops_max = max(N_Ops, N_Ops_max)
            N_Dig_max = max(N_Dig, N_Dig_max)
            # with open("logs/log.txt", "a") as f:
            #     f.write(f"OPS: {self.min_operands}-{self.max_operands} => {N_Ops}, Digits: {self.min_digits}-{self.max_digits} => {N_Dig}\n")

            # 1. Determine max_len (padding everything to this length)
            # Allowance for carry: log10(max_operands)
            carry_allowance = math.ceil(math.log10(N_Ops))
            max_len = N_Dig + carry_allowance

            # 2. Generate Op Digits with strict padding
            # In Figure 4, operands are zero-padded to match the length of the result.
            operands_digits = []
            for _ in range(N_Ops):
                # Generate random number with 1 to max_digits
                d = torch.randint(0, 10, (B, N_Dig))

                # Pad to max_len with zeros (at the front/MSB for input)
                padding = torch.zeros((B, max_len - N_Dig), dtype=torch.long)
                full_d = torch.cat([padding, d], dim=1)
                operands_digits.append(full_d)

            if self.two_operand:
                full_seq, pos1, pos2, pos3 = construct_two_operand_batch(
                    operands_digits, self.stoi, explicit_carry=self.explicit_carry
                )
            else:
                full_seq, pos1, pos2, pos3 = construct_addition_batch(
                    operands_digits,
                    self.stoi,
                    random_offsets=self.random_offsets,
                    offset_range=self.offset_range,
                    explicit_carry=self.explicit_carry,
                )

            x = full_seq[:, :-1]
            y = full_seq[:, 1:]
            p1 = pos1[:, :-1]
            p2 = pos2[:, :-1]
            p3 = pos3[:, :-1]
            batch.append((x, y, p1, p2, p3))

            # with open("logs/log.txt", "a") as f:
            #     f.write(f"x: {x[0]},\ny: {y[0]},\np1: {p1[0]},\np2: {p2[0]},\np3: {p3[0]}\n")
        batch2 = []
        max_len = max(x.shape[1] for x, y, p1, p2, p3 in batch)
        for x, y, p1, p2, p3 in batch:
            l = x.shape[1]
            if l < max_len:
                x = torch.cat(
                    (
                        x,
                        torch.full(
                            (x.shape[0], max_len - l), self.stoi["#"], dtype=torch.long
                        ),
                    ),
                    dim=1,
                )
                y = torch.cat(
                    (
                        y,
                        torch.full(
                            (y.shape[0], max_len - l), self.stoi["#"], dtype=torch.long
                        ),
                    ),
                    dim=1,
                )
                p1_x = p1[0, -1]
                p1 = torch.cat(
                    (
                        p1,
                        torch.full((p1.shape[0], max_len - l), p1_x, dtype=torch.long),
                    ),
                    dim=1,
                )
                p2_x = p2[0, -1]
                p2 = torch.cat(
                    (
                        p2,
                        torch.arange(p2_x + 1, p2_x + max_len - l + 1, dtype=torch.long)
                        .unsqueeze(0)
                        .expand(p2.shape[0], -1),
                    ),
                    dim=1,
                )
                p3 = torch.cat(
                    (p3, torch.full((p3.shape[0], max_len - l), 2, dtype=torch.long)),
                    dim=1,
                )
            batch2.append((x, y, p1, p2, p3))
        x, y, p1, p2, p3 = zip(*batch2)
        x = torch.cat(x, dim=0)
        y = torch.cat(y, dim=0)
        p1 = torch.cat(p1, dim=0)
        p2 = torch.cat(p2, dim=0)
        p3 = torch.cat(p3, dim=0)
        return x, y, p1, p2, p3


class SequentialMultiOperandAdditionDataset(IterableDataset):
    """
    Sequentially yields batches from multiple dataset configurations.
    Used for validation to allow a single persistent worker pool.
    """

    def __init__(
        self,
        configurations,  # List of (digits, operands)
        samples_per_config,
        batch_size,
        data_mode="variable",
        offset_range=100,
        random_offsets=True,
        explicit_carry=True,
        two_operand=False,
        val_lengths=None,
    ):
        super().__init__()
        self.configurations = configurations
        self.samples_per_config = samples_per_config
        self.batch_size = batch_size
        self.data_mode = data_mode
        self.offset_range = offset_range
        self.random_offsets = random_offsets
        self.explicit_carry = explicit_carry
        self.two_operand = two_operand
        self.val_lengths = val_lengths

        # Reuse the logic/vocab from the main dataset
        # We can just instantiate a helper object or copy logic.
        # Ideally, we refactor the generation logic out, but for now,
        # we will instantiate a temporary helper to access properties/methods if needed,
        # or just re-implement the loop calling a generator.

        # Helper dataset to delegate generation to
        # We will create one "template" dataset and update its params on the fly
        self.template_ds = MultiOperandAdditionDataset(
            min_digits=1,
            max_digits=1,  # placeholders
            batch_size=batch_size,
            min_operands=2,
            max_operands=2,  # placeholders
            data_mode=data_mode,
            offset_range=offset_range,
            random_offsets=random_offsets,
            explicit_carry=explicit_carry,
            two_operand=two_operand,
        )

        self.vocab_size = self.template_ds.vocab_size
        self.stoi = self.template_ds.stoi
        self.itos = self.template_ds.itos

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()

        # If multiple workers, we need to split the work?
        # Actually validation usually doesn't need strict splitting effectively if we just want "some" samples.
        # But for determinism and exact sample counts, we should be careful.
        # Simpler: Each worker does the FULL sequence? No, that duplicates work.
        # Each worker should do a subset.

        total_samples = self.samples_per_config

        if worker_info is not None:
            # Simple split: divide samples_per_config by num_workers
            per_worker = int(math.ceil(total_samples / worker_info.num_workers))
            worker_id = worker_info.id
            # TODO: Handle remainders correctly, but ceil is safe for validation (more is valid)
        else:
            per_worker = total_samples

        for config_idx, (digits, operands) in enumerate(self.configurations):
            # Update template dataset
            self.template_ds.min_digits = digits
            self.template_ds.max_digits = digits
            self.template_ds.min_operands = operands
            self.template_ds.max_operands = operands

            # Yield batches
            for _ in range(per_worker):
                batch = self.template_ds.generate_batch()
                # batch is (x, y, p1, p2, p3)
                # Append config_idx
                yield batch + (config_idx,)


class AdditionDataModule(pl.LightningDataModule):
    def __init__(
        self,
        min_train_digits=1,
        max_train_digits=7,
        max_val_digits=15,
        val_step=3,
        batch_size=64,
        num_workers=0,
        curriculum_start=3,
        val_batch_size=None,
        offset_range=0,
        random_offsets=True,
        min_operands=2,
        max_operands=5,
        max_val_operands=10,
        val_operand_step=2,
        min_val_digits=None,
        min_val_operands=None,
        data_mode="variable",
        curriculum_operands_start=None,
        explicit_carry=True,
        val_samples=None,
        two_operand=False,
        val_lengths=None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.vocab_size = 24  # 0-19, +, =, >, #

    def setup(self, stage=None):
        # Training dataset: range [min_train, max_train]
        self.train_ds = MultiOperandAdditionDataset(
            self.hparams.min_train_digits,
            self.hparams.max_train_digits,
            self.hparams.batch_size,
            min_operands=self.hparams.min_operands,
            max_operands=self.hparams.max_operands,
            data_mode=self.hparams.data_mode,
            offset_range=self.hparams.offset_range,
            random_offsets=self.hparams.random_offsets,
            explicit_carry=self.hparams.explicit_carry,
            two_operand=self.hparams.two_operand,
        )

        # Normalize curriculum start immediately
        # This ensures setup() results are consistent regardless of max_train_digits
        initial_max = min(self.hparams.curriculum_start, self.hparams.max_train_digits)
        self.train_ds.max_digits = initial_max

        if self.hparams.curriculum_operands_start is not None:
            initial_ops = min(
                self.hparams.curriculum_operands_start, self.hparams.max_operands
            )
            self.train_ds.max_operands = initial_ops
        self.stoi = self.train_ds.stoi
        self.itos = self.train_ds.itos
        self.vocab_size = self.train_ds.vocab_size

        # Validation batch size
        self.val_bs = self.hparams.val_batch_size or self.hparams.batch_size

    def train_dataloader(self):
        return DataLoader(
            self.train_ds, batch_size=None, num_workers=self.hparams.num_workers
        )

    def val_dataloader(self):
        # Dynamic validation sets based on current curriculum progress
        max_val_digits = self.hparams.max_val_digits
        min_train_digits = self.hparams.min_train_digits
        val_step_digits = self.hparams.val_step

        min_val_digits = (
            self.hparams.min_val_digits
            if self.hparams.min_val_digits is not None
            else min_train_digits
        )

        min_val_ops = (
            self.hparams.min_val_operands
            if self.hparams.min_val_operands is not None
            else self.hparams.min_operands
        )
        max_val_ops = self.hparams.max_val_operands
        val_step_ops = self.hparams.val_operand_step

        # 1. Lengths Grid
        if self.hparams.val_lengths is not None:
            lengths = sorted(list(set(self.hparams.val_lengths)))
        else:
            lengths = sorted(
                list(range(min_val_digits, max_val_digits + 1, max(1, val_step_digits)))
            )
            if min_val_digits < min_train_digits:
                lengths.extend(range(min_val_digits, min_train_digits, 1))
                lengths = sorted(list(set(lengths)))

        # lengths = list(range(1, 6)) + list(range(6, 41, 2))

        # 2. Operands Grid
        operands = sorted(
            list(range(min_val_ops, max_val_ops + 1, max(1, val_step_ops)))
        )
        if min_val_ops < self.hparams.min_operands:
            operands.extend(range(min_val_ops, self.hparams.min_operands, 1))
            operands = sorted(list(set(operands)))
        # operands = list(range(2, 6)) + list(range(6, 41, 2))

        # Generate Configurations
        self.val_config_names = []
        configurations = []

        for L in lengths:
            for N in operands:
                configurations.append((L, N))
                self.val_config_names.append(f"val_L{L}_N{N}")

        # Samples per config
        val_samples = self.hparams.val_samples or self.val_bs
        batches_per_config = math.ceil(val_samples / self.val_bs)

        # Single Sequential Dataset
        val_ds = SequentialMultiOperandAdditionDataset(
            configurations=configurations,
            samples_per_config=batches_per_config,
            batch_size=self.val_bs,
            data_mode=self.hparams.data_mode,
            offset_range=self.hparams.offset_range,
            random_offsets=self.hparams.random_offsets,
            explicit_carry=self.hparams.explicit_carry,
            two_operand=self.hparams.two_operand,
        )

        return DataLoader(
            val_ds,
            batch_size=None,
            num_workers=self.hparams.num_workers,
            persistent_workers=self.hparams.num_workers > 0,
        )
