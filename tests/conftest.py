import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from cairnspec.bundle import Bundle
from cairnspec.model import miniature


@pytest.fixture(scope="session", autouse=True)
def single_cpu_thread():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prior)


@pytest.fixture
def tiny():
    vocab = {"[UNK]": 0, "cedar": 1, "clay": 2, "copper": 3, "shell": 4}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return Bundle("smol", miniature(), tok, frozenset())
