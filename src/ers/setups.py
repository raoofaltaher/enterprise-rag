from dataclasses import dataclass
from enum import StrEnum


class Reranker(StrEnum):
    NONE = "none"
    GPU = "gpu"
    CPU = "cpu"


class OnyxLlm(StrEnum):
    NONE = "none"
    HAIKU = "haiku"
    LOCAL = "local"


@dataclass(frozen=True)
class Setup:
    name: str
    run_query_expansion: bool
    llm_selection_docs: int | None
    reranker: Reranker
    onyx_llm: OnyxLlm
    answer_run: bool = True
    warmup: int = 20
    runs: int = 3

    @property
    def onyx_llm_calls(self) -> int:
        return int(self.run_query_expansion) + int(self.llm_selection_docs is not None)


SERVICE_SETUP = "S2"

SETUPS = (
    Setup("S1", False, None, Reranker.NONE, OnyxLlm.NONE),
    Setup("S2", False, None, Reranker.GPU, OnyxLlm.NONE),
    Setup("S2-cpu", False, None, Reranker.CPU, OnyxLlm.NONE, answer_run=False, warmup=2, runs=1),
    Setup("S3", True, None, Reranker.NONE, OnyxLlm.HAIKU),
    Setup("S4", True, None, Reranker.GPU, OnyxLlm.HAIKU),
    Setup("S5", True, 20, Reranker.NONE, OnyxLlm.HAIKU),
    Setup("S6", True, 20, Reranker.GPU, OnyxLlm.HAIKU),
    Setup("S5-local", True, 20, Reranker.NONE, OnyxLlm.LOCAL),
    Setup("S6-local", True, 20, Reranker.GPU, OnyxLlm.LOCAL),
)


def get_setup(name: str) -> Setup:
    for setup in SETUPS:
        if setup.name == name:
            return setup
    choices = ", ".join(setup.name for setup in SETUPS)
    raise KeyError(f"Unknown setup {name!r}. Choose from {choices}")
