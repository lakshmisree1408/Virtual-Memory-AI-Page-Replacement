"""Deterministic stateful page-replacement walkthroughs for the Streamlit UI."""
from collections import Counter, OrderedDict
from dataclasses import dataclass, asdict
from math import inf

from src.phase2.policy import GRUAI
from src.phase4.policy import Phase4GRUAI


@dataclass(frozen=True)
class WalkthroughEvent:
    step: int
    total_steps: int
    current_page: int
    operation: str
    frames: tuple
    status: str
    victim: object
    hits: int
    faults: int
    hit_rate: float
    page_fault_rate: float
    predicted_next_use: dict

    def to_dict(self):
        return asdict(self)


class WalkthroughSimulator:
    ALGORITHMS = ('FIFO', 'LRU', 'LFU', 'OPT', 'GRU-AI', 'GRU-E3')

    def __init__(self, pages, operations=None, frames=3, algorithm='FIFO', model=None,
                 enhanced_model=None):
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f'Unsupported algorithm: {algorithm}')
        if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1:
            raise ValueError('frames must be a positive integer')
        self.pages = tuple(int(page) for page in pages)
        self.operations = tuple(operations or ('R' for _ in self.pages))
        if len(self.pages) != len(self.operations):
            raise ValueError('Page and operation streams must have equal length')
        if any(operation not in ('R', 'W') for operation in self.operations):
            raise ValueError('Operations must be R or W')
        if algorithm == 'GRU-AI' and model is None:
            raise ValueError('GRU-AI requires the verified trained model')
        if algorithm == 'GRU-E3' and enhanced_model is None:
            raise ValueError('GRU-E3 requires the frozen experimental E3 model')
        self.frames = frames
        self.algorithm = algorithm
        self.model = model
        self.enhanced_model = enhanced_model
        self.reset()

    def reset(self):
        self.index = 0
        self.hits = 0
        self.faults = 0
        self.last_event = None
        self.resident = OrderedDict()
        self.frequencies = Counter()
        self.last_access = {}
        if self.algorithm == 'GRU-AI':
            self.gru_policy = GRUAI(self.model, self.frames)
        elif self.algorithm == 'GRU-E3':
            self.gru_policy = Phase4GRUAI(self.enhanced_model, 'E3', self.frames)
        else:
            self.gru_policy = None

    @property
    def done(self):
        return self.index >= len(self.pages)

    def _opt_victim(self, current_index):
        next_use = {}
        for resident_page in self.resident:
            next_use[resident_page] = next(
                (future for future in range(current_index + 1, len(self.pages))
                 if self.pages[future] == resident_page),
                inf,
            )
        return max(self.resident, key=lambda page: next_use[page])

    def step(self):
        if self.done:
            return None
        current_index = self.index
        page = self.pages[current_index]
        operation = self.operations[current_index]
        victim = None
        scores = {}

        if self.algorithm in ('GRU-AI', 'GRU-E3'):
            hit, victim = self.gru_policy.request(page, operation)
            scores = dict(self.gru_policy.last_scores)
            frames = tuple(self.gru_policy.resident)
        else:
            if self.algorithm == 'LFU':
                self.frequencies[page] += 1
                self.last_access[page] = current_index
            hit = page in self.resident
            if hit:
                if self.algorithm == 'LRU':
                    self.resident.move_to_end(page)
            else:
                if len(self.resident) == self.frames:
                    if self.algorithm in ('FIFO', 'LRU'):
                        victim, _ = self.resident.popitem(last=False)
                    elif self.algorithm == 'LFU':
                        victim = min(
                            self.resident,
                            key=lambda candidate: (
                                self.frequencies[candidate],
                                self.last_access[candidate],
                            ),
                        )
                        del self.resident[victim]
                    else:
                        victim = self._opt_victim(current_index)
                        del self.resident[victim]
                self.resident[page] = None
            frames = tuple(self.resident)

        self.index += 1
        if hit:
            self.hits += 1
        else:
            self.faults += 1
        accesses = self.hits + self.faults
        self.last_event = WalkthroughEvent(
            step=self.index,
            total_steps=len(self.pages),
            current_page=page,
            operation=operation,
            frames=frames,
            status='HIT' if hit else 'PAGE FAULT',
            victim=victim,
            hits=self.hits,
            faults=self.faults,
            hit_rate=self.hits / accesses,
            page_fault_rate=self.faults / accesses,
            predicted_next_use=scores,
        )
        return self.last_event


class PlaybackController:
    """One event per tick; Streamlit reruns call tick at most once."""

    def __init__(self, simulator):
        self.simulator = simulator
        self.running = False

    def run(self):
        self.running = not self.simulator.done

    def pause(self):
        self.running = False

    def step(self):
        self.running = False
        return self.simulator.step()

    def tick(self):
        if not self.running:
            return None
        event = self.simulator.step()
        if self.simulator.done:
            self.running = False
        return event

    def reset(self):
        self.running = False
        self.simulator.reset()
