from __future__ import annotations

from typing import Dict, List

from backend.utils.text import tokenize


CONCEPT_MAP: Dict[str, List[str]] = {
    "deadlock": [
        "Mutual Exclusion",
        "Hold and Wait",
        "No Preemption",
        "Circular Wait",
        "Resource Allocation Graph",
        "Banker's Algorithm",
    ],
    "process": [
        "Process Control Block",
        "Context Switch",
        "Scheduling",
        "Threads",
        "CPU Burst",
    ],
    "scheduling": [
        "FCFS",
        "SJF",
        "Round Robin",
        "Priority Scheduling",
        "Response Time",
    ],
    "paging": [
        "Page Fault",
        "TLB",
        "LRU",
        "FIFO Replacement",
        "Belady's Anomaly",
    ],
    "memory": [
        "Virtual Memory",
        "Segmentation",
        "Page Replacement",
        "Thrashing",
        "Working Set",
    ],
    "file": [
        "Inode",
        "Directory Structure",
        "Allocation Methods",
        "Free Space Management",
    ],
    "synchronization": [
        "Semaphore",
        "Mutex",
        "Critical Section",
        "Monitor",
        "Producer Consumer",
    ],
}


class ConceptService:
    """Detect topic and related concepts using a static concept graph."""

    def detect_primary_topic(self, question: str) -> str:
        tokens = tokenize(question)
        if not tokens:
            return "operating systems fundamentals"

        best_topic = "operating systems fundamentals"
        best_overlap = 0
        token_set = set(tokens)

        for topic, related in CONCEPT_MAP.items():
            topic_tokens = set(tokenize(topic))
            related_tokens = set(token for item in related for token in tokenize(item))
            overlap = len(token_set & (topic_tokens | related_tokens))
            if overlap > best_overlap:
                best_overlap = overlap
                best_topic = topic

        return best_topic

    def related_concepts(self, question: str, top_n: int = 5) -> List[str]:
        topic = self.detect_primary_topic(question)
        if topic in CONCEPT_MAP:
            return CONCEPT_MAP[topic][:top_n]

        # fallback across all concept values
        all_concepts: List[str] = []
        for concepts in CONCEPT_MAP.values():
            all_concepts.extend(concepts)
        return all_concepts[:top_n]
