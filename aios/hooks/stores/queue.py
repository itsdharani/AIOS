from queue import Queue
from typing import List
REQUEST_QUEUE: dict[str, Queue] = {}
# REQUEST_QUEUE: dict[str, []] = {}


def getMessage(q: List):
    return q.get(block=True, timeout=0.1)
    # return q.pop(0)

def addMessage(q: List, message: str):
    # q.append(message)
    trace_context = getattr(message, "casp_trace_context", None)
    if trace_context is not None:
        # Stamp immediately before Queue.put wakes the FIFO consumer. Marking
        # afterward can race with dispatch and produce a negative wait time.
        trace_context.mark_queue_inserted()
    q.put(message)
    return None

def isEmpty(q: List):
    # return len(q) == 0
    return q.empty()
