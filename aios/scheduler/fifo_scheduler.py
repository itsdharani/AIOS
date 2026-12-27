# This implements a (mostly) FIFO task queue using threads and queue, in a
# similar fashion to the round robin scheduler. However, the timeout is 1 second
# instead of 0.05 seconds.

from aios.hooks.types.llm import LLMRequestQueueGetMessage
from aios.hooks.types.memory import MemoryRequestQueueGetMessage
from aios.hooks.types.tool import ToolRequestQueueGetMessage
from aios.hooks.types.storage import StorageRequestQueueGetMessage
# from aios.hooks.types.llm import LLMRequestQueue
# from aios.hooks.types.memory import MemoryRequestQueue
# from aios.hooks.types.tool import ToolRequestQueue
# from aios.hooks.types.storage import StorageRequestQueue


from aios.memory.manager import MemoryManager
from aios.storage.storage import StorageManager
from aios.llm_core.adapter import LLMAdapter
from aios.tool.manager import ToolManager

from .base import BaseScheduler

from queue import Empty
from collections import deque
from dataclasses import dataclass, field
import heapq
import itertools

import traceback
import time
import logging
import threading
from typing import Optional, Any, Dict, List
from cerebrum.llm.apis import LLMResponse

from .request_deferral import RequestDeferralPolicy

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass(order=True)
class _DeferredLLMRequest:
    release_at_ns: int
    sequence: int
    syscall: Any = field(compare=False)

class FIFOScheduler(BaseScheduler):
    """
    A FIFO (First-In-First-Out) task scheduler implementation.
    
    This scheduler processes tasks in the order they arrive.
    LLM tasks are batched based on a time interval. Other tasks (Memory, Storage, Tool)
    are processed individually as they arrive.
    
    Example:
        ```python
        scheduler = FIFOScheduler(
            llm=llm_adapter,
            memory_manager=memory_mgr,
            storage_manager=storage_mgr,
            tool_manager=tool_mgr,
            log_mode="console",
            get_llm_syscall=llm_queue.get,
            get_memory_syscall=memory_queue.get,
            get_storage_syscall=storage_queue.get,
            get_tool_syscall=tool_queue.get,
            batch_interval=0.1  # Process LLM requests every 100ms
        )
        scheduler.start()
        ```
    """

    def __init__(
        self,
        llm: LLMAdapter,
        memory_manager: MemoryManager,
        storage_manager: StorageManager,
        tool_manager: ToolManager,
        log_mode: str,
        get_llm_syscall: LLMRequestQueueGetMessage,
        get_memory_syscall: MemoryRequestQueueGetMessage,
        get_storage_syscall: StorageRequestQueueGetMessage,
        get_tool_syscall: ToolRequestQueueGetMessage,
        batch_interval: float = 1.0,
        request_deferral: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the FIFO Scheduler.

        Args:
            llm: LLM adapter instance
            memory_manager: Memory management instance
            storage_manager: Storage management instance
            tool_manager: Tool management instance
            log_mode: Logging mode configuration
            get_llm_syscall: Function to get LLM syscalls
            get_memory_syscall: Function to get Memory syscalls
            get_storage_syscall: Function to get Storage syscalls
            get_tool_syscall: Function to get Tool syscalls
            batch_interval: Time interval in seconds to batch LLM requests. Defaults to 0.1.
        """
        super().__init__(
            llm,
            memory_manager,
            storage_manager,
            tool_manager,
            log_mode,
            get_llm_syscall,
            get_memory_syscall,
            get_storage_syscall,
            get_tool_syscall,
        )
        self.batch_interval = batch_interval
        self.request_deferral = RequestDeferralPolicy(request_deferral)
        self._deferral_condition = threading.Condition()
        self._deferral_heap: list[_DeferredLLMRequest] = []
        self._released_deferrals = deque()
        self._deferral_sequence = itertools.count()
        
    def _execute_syscall(
        self, 
        syscall: Any,
        executor: Any,
        syscall_type: str
    ) -> Optional[Dict[str, Any]]:
        """
        Execute a system call with proper status tracking and error handling.
        
        Args:
            syscall: The system call to execute
            executor: Function to execute the syscall
            syscall_type: Type of the syscall for logging
            
        Returns:
            Optional[Dict[str, Any]]: Response from the syscall execution
            
        Example:
            ```python
            response = scheduler._execute_syscall(
                llm_syscall,
                self.llm.execute_llm_syscall,
                "LLM"
            )
            ```
        """
        try:
            trace_context = getattr(syscall, "casp_trace_context", None)
            if trace_context is not None:
                trace_context.mark_dispatch()
            syscall.set_status("executing")
            self.logger.log(
                f"{syscall.agent_name} is executing {syscall_type} syscall.\n",
                "executing"
            )
            syscall.set_start_time(time.time())

            response = executor(syscall)
            syscall.set_response(response)

            syscall.event.set()
            syscall.set_status("done")
            syscall.set_end_time(time.time())

            self.logger.log(
                f"Completed {syscall_type} syscall for {syscall.agent_name}. "
                f"Thread ID: {syscall.get_pid()}\n",
                "done"
            )
            
            return response

        except Exception as e:
            logger.error(f"Error executing {syscall_type} syscall: {str(e)}")
            traceback.print_exc()
            return None


    def _execute_batch_syscalls(
        self,
        batch: List[Any],
        executor: Any,
        syscall_type: str
    ) -> None:
        """
        Execute a batch of system calls with proper status tracking and error handling.

        Args:
            batch: The list of system calls to execute
            executor: Function to execute the batch of syscalls
            syscall_type: Type of the syscalls for logging
        """
        if not batch:
            return

        start_time = time.time()
        prepared_batch = []
        cancelled = []
        deferral_enabled = getattr(getattr(self, "request_deferral", None), "enabled", False)
        for syscall in batch:
            try:
                trace_context = getattr(syscall, "casp_trace_context", None)
                # Preparation may take time, and a request can become terminal
                # while another item in the batch is being prepared. Prepare
                # the syscall here, but defer its dispatch commit until every
                # batch member has finished preparation.
                if trace_context is not None and trace_context.terminal_snapshot()[0]:
                    cancelled.append(syscall)
                    continue
                logger.info(f"{getattr(syscall, 'agent_name', 'unknown')} preparing batched {syscall_type} syscall.")
                syscall.set_start_time(start_time)
                syscall.set_status("executing")
                prepared_batch.append(syscall)
            except Exception as e:
                logger.error(f"Error preparing syscall {getattr(syscall, 'agent_name', 'unknown')} for batch execution: {str(e)}")
                cancelled.append(syscall)

        # Resolve terminal/preparation-failed requests before committing
        # dispatch. Cleanup can wake agent threads, so check the remaining batch
        # again after each cleanup pass before assigning dispatch timestamps.
        while True:
            for syscall in cancelled:
                self._cancel_deferred_llm_request(syscall)
            cancelled = []
            terminal = [
                syscall for syscall in prepared_batch
                if (context := getattr(syscall, "casp_trace_context", None)) is not None
                and context.terminal_snapshot()[0]
            ]
            if not terminal:
                break
            terminal_ids = {id(syscall) for syscall in terminal}
            prepared_batch = [syscall for syscall in prepared_batch if id(syscall) not in terminal_ids]
            cancelled = terminal

        # Commit dispatch after all batch preparation and cancellation cleanup.
        # A terminal context fails this atomic commit and is excluded below.
        dispatchable = []
        for syscall in prepared_batch:
            trace_context = getattr(syscall, "casp_trace_context", None)
            if deferral_enabled:
                with self._deferral_condition:
                    if not self.active:
                        cancelled.append(syscall)
                        continue
                    if trace_context is not None and not trace_context.mark_dispatch():
                        cancelled.append(syscall)
                        continue
            else:
                if trace_context is not None and not trace_context.mark_dispatch():
                    cancelled.append(syscall)
                    continue
            dispatchable.append(syscall)

        # A request can become terminal while batch dispatch commits are being
        # recorded. Finish those cancellations before adapter handoff, then
        # filter any remaining request that became terminal during cleanup.
        while True:
            for syscall in cancelled:
                self._cancel_deferred_llm_request(syscall)
            cancelled = []
            terminal = [
                syscall for syscall in dispatchable
                if (context := getattr(syscall, "casp_trace_context", None)) is not None
                and context.terminal_snapshot()[0]
            ]
            if not terminal:
                break
            terminal_ids = {id(syscall) for syscall in terminal}
            dispatchable = [syscall for syscall in dispatchable if id(syscall) not in terminal_ids]
            cancelled = terminal

        batch = dispatchable
        if not batch:
            logger.warning(f"Empty batch after preparation for {syscall_type}, skipping execution.")
            return

        try:
            responses = executor(batch)

            for i, syscall in enumerate(batch):
                logger.info(f"Completed batched {syscall_type} syscall for {syscall.agent_name}. "
                    f"Thread ID: {syscall.get_pid()}\n")


        except Exception as e:
            logger.error(f"Error executing {syscall_type} syscall batch: {str(e)}")
            traceback.print_exc()


    def process_llm_requests(self) -> None:
        """
        Process LLM requests from the queue in batches based on batch_interval.
        
        Example:
            ```python
            # Collects LLM requests for 0.1 seconds (default) then processes them:
            # Batch = [
            #   {"messages": [{"role": "user", "content": "Hello"}]},
            #   {"messages": [{"role": "user", "content": "World"}]}
            # ]
            # Calls self.llm.execute_batch_llm_syscall(Batch)
            ```
        """
        while self.active:
            time.sleep(self.batch_interval)
            if self.request_deferral.enabled and not self.active:
                break

            if self.request_deferral.enabled:
                batch, cancelled = self._take_released_deferrals()
                for syscall in cancelled:
                    self._cancel_deferred_llm_request(syscall)
            else:
                batch = []
            while True:
                try:
                    llm_syscall = self.get_llm_syscall()
                    # Add logging here: print(f"Retrieved syscall: {llm_syscall.pid}, Queue size now: {self.llm_queue.qsize()}")
                    trace_context = getattr(llm_syscall, "casp_trace_context", None)
                    if trace_context is not None:
                        trace_context.mark_eligible()
                    selection = self.request_deferral.select(llm_syscall)
                    if selection is None:
                        batch.append(llm_syscall)
                    else:
                        hold_ms, selector = selection
                        self._hold_llm_request(llm_syscall, hold_ms, selector)
                except Empty:
                    # This is the expected way to finish collecting the batch
                    # print(f"Queue empty, finishing batch collection with {len(batch)} items.")
                    break

            if self.request_deferral.enabled and not self.active:
                # Requests whose dispatch has not been committed must not be
                # stranded in the scheduler's local batch during shutdown.
                ready, pending = [], []
                for syscall in batch:
                    context = getattr(syscall, "casp_trace_context", None)
                    (ready if context is not None and context.has_timestamp("dispatch") else pending).append(syscall)
                batch = ready
                for syscall in pending:
                    self._cancel_deferred_llm_request(syscall)

            if batch:
                self._execute_batch_syscalls(batch, self.llm.execute_llm_syscalls, "LLM")

    def _hold_llm_request(self, syscall: Any, hold_ms: float, selector: str) -> None:
        context = getattr(syscall, "casp_trace_context", None)
        if context is None:
            return
        cancel_now = False
        with self._deferral_condition:
            if not self.active:
                cancel_now = True
            else:
                context.begin_deferral(hold_ms, selector)
                item = _DeferredLLMRequest(
                    release_at_ns=time.monotonic_ns() + int(hold_ms * 1_000_000),
                    sequence=next(self._deferral_sequence),
                    syscall=syscall,
                )
                heapq.heappush(self._deferral_heap, item)
                self._deferral_condition.notify_all()
        if cancel_now:
            self._cancel_deferred_llm_request(syscall)

    def _take_released_deferrals(self) -> tuple[list[Any], list[Any]]:
        with self._deferral_condition:
            batch = list(self._released_deferrals)
            self._released_deferrals.clear()
            if self.active:
                return batch, []
            return [], batch

    def process_deferred_llm_requests(self) -> None:
        """Release due holds on a timer thread without blocking FIFO batching."""
        cancelled = []
        while True:
            terminal_to_wake = None
            with self._deferral_condition:
                while self.active and not self._deferral_heap:
                    self._deferral_condition.wait()
                if not self.active:
                    cancelled = [item.syscall for item in self._deferral_heap]
                    cancelled.extend(self._released_deferrals)
                    self._deferral_heap.clear()
                    self._released_deferrals.clear()
                    break
                item = self._deferral_heap[0]
                remaining_ns = item.release_at_ns - time.monotonic_ns()
                if remaining_ns > 0:
                    self._deferral_condition.wait(remaining_ns / 1_000_000_000)
                    continue
                heapq.heappop(self._deferral_heap)
                context = getattr(item.syscall, "casp_trace_context", None)
                if context is not None and context.release_deferral():
                    self._released_deferrals.append(item.syscall)
                else:
                    # A terminal request can stay in the heap until its
                    # bounded timer expires, but must never reach the provider.
                    terminal_to_wake = item.syscall

            if terminal_to_wake is not None:
                self._cancel_deferred_llm_request(terminal_to_wake)

        for syscall in cancelled:
            self._cancel_deferred_llm_request(syscall)

    @staticmethod
    def _cancel_deferred_llm_request(syscall: Any) -> None:
        """Wake an agent whose not-yet-dispatched request is cancelled at shutdown."""
        context = getattr(syscall, "casp_trace_context", None)
        status = "cancelled"
        error = "LLM request cancelled because AIOS scheduler shut down before dispatch."
        if context is not None:
            finished, existing_status, existing_error = context.terminal_snapshot()
            if finished:
                status = existing_status
                error = existing_error or "LLM request became terminal before provider dispatch."
            else:
                context.finish(error=error, terminal_status="cancelled")
        status_code = 504 if status == "timed_out" else 503
        try:
            syscall.set_response(LLMResponse(
                response_message=None,
                error=error,
                finished=True,
                status_code=status_code,
            ))
            syscall.set_status("done")
            syscall.set_end_time(time.time())
            syscall.event.set()
        except Exception:
            logger.exception("Could not notify a cancelled deferred LLM syscall")

    def process_memory_requests(self) -> None:
        """
        Process Memory requests from the queue.
        
        Example:
            ```python
            scheduler.process_memory_requests()
            # Processes Memory requests like:
            # {
            #     "operation": "store",
            #     "data": {"key": "value"}
            # }
            ```
        """
        while self.active:
            try:
                memory_syscall = self.get_memory_syscall()
                self._execute_syscall(
                    memory_syscall,
                    self.memory_manager.address_request,
                    "Memory"
                )
            except Empty:
                pass

    def process_storage_requests(self) -> None:
        """
        Process Storage requests from the queue.
        
        Example:
            ```python
            scheduler.process_storage_requests()
            # Processes Storage requests like:
            # {
            #     "operation": "write",
            #     "path": "/tmp/file.txt",
            #     "content": "Hello, World!"
            # }
            ```
        """
        while self.active:
            try:
                storage_syscall = self.get_storage_syscall()
                self._execute_syscall(
                    storage_syscall,
                    self.storage_manager.address_request,
                    "Storage"
                )
            except Empty:
                pass

    def process_tool_requests(self) -> None:
        """
        Process Tool requests from the queue.
        
        Example:
            ```python
            scheduler.process_tool_requests()
            # Processes Tool requests like:
            # {
            #     "name": "calculator",
            #     "arguments": {
            #         "operation": "add",
            #         "numbers": [1, 2]
            #     }
            # }
            ```
        """
        while self.active:
            try:
                tool_syscall = self.get_tool_syscall()
                self._execute_syscall(
                    tool_syscall,
                    self.tool_manager.address_request,
                    "Tool"
                )
            except Empty:
                pass

    def start(self) -> None:
        """
        Start all request processing threads.
        
        Example:
            ```python
            scheduler = FIFOScheduler(...)
            scheduler.start()
            # Starts processing all types of requests
            ```
        """
        self.active = True
        processors = [
            self.process_llm_requests,
            self.process_memory_requests,
            self.process_storage_requests,
            self.process_tool_requests,
        ]
        if self.request_deferral.enabled:
            processors.append(self.process_deferred_llm_requests)
        self.start_processing_threads(processors)

    def stop(self) -> None:
        """
        Stop all request processing threads.
        
        Example:
            ```python
            scheduler.stop()
            # Stops all processing threads gracefully
            ```
        """
        with self._deferral_condition:
            self.active = False
            self._deferral_condition.notify_all()
        self.stop_processing_threads()
