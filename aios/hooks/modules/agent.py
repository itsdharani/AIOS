from concurrent.futures import ThreadPoolExecutor, Future
from random import randint
from typing import Any, Tuple, Callable, Dict
import threading
from aios.syscall.syscall import useSysCall
from aios.hooks.types.agent import AgentSubmitDeclaration, FactoryParams
from aios.hooks.utils.validate import validate
from aios.hooks.stores import queue as QueueStore, processes as ProcessStore

# from aios.hooks.utils import generate_random_string
from cerebrum.manager.agent import AgentManager
from aios.casp_instrumentation import (
    bind_agent_execution,
    get_instrumentation,
    install_agent_execution_transport,
)

ids = []
_ids_lock = threading.Lock()

@validate(FactoryParams)
def useFactory(
    params: FactoryParams,
) -> Tuple[Callable[[AgentSubmitDeclaration], int], Callable[[str], Dict[str, Any]]]:
    thread_pool = ThreadPoolExecutor(max_workers=params.max_workers)
    manager = AgentManager('https://app.aios.foundation')
    if get_instrumentation().enabled:
        install_agent_execution_transport()

    send_request, _, _ = useSysCall()

    @validate(AgentSubmitDeclaration)
    def submitAgent(declaration_params: AgentSubmitDeclaration) -> int:
        """
        Submits an agent for execution and returns a unique process ID.

        Args:
            declaration_params (AgentSubmitDeclaration): Parameters to declare the agent submission.

        Returns:
            int: A unique process ID for the submitted agent.
        """
        def run_agent(agent_name: str, task, execution_id: int, casp_context: dict | None):
            # is_local = False

            # if agent_name.count('/') >= 3:
            #     is_local = True
            
            try:
                author, name, version = manager.download_agent(
                    author=agent_name.split('/')[0],
                    name=agent_name.split('/')[1]
                )
                agent_class, config = manager.load_agent(author, name, version)
                

            except:
                raise Exception("Agent not found")
            #     is_local = True
                
            # if is_local:
            # else:
            #     agent_class, config = manager.load_agent(author, name, version)

            agent = agent_class(agent_name)

            # agent.send_request = send_request

            with bind_agent_execution(execution_id, casp_context):
                return agent.run(task)
        
        # print(declaration_params.agent_name, declaration_params.task_input)

        # Reserve the execution ID before starting the worker so its first
        # request can carry the correct correlation ID, even under concurrency.
        with _ids_lock:
            process_id = randint(100000, 999999)
            while process_id in ids or process_id in ProcessStore.AGENT_PROCESSES:
                process_id = randint(100000, 999999)
            ids.append(process_id)

        _submitted_agent: Future = thread_pool.submit(
            run_agent,
            declaration_params.agent_name,
            declaration_params.task_input,
            process_id,
            declaration_params.casp_context,
        )

        ProcessStore.addProcess(_submitted_agent, process_id)

        # print(ProcessStore.AGENT_PROCESSES)

        return process_id

    def awaitAgentExecution(process_id: str) -> Dict[str, Any]:
        """
        Waits for the agent execution to complete and returns the result.

        Args:
            process_id (str): The ID of the process to await.

        Returns:
            dict: The result of the agent execution.

        Raises:
            ValueError: If the process ID is not found.
        """

        future = ProcessStore.AGENT_PROCESSES.get(process_id)
        
        if not future:
            raise ValueError(f"Process with ID '{process_id}' not found.")
            
        # Check if the future is done before trying to get the result
        if future.done():
            try:
                result = future.result()
                print(f"Execution completed for process {process_id}: {result}")
                return result
            except Exception as e:
                print(f"Execution failed for process {process_id}: {str(e)}")
                raise e
        else:
            # Return None to indicate the process is still running
            return None
        

    return submitAgent, awaitAgentExecution

# @validate(FactoryParams)
# def useFactory(
#     params: FactoryParams,
# ) -> Tuple[Callable[[AgentSubmitDeclaration], int], Callable[[str], Dict[str, Any]]]:
#     """
#     Initializes the agent factory and returns functions to submit agents and await their execution.

#     Args:
#         params (FactoryParams): Parameters required to initialize the agent factory.

#     Returns:
#         Tuple: A tuple containing the submitAgent and awaitAgentExecution functions.
#     """
#     agent_factory = AgentFactory(
#         agent_log_mode=params.log_mode,
#     )

#     thread_pool = ThreadPoolExecutor(max_workers=params.max_workers)

#     @validate(AgentSubmitDeclaration)
#     def submitAgent(declaration_params: AgentSubmitDeclaration) -> int:
#         """
#         Submits an agent for execution and returns a unique process ID.

#         Args:
#             declaration_params (AgentSubmitDeclaration): Parameters to declare the agent submission.

#         Returns:
#             int: A unique process ID for the submitted agent.
#         """
#         print(declaration_params.agent_name)

#         _submitted_agent: Future = thread_pool.submit(
#             agent_factory.run_agent,
#             declaration_params.agent_name,
#             declaration_params.task_input,
#         )

#         # Generate a unique process ID
#         random_code = randint(100000, 999999)
#         while random_code in ids:
#             random_code = randint(100000, 999999)

#         ProcessStore.addProcess(_submitted_agent, random_code)

#         print(ProcessStore.AGENT_PROCESSES)

#         return random_code

#     def awaitAgentExecution(process_id: str) -> Dict[str, Any]:
#         """
#         Waits for the agent execution to complete and returns the result.

#         Args:
#             process_id (str): The ID of the process to await.

#         Returns:
#             dict: The result of the agent execution.

#         Raises:
#             ValueError: If the process ID is not found.
#         """

#         future = ProcessStore.AGENT_PROCESSES.get(process_id)

#         print(future)

#         if future:
#             return future.result()
#         else:
#             raise ValueError(f"Process with ID '{process_id}' not found.")
        

#     return submitAgent, awaitAgentExecution
