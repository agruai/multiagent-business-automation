"""
Task Processor - Handles processing of queued agent tasks
"""

from typing import Dict, Any, Optional
from loguru import logger

from .queue_manager import queue_manager

# Must match the QueueType enum values in enhanced_queue_manager.py
QUEUE_NAMES = ("priority", "standard", "batch", "hitl", "instagram", "crm")

class TaskProcessor:
    """Processes queued tasks by dispatching them to the originating agent"""

    def __init__(self, memory_manager=None, agents=None, workflow_manager=None):
        self.memory_manager = memory_manager
        self.agents = agents or {}
        self.workflow_manager = workflow_manager
        self.registered_handlers = {}

    async def initialize(self):
        """Initialize task processor and register handlers for every priority queue"""
        for queue_name in QUEUE_NAMES:
            await self.register_handler(queue_name, self.process_task)

        logger.info("Task processor initialized")

    async def register_handler(self, queue_name: str, handler_func, concurrency: int = 1) -> bool:
        """Register a handler for a queue"""
        self.registered_handlers[queue_name] = handler_func
        return await queue_manager.register_worker(queue_name, handler_func, concurrency)

    async def get_task_status(self, queue_name: str, job_id: str) -> Optional[Dict[str, Any]]:
        """Get status of a task"""
        return await queue_manager.get_job(queue_name, job_id)

    async def process_task(self, job) -> Dict[str, Any]:
        """Generic handler shared by all priority queues.

        Jobs are enqueued by EnhancedQueueManager.add_task() with the shape
        {"type": task_type, "data": {..., "agent_name": ...}, ...}. If the task
        data names a known agent, its `execute()` method runs the task;
        otherwise the job is acknowledged without further processing.
        """
        payload = job.data or {}
        task_type = payload.get("type", "unknown")
        data = payload.get("data", {}) or {}
        agent_name = data.get("agent_name")

        queue_name = job.queue.name if job.queue else "unknown"
        logger.info(f"Processing task '{task_type}' from queue '{queue_name}'")

        try:
            await job.updateProgress(10)

            agent = self.agents.get(agent_name) if agent_name else None
            if agent and hasattr(agent, "execute"):
                result = await agent.execute(data)
            else:
                logger.warning(f"No agent available for task '{task_type}' (agent_name={agent_name})")
                result = {"status": "acknowledged", "task_type": task_type}

            await job.updateProgress(100)
            return result
        except Exception as e:
            logger.error(f"Task processing failed for '{task_type}': {e}")
            raise

# Global instance
task_processor = None
