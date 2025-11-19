# common/base.py
from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseAgent(ABC):
    @abstractmethod
    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the agent on the payload and return a dict result."""
        raise NotImplementedError
