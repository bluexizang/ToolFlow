"""可独立安装的客服决策模块，宿主负责提供业务工具和授权。"""

from .agent import CustomerServiceAgent, SupportGateway, case_version
from .drafter import DrafterConfig, draft_from_ticket
from .models import (
    ActionType,
    Address,
    Capabilities,
    CaseVersion,
    DraftProposal,
    ProposalItem,
    ServiceReply,
    WorkbenchError,
)
from .remote import HttpSupportGateway

__version__ = "2.1.0"
__all__ = [
    "ActionType",
    "Address",
    "Capabilities",
    "CaseVersion",
    "CustomerServiceAgent",
    "DrafterConfig",
    "DraftProposal",
    "HttpSupportGateway",
    "ProposalItem",
    "ServiceReply",
    "SupportGateway",
    "WorkbenchError",
    "case_version",
    "draft_from_ticket",
    "__version__",
]
