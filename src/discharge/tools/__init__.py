from discharge.tools.dme import create_dme_task
from discharge.tools.escalation import escalate_to_nurse
from discharge.tools.scheduling import schedule_followup
from discharge.tools.summary import generate_nurse_summary

COORDINATOR_TOOLS = [schedule_followup, create_dme_task, generate_nurse_summary]
ESCALATION_TOOLS = [escalate_to_nurse, generate_nurse_summary]

__all__ = [
    "COORDINATOR_TOOLS",
    "ESCALATION_TOOLS",
    "create_dme_task",
    "escalate_to_nurse",
    "generate_nurse_summary",
    "schedule_followup",
]
