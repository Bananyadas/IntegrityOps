from .easy_obvious_violation import build_easy_task
from .easy_hate_speech import build_easy_hate_speech_task
from .easy_phishing_impersonation import build_easy_phishing_impersonation_task

from .medium_borderline_case import build_medium_task
from .medium_contextual_harassment import build_medium_contextual_harassment_task
from .medium_manipulated_rumor import build_medium_manipulated_rumor_task

from .hard_coordinated_harm import build_hard_task
from .hard_coordinated_scam_ring import build_hard_coordinated_scam_ring_task

TASK_BUILDERS = {
    "easy_obvious_violation": build_easy_task,
    "easy_hate_speech": build_easy_hate_speech_task,
    "easy_phishing_impersonation": build_easy_phishing_impersonation_task,
    "medium_borderline_case": build_medium_task,
    "medium_contextual_harassment": build_medium_contextual_harassment_task,
    "medium_manipulated_rumor": build_medium_manipulated_rumor_task,
    "hard_coordinated_harm": build_hard_task,
    "hard_coordinated_scam_ring": build_hard_coordinated_scam_ring_task,
}